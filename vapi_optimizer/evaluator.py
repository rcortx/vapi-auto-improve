"""Dual-layer evaluation: VAPI analysis + Anthropic-based scoring.

Layer 1 (VAPI): Built-in analysisPlan — summary, structured data, success eval.
Layer 2 (Anthropic): Deep transcript analysis against scoring criteria.
Unified score = 0.3 * vapi_score + 0.7 * anthropic_score (scale 0-10).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    EvalConfig,
    ScoringCriterion,
    TranscriptAnalysis,
    VapiAgentConfig,
)
from vapi_optimizer.conversation_runner import ConversationResult, ScenarioResults
from vapi_optimizer.llm_backend import LLMBackend
from vapi_optimizer.transcript_store import TranscriptStore
from vapi_optimizer.vapi_client import VapiClient

logger = logging.getLogger(__name__)

VAPI_WEIGHT = 0.3
ANTHROPIC_WEIGHT = 0.7


@dataclass
class EvaluationResult:
    """Full evaluation result for an assistant version."""

    version: int
    overall_score: float
    vapi_score: float
    anthropic_score: float
    scenario_scores: dict[str, float] = field(default_factory=dict)
    criterion_scores: dict[str, float] = field(default_factory=dict)
    analyses: list[TranscriptAnalysis] = field(default_factory=list)
    scenario_results: list[ScenarioResults] = field(default_factory=list)
    transcript_paths: list[str] = field(default_factory=list)


class Evaluator:
    """Evaluates an assistant by running scenarios and scoring transcripts."""

    def __init__(
        self,
        llm: LLMBackend,
        vapi_client: VapiClient,
        transcript_store: TranscriptStore,
    ):
        self.llm = llm
        self.vapi = vapi_client
        self.transcript_store = transcript_store

    def evaluate(
        self,
        scenario_results: list[ScenarioResults],
        business_config: BusinessAgentConfig,
        eval_config: EvalConfig,
        agent_name: str,
        version: int,
        transcript_type: str = "baseline",
        improvement_summary: str = "",
        is_manual: bool = False,
    ) -> EvaluationResult:
        """Full evaluation of an assistant based on conversation results.

        1. Compute VAPI eval pass rate score
        2. Run Anthropic analysis on each transcript
        3. Combine into unified score
        4. Save transcripts locally

        Args:
            scenario_results: Results from ConversationRunner
            business_config: Current business agent config
            eval_config: Evaluation criteria
            agent_name: Agent identifier for transcript storage
            version: Config version number
            transcript_type: "baseline", "candidate0", etc.
            improvement_summary: Brief description of targeted improvement
            is_manual: Whether these were manual voice conversations

        Returns:
            EvaluationResult with unified score and all details.
        """
        all_analyses: list[TranscriptAnalysis] = []
        all_transcript_paths: list[str] = []
        scenario_vapi_scores: dict[str, float] = {}
        scenario_anthropic_scores: dict[str, float] = {}
        consecutive_analysis_failures = 0
        MAX_CONSECUTIVE_FAILURES = 3  # Stop trying LLM analysis after this many consecutive failures

        for sr in scenario_results:
            scenario_analyses: list[TranscriptAnalysis] = []
            scenario_pass_rates: list[float] = []

            for conv_result in sr.results:
                if conv_result.error:
                    logger.warning(
                        "Skipping errored conversation: %s run %d: %s",
                        conv_result.scenario_name,
                        conv_result.run_number,
                        conv_result.error,
                    )
                    continue

                if not conv_result.transcript.strip():
                    logger.warning(
                        "Skipping empty transcript: %s run %d",
                        conv_result.scenario_name,
                        conv_result.run_number,
                    )
                    continue

                # Log transcript stats for debugging
                t_len = len(conv_result.transcript)
                t_lines = conv_result.transcript.count("\n") + 1
                logger.info(
                    "Transcript: %s run %d — %d chars, %d lines",
                    conv_result.scenario_name,
                    conv_result.run_number,
                    t_len,
                    t_lines,
                )
                if t_len < 100:
                    logger.warning(
                        "Short transcript (%d chars) for %s run %d — may indicate eval issue",
                        t_len,
                        conv_result.scenario_name,
                        conv_result.run_number,
                    )

                # VAPI eval pass rate
                scenario_pass_rates.append(conv_result.eval_pass_rate)

                # LLM analysis (Anthropic or VAPI fallback)
                if consecutive_analysis_failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.warning(
                        "Skipping LLM analysis for %s run %d — %d consecutive failures, LLM backend appears broken",
                        conv_result.scenario_name,
                        conv_result.run_number,
                        consecutive_analysis_failures,
                    )
                else:
                    try:
                        analysis = self.llm.analyze_transcript(
                            transcript=conv_result.transcript,
                            scoring_criteria=eval_config.scoring_criteria,
                            agent_config=business_config,
                            scenario_name=sr.scenario.name,
                            scenario_description=sr.scenario.description,
                        )
                        scenario_analyses.append(analysis)
                        all_analyses.append(analysis)
                        consecutive_analysis_failures = 0  # Reset on success
                    except Exception as e:
                        consecutive_analysis_failures += 1
                        logger.error(
                            "LLM analysis failed for %s run %d (%d consecutive failures): %s",
                            conv_result.scenario_name,
                            conv_result.run_number,
                            consecutive_analysis_failures,
                            e,
                        )
                        if consecutive_analysis_failures >= MAX_CONSECUTIVE_FAILURES:
                            print(f"  WARNING: LLM analysis failed {consecutive_analysis_failures} times consecutively — skipping remaining analyses")

                # Also fetch VAPI analysis if we have a call_id
                vapi_analysis = {}
                if conv_result.call_id:
                    try:
                        vapi_analysis = self.vapi.get_analysis(conv_result.call_id)
                    except Exception as e:
                        logger.warning("Failed to get VAPI analysis: %s", e)

                # Save transcript (use latest analysis if available)
                latest_analysis = scenario_analyses[-1] if scenario_analyses else None
                if self.transcript_store:
                    path = self.transcript_store.save_transcript(
                        agent_name=agent_name,
                        version=version,
                        transcript_type=transcript_type,
                        scenario_name=conv_result.scenario_name,
                        transcript=conv_result.transcript,
                        run_number=conv_result.run_number,
                        improvement_summary=improvement_summary,
                        vapi_analysis=vapi_analysis,
                        anthropic_analysis=latest_analysis,
                        call_id=conv_result.call_id,
                        eval_run_id=conv_result.eval_run_id,
                        agent_config_snapshot=business_config.model_dump(),
                        is_manual=is_manual,
                    )
                    all_transcript_paths.append(str(path))
                    print(f"  Saved transcript: {path}")

            # Compute scenario-level scores
            scenario_name = sr.scenario.name
            if scenario_pass_rates:
                scenario_vapi_scores[scenario_name] = (
                    sum(scenario_pass_rates) / len(scenario_pass_rates) * 10
                )
            if scenario_analyses:
                scenario_anthropic_scores[scenario_name] = sum(
                    a.overall_score for a in scenario_analyses
                ) / len(scenario_analyses)

        # Compute unified scores
        vapi_score = self._compute_vapi_score(scenario_vapi_scores, eval_config)
        anthropic_score = self._compute_anthropic_score(all_analyses, eval_config)
        overall_score = VAPI_WEIGHT * vapi_score + ANTHROPIC_WEIGHT * anthropic_score

        # Compute per-criterion scores
        criterion_scores = self._compute_criterion_scores(all_analyses)

        # Compute per-scenario unified scores
        scenario_scores = {}
        for name in set(list(scenario_vapi_scores.keys()) + list(scenario_anthropic_scores.keys())):
            v = scenario_vapi_scores.get(name, 5.0)
            a = scenario_anthropic_scores.get(name, 5.0)
            scenario_scores[name] = VAPI_WEIGHT * v + ANTHROPIC_WEIGHT * a

        return EvaluationResult(
            version=version,
            overall_score=overall_score,
            vapi_score=vapi_score,
            anthropic_score=anthropic_score,
            scenario_scores=scenario_scores,
            criterion_scores=criterion_scores,
            analyses=all_analyses,
            scenario_results=scenario_results,
            transcript_paths=all_transcript_paths,
        )

    def _compute_vapi_score(
        self, scenario_vapi_scores: dict[str, float], eval_config: EvalConfig
    ) -> float:
        """Compute weighted VAPI score across scenarios."""
        if not scenario_vapi_scores:
            return 5.0  # Neutral default

        total_weight = 0.0
        weighted_sum = 0.0
        scenario_weights = {s.name: s.weight for s in eval_config.test_scenarios}

        for name, score in scenario_vapi_scores.items():
            weight = scenario_weights.get(name, 1.0)
            weighted_sum += score * weight
            total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else 5.0

    def _compute_anthropic_score(
        self, analyses: list[TranscriptAnalysis], eval_config: EvalConfig
    ) -> float:
        """Compute weighted Anthropic score across all analyses."""
        if not analyses:
            return 5.0  # Neutral default

        # Average the overall scores from all analyses
        return sum(a.overall_score for a in analyses) / len(analyses)

    def _compute_criterion_scores(
        self, analyses: list[TranscriptAnalysis]
    ) -> dict[str, float]:
        """Compute average score per criterion across all analyses."""
        criterion_sums: dict[str, list[float]] = {}

        for analysis in analyses:
            for cs in analysis.criterion_scores:
                criterion_sums.setdefault(cs.criterion_name, []).append(cs.score)

        return {
            name: sum(scores) / len(scores)
            for name, scores in criterion_sums.items()
        }
