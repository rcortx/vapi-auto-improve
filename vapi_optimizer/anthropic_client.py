"""Anthropic API client with streaming, tool calls, and structured output.

Uses Claude Sonnet 4.6 for:
- Structured transcript analysis (Pydantic response models)
- Tool-based config optimization (edit agent fields iteratively)
- Streaming for interactive notebook use
- Caller simulation fallback for automated testing
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import anthropic

from vapi_optimizer.agent_config import (
    OPTIMIZATION_TOOLS,
    BusinessAgentConfig,
    CriterionScore,
    EditFirstMessage,
    EditGoals,
    EditModelParams,
    EditObjectionHandling,
    EditPersonalityTraits,
    EditSystemPrompt,
    FinishOptimization,
    ScoringCriterion,
    TranscriptAnalysis,
)
from vapi_optimizer.prompts import (
    ANTHROPIC_CALLER_SYSTEM,
    ANTHROPIC_CALLER_USER,
    CANDIDATE_STRATEGIES,
    CONFIG_OPTIMIZER_SYSTEM,
    CONFIG_OPTIMIZER_USER,
    TRANSCRIPT_ANALYZER_SYSTEM,
    TRANSCRIPT_ANALYZER_USER,
)

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"


def _pydantic_to_tool_def(model_cls: type) -> dict:
    """Convert a Pydantic model to an Anthropic tool definition."""
    schema = model_cls.model_json_schema()
    # Remove title and description from top level — Anthropic uses name/description params
    description = schema.pop("description", model_cls.__doc__ or model_cls.__name__)
    return {
        "name": model_cls.__name__,
        "description": description,
        "input_schema": schema,
    }


class AnthropicClient:
    """Wrapper around the Anthropic API for the optimization system."""

    def __init__(self, api_key: str, model: str = MODEL):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    # ----------------------------------------------------------------
    # Structured Output: Transcript Analysis
    # ----------------------------------------------------------------

    def analyze_transcript(
        self,
        transcript: str,
        scoring_criteria: list[ScoringCriterion],
        agent_config: BusinessAgentConfig,
        scenario_name: str = "",
        scenario_description: str = "",
    ) -> TranscriptAnalysis:
        """Analyze a transcript and return structured scores.

        Uses Anthropic's structured output (tool_use with forced tool choice)
        to get a validated TranscriptAnalysis response.
        """
        system_prompt = TRANSCRIPT_ANALYZER_SYSTEM.format(
            agent_config_json=agent_config.model_dump_json(indent=2),
            agent_role=agent_config.role,
            company_name=agent_config.company_name,
            scoring_criteria_json=json.dumps(
                [c.model_dump() for c in scoring_criteria], indent=2
            ),
        )

        user_message = TRANSCRIPT_ANALYZER_USER.format(
            scenario_name=scenario_name,
            scenario_description=scenario_description,
            transcript=transcript,
        )

        # Use tool_use to get structured output
        analysis_tool = _pydantic_to_tool_def(TranscriptAnalysis)
        analysis_tool["name"] = "provide_analysis"
        analysis_tool["description"] = (
            "Provide the structured transcript analysis with scores for each criterion."
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
            tools=[analysis_tool],
            tool_choice={"type": "tool", "name": "provide_analysis"},
        )

        # Extract tool use result
        for block in response.content:
            if block.type == "tool_use":
                return TranscriptAnalysis.model_validate(block.input)

        raise ValueError("Anthropic did not return structured analysis")

    # ----------------------------------------------------------------
    # Tool Use: Config Optimization
    # ----------------------------------------------------------------

    def generate_improvements(
        self,
        current_config: BusinessAgentConfig,
        analyses: list[TranscriptAnalysis],
        scoring_criteria: list[ScoringCriterion],
        num_candidates: int = 3,
        custom_strategies: list[str] | None = None,
    ) -> tuple[list[BusinessAgentConfig], bool]:
        """Generate K improved agent configs using tool calls.

        Each candidate uses a different improvement strategy for diversity.
        Returns (candidates, should_stop) where should_stop is True if
        Anthropic called FinishOptimization.

        Args:
            current_config: Current agent configuration
            analyses: Transcript analyses from evaluation
            scoring_criteria: Scoring criteria used
            num_candidates: Number of candidates to generate (K)
            custom_strategies: Override default strategies

        Returns:
            Tuple of (list of candidate configs, whether to stop optimizing)
        """
        strategies = custom_strategies or CANDIDATE_STRATEGIES
        candidates: list[BusinessAgentConfig] = []
        should_stop = False

        # Compute summary statistics for the optimizer prompt
        all_scores = [a.overall_score for a in analyses]
        overall_score = sum(all_scores) / len(all_scores) if all_scores else 0

        # Find worst criteria
        criterion_avgs: dict[str, list[float]] = {}
        for analysis in analyses:
            for cs in analysis.criterion_scores:
                criterion_avgs.setdefault(cs.criterion_name, []).append(cs.score)
        worst_criteria = sorted(
            criterion_avgs.items(), key=lambda x: sum(x[1]) / len(x[1])
        )[:3]
        worst_criteria_str = ", ".join(
            f"{name} ({sum(scores)/len(scores):.1f})"
            for name, scores in worst_criteria
        )

        # Collect common weaknesses and critical failures
        all_weaknesses: list[str] = []
        all_failures: list[str] = []
        for a in analyses:
            all_weaknesses.extend(a.weaknesses)
            all_failures.extend(a.critical_failures)

        # Deduplicate and take top items
        common_weaknesses = list(dict.fromkeys(all_weaknesses))[:5]
        critical_failures = list(dict.fromkeys(all_failures))[:3]

        # Scenario scores
        scenario_scores: dict[str, list[float]] = {}
        for a in analyses:
            # We don't have scenario name in TranscriptAnalysis directly,
            # so we use overall scores grouped by analysis
            pass
        scenario_scores_str = f"Average: {overall_score:.1f}/10"

        last_error: Exception | None = None
        for i in range(min(num_candidates, len(strategies))):
            strategy = strategies[i % len(strategies)]

            try:
                candidate, stop = self._generate_single_candidate(
                    current_config=current_config,
                    analyses=analyses,
                    overall_score=overall_score,
                    scenario_scores_str=scenario_scores_str,
                    worst_criteria_str=worst_criteria_str,
                    common_weaknesses=common_weaknesses,
                    critical_failures=critical_failures,
                    strategy=strategy,
                )
            except Exception as e:
                last_error = e
                logger.error("Failed to generate candidate %d: %s", i, e)
                continue

            if stop:
                should_stop = True
                logger.info(
                    "Anthropic signaled FinishOptimization at candidate %d", i
                )
                break

            if candidate is not None:
                candidates.append(candidate)

        # If ALL candidates failed, re-raise so LLMProvider can fall back
        if not candidates and not should_stop and last_error is not None:
            raise last_error

        return candidates, should_stop

    def _generate_single_candidate(
        self,
        current_config: BusinessAgentConfig,
        analyses: list[TranscriptAnalysis],
        overall_score: float,
        scenario_scores_str: str,
        worst_criteria_str: str,
        common_weaknesses: list[str],
        critical_failures: list[str],
        strategy: str,
    ) -> tuple[BusinessAgentConfig | None, bool]:
        """Generate a single candidate config via tool calls.

        Returns (candidate_config, should_stop).
        """
        system_prompt = CONFIG_OPTIMIZER_SYSTEM.format(
            current_config_json=current_config.model_dump_json(indent=2),
            overall_score=f"{overall_score:.1f}",
            scenario_scores=scenario_scores_str,
            worst_criteria=worst_criteria_str,
            common_weaknesses=json.dumps(common_weaknesses),
            critical_failures=json.dumps(critical_failures),
            strategy_description=strategy,
        )

        user_message = CONFIG_OPTIMIZER_USER.format(
            analyses_json=json.dumps(
                [a.model_dump() for a in analyses], indent=2
            ),
            strategy_description=strategy,
        )

        tools = [_pydantic_to_tool_def(cls) for cls in OPTIMIZATION_TOOLS]

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
            tools=tools,
        )

        # Apply tool calls to a copy of the config
        candidate = deepcopy(current_config)
        any_changes = False

        for block in response.content:
            if block.type != "tool_use":
                continue

            tool_name = block.name
            tool_input = block.input

            if tool_name == "FinishOptimization":
                parsed = FinishOptimization.model_validate(tool_input)
                logger.info(
                    "FinishOptimization: %s (confidence: %.2f)",
                    parsed.reason,
                    parsed.confidence,
                )
                return None, True

            if tool_name == "EditSystemPrompt":
                parsed = EditSystemPrompt.model_validate(tool_input)
                candidate.system_prompt = parsed.new_system_prompt
                any_changes = True
                logger.info("EditSystemPrompt: %s", parsed.reasoning[:100])

            elif tool_name == "EditFirstMessage":
                parsed = EditFirstMessage.model_validate(tool_input)
                candidate.first_message = parsed.new_first_message
                any_changes = True
                logger.info("EditFirstMessage: %s", parsed.reasoning[:100])

            elif tool_name == "EditModelParams":
                parsed = EditModelParams.model_validate(tool_input)
                if parsed.temperature is not None:
                    candidate.temperature = parsed.temperature
                if parsed.max_tokens is not None:
                    candidate.max_tokens = parsed.max_tokens
                any_changes = True
                logger.info("EditModelParams: %s", parsed.reasoning[:100])

            elif tool_name == "EditPersonalityTraits":
                parsed = EditPersonalityTraits.model_validate(tool_input)
                candidate.personality_traits = parsed.new_traits
                any_changes = True
                logger.info("EditPersonalityTraits: %s", parsed.reasoning[:100])

            elif tool_name == "EditGoals":
                parsed = EditGoals.model_validate(tool_input)
                candidate.goals = parsed.new_goals
                any_changes = True
                logger.info("EditGoals: %s", parsed.reasoning[:100])

            elif tool_name == "EditObjectionHandling":
                parsed = EditObjectionHandling.model_validate(tool_input)
                candidate.objection_handling_strategies = parsed.new_strategies
                any_changes = True
                logger.info("EditObjectionHandling: %s", parsed.reasoning[:100])

        return (candidate if any_changes else None), False

    # ----------------------------------------------------------------
    # Streaming: Interactive Analysis
    # ----------------------------------------------------------------

    def stream_analysis(self, transcript: str, prompt: str) -> Iterator[str]:
        """Stream a freeform analysis of a transcript.

        For Jupyter notebook interactive exploration.
        """
        with self.client.messages.stream(
            model=self.model,
            max_tokens=2048,
            messages=[
                {
                    "role": "user",
                    "content": f"{prompt}\n\nTranscript:\n---\n{transcript}\n---",
                }
            ],
        ) as stream:
            for text in stream.text_stream:
                yield text

    # ----------------------------------------------------------------
    # Caller Simulation (Anthropic fallback for testing)
    # ----------------------------------------------------------------

    def simulate_caller_response(
        self,
        agent_message: str,
        persona_name: str,
        persona_description: str,
        script_prompt: str,
        conversation_history: list[dict[str, str]],
    ) -> str:
        """Generate a simulated caller response for a conversation turn.

        Used as a fallback when VAPI's built-in testing isn't available.
        """
        system_prompt = ANTHROPIC_CALLER_SYSTEM.format(
            persona_description=persona_description,
            script_prompt=script_prompt,
        )

        messages = []
        for msg in conversation_history:
            messages.append(msg)

        messages.append(
            {
                "role": "user",
                "content": ANTHROPIC_CALLER_USER.format(
                    agent_message=agent_message,
                    persona_name=persona_name,
                ),
            }
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            system=system_prompt,
            messages=messages,
        )

        return response.content[0].text
