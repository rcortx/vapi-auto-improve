"""Main optimization loop — iteratively improves a VAPI voice agent.

Algorithm:
1. Load latest agent configs
2. Establish baseline: create assistant, run scenarios, evaluate
3. Iterate:
   a. Analyze transcripts via Anthropic
   b. Generate K candidate improved configs (different strategies)
   c. Test each candidate
   d. Accept best candidate if it beats baseline + threshold
   e. Stop on plateau or FinishOptimization signal
4. Return optimization state with full history
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    EvalConfig,
    IterationResult,
    OptimizationState,
    OptimizationStatus,
    VapiAgentConfig,
    VersionMetadata,
)
from vapi_optimizer.config_manager import ConfigManager
from vapi_optimizer.conversation_runner import ConversationRunner
from vapi_optimizer.evaluator import EvaluationResult, Evaluator
from vapi_optimizer.llm_backend import LLMBackend
from vapi_optimizer.transcript_store import TranscriptStore
from vapi_optimizer.vapi_client import VapiClient

logger = logging.getLogger(__name__)


class Optimizer:
    """Orchestrates the iterative agent optimization loop."""

    def __init__(
        self,
        vapi_client: VapiClient,
        llm: LLMBackend,
        config_manager: ConfigManager,
        evaluator: Evaluator,
        conversation_runner: ConversationRunner,
        transcript_store: TranscriptStore,
    ):
        self.vapi = vapi_client
        self.llm = llm
        self.config_mgr = config_manager
        self.evaluator = evaluator
        self.runner = conversation_runner
        self.transcript_store = transcript_store

    def optimize(
        self,
        agent_name: str,
        max_iterations: Optional[int] = None,
        num_candidates: Optional[int] = None,
        test_mode: str = "eval",
        manual_validation: bool = False,
    ) -> OptimizationState:
        """Run the full optimization loop.

        Args:
            agent_name: Agent identifier (e.g. "sdr_agent")
            max_iterations: Override eval_config.max_iterations
            num_candidates: Override eval_config.num_candidates
            test_mode: "eval" for VAPI Evals, "chat" for Anthropic fallback
            manual_validation: If True, pause for human voice testing of each candidate

        Returns:
            OptimizationState with full history and final best agent.
        """
        # Load configs
        business_config, vapi_config, eval_config, current_version = (
            self.config_mgr.load_latest(agent_name)
        )

        max_iter = max_iterations or eval_config.max_iterations
        k = num_candidates or eval_config.num_candidates
        threshold = eval_config.improvement_threshold
        plateau_window = eval_config.plateau_window
        num_runs = eval_config.num_eval_runs_per_scenario

        state = OptimizationState(
            agent_name=agent_name,
            starting_version=current_version,
            current_version=current_version,
            best_version=current_version,
            best_score=0.0,
        )

        # ---- STEP 1: Establish baseline ----
        print(f"\n[Step 1] Evaluating baseline (v{current_version})...")
        logger.info("=" * 60)
        logger.info("BASELINE EVALUATION (version %d)", current_version)
        logger.info("=" * 60)

        baseline_eval = self._evaluate_config(
            business_config=business_config,
            vapi_config=vapi_config,
            eval_config=eval_config,
            agent_name=agent_name,
            version=current_version,
            transcript_type="baseline",
            test_mode=test_mode,
            num_runs=num_runs,
        )

        if baseline_eval is None:
            state.status = OptimizationStatus.ERROR
            logger.error("Baseline evaluation failed")
            return state

        baseline_score = baseline_eval.overall_score
        state.best_score = baseline_score

        # Save baseline version if it doesn't exist
        if current_version < 0:
            current_version = 0
            metadata = VersionMetadata(
                version=0,
                timestamp=datetime.now(timezone.utc).isoformat(),
                overall_score=baseline_score,
                scenario_scores=baseline_eval.scenario_scores,
                criterion_scores=baseline_eval.criterion_scores,
                improvement_summary="Initial baseline",
                changes_made=["Initial configuration"],
            )
            self.config_mgr.save_version(
                agent_name, business_config, vapi_config, metadata
            )
            state.current_version = 0
            state.best_version = 0

        print(f"[Step 1] Baseline score: {baseline_score:.2f}/10")
        logger.info("Baseline score: %.2f/10", baseline_score)

        # ---- STEP 2: Iterate ----
        plateau_counter = 0

        for iteration in range(1, max_iter + 1):
            print(f"\n[Step 2] Iteration {iteration}/{max_iter}: Generating {k} candidates (baseline: {baseline_score:.2f})...")
            logger.info("=" * 60)
            logger.info(
                "ITERATION %d / %d (baseline: %.2f)",
                iteration,
                max_iter,
                baseline_score,
            )
            logger.info("=" * 60)

            # Generate K candidate improved configs
            logger.info("Generating %d candidate configs...", k)
            candidates, should_stop = self.llm.generate_improvements(
                current_config=business_config,
                analyses=baseline_eval.analyses,
                scoring_criteria=eval_config.scoring_criteria,
                num_candidates=k,
            )

            if should_stop:
                logger.info("Anthropic signaled FinishOptimization — stopping early")
                state.status = OptimizationStatus.EARLY_STOP
                break

            if not candidates:
                logger.warning("No valid candidates generated — stopping")
                state.status = OptimizationStatus.EARLY_STOP
                break

            # Evaluate each candidate
            candidate_scores: list[float] = []
            candidate_evals: list[EvaluationResult] = []

            for ci, candidate_config in enumerate(candidates):
                print(f"[Step 2] Testing candidate {ci + 1}/{len(candidates)}...")
                logger.info(
                    "Testing candidate %d/%d...", ci + 1, len(candidates)
                )

                candidate_eval = self._evaluate_config(
                    business_config=candidate_config,
                    vapi_config=vapi_config,
                    eval_config=eval_config,
                    agent_name=agent_name,
                    version=current_version,
                    transcript_type=f"candidate{ci}",
                    improvement_summary=self._summarize_changes(
                        business_config, candidate_config
                    ),
                    test_mode=test_mode,
                    num_runs=num_runs,
                )

                if candidate_eval is None:
                    candidate_scores.append(0.0)
                    continue

                candidate_scores.append(candidate_eval.overall_score)
                candidate_evals.append(candidate_eval)

                print(f"[Step 2] Candidate {ci} score: {candidate_eval.overall_score:.2f} (baseline: {baseline_score:.2f})")
                logger.info(
                    "Candidate %d score: %.2f (baseline: %.2f)",
                    ci,
                    candidate_eval.overall_score,
                    baseline_score,
                )

            # Optional: manual voice validation
            if manual_validation and candidates:
                self._manual_validation_pause(agent_name, candidates, vapi_config)

            # Pick best candidate
            if not candidate_scores:
                logger.warning("All candidates failed — stopping")
                state.status = OptimizationStatus.ERROR
                break

            best_idx = max(range(len(candidate_scores)), key=lambda i: candidate_scores[i])
            best_score = candidate_scores[best_idx]

            # Record iteration result
            iteration_result = IterationResult(
                iteration=iteration,
                baseline_version=current_version,
                baseline_score=baseline_score,
                candidate_scores=candidate_scores,
                best_candidate_index=best_idx,
                best_candidate_score=best_score,
                accepted=best_score > baseline_score + threshold,
                changes_summary=self._summarize_changes(
                    business_config, candidates[best_idx]
                ),
            )

            # Accept or reject
            if best_score > baseline_score + threshold:
                # Accept: save as new version
                new_version = current_version + 1
                best_candidate = candidates[best_idx]

                improvement_summary = self._summarize_changes(
                    business_config, best_candidate
                )

                metadata = VersionMetadata(
                    version=new_version,
                    parent_version=current_version,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    overall_score=best_score,
                    scenario_scores=(
                        candidate_evals[best_idx].scenario_scores
                        if best_idx < len(candidate_evals)
                        else {}
                    ),
                    criterion_scores=(
                        candidate_evals[best_idx].criterion_scores
                        if best_idx < len(candidate_evals)
                        else {}
                    ),
                    improvement_summary=improvement_summary,
                    changes_made=[improvement_summary],
                )

                self.config_mgr.save_version(
                    agent_name, best_candidate, vapi_config, metadata
                )

                iteration_result.new_version = new_version

                print(f"[Step 2] ACCEPTED candidate {best_idx} as v{new_version} ({baseline_score:.2f} -> {best_score:.2f}, +{best_score - baseline_score:.2f})")
                logger.info(
                    "ACCEPTED candidate %d as v%d (%.2f -> %.2f, +%.2f)",
                    best_idx,
                    new_version,
                    baseline_score,
                    best_score,
                    best_score - baseline_score,
                )

                # Update state
                business_config = best_candidate
                baseline_score = best_score
                current_version = new_version
                baseline_eval = candidate_evals[best_idx] if best_idx < len(candidate_evals) else baseline_eval
                plateau_counter = 0

                state.current_version = new_version
                state.best_version = new_version
                state.best_score = best_score

            else:
                plateau_counter += 1
                print(f"[Step 2] REJECTED: best {best_score:.2f} <= baseline {baseline_score:.2f} + threshold {threshold:.2f} (plateau {plateau_counter}/{plateau_window})")
                logger.info(
                    "REJECTED: best candidate %.2f <= baseline %.2f + threshold %.2f "
                    "(plateau %d/%d)",
                    best_score,
                    baseline_score,
                    threshold,
                    plateau_counter,
                    plateau_window,
                )

                if plateau_counter >= plateau_window:
                    logger.info("Plateau reached — stopping optimization")
                    state.status = OptimizationStatus.PLATEAU
                    state.iteration_history.append(iteration_result)
                    break

            state.iteration_history.append(iteration_result)

        # Final status
        if state.status == OptimizationStatus.RUNNING:
            state.status = OptimizationStatus.COMPLETED

        print(f"\n[Done] {state.status.value}: v{state.starting_version} -> v{state.best_version}, score: {state.best_score:.2f}/10")
        logger.info("=" * 60)
        logger.info("OPTIMIZATION COMPLETE")
        logger.info("Status: %s", state.status.value)
        logger.info(
            "Version: v%d -> v%d",
            state.starting_version,
            state.best_version,
        )
        logger.info("Score: %.2f -> %.2f", state.iteration_history[0].baseline_score if state.iteration_history else 0, state.best_score)
        logger.info("=" * 60)

        return state

    # ----------------------------------------------------------------
    # Internal helpers
    # ----------------------------------------------------------------

    def _evaluate_config(
        self,
        business_config: BusinessAgentConfig,
        vapi_config: VapiAgentConfig,
        eval_config: EvalConfig,
        agent_name: str,
        version: int,
        transcript_type: str,
        improvement_summary: str = "",
        test_mode: str = "eval",
        num_runs: int = 2,
    ) -> Optional[EvaluationResult]:
        """Create a VAPI assistant, run scenarios, evaluate, and clean up."""
        merged = self.config_mgr.merge_configs(business_config, vapi_config)

        # Find or create assistant (avoid duplicates)
        assistant_name = merged.get("name", agent_name)
        temp_name = f"{assistant_name}_test_{transcript_type}"
        merged["name"] = temp_name

        assistant = None
        try:
            assistant = self.vapi.create_assistant(merged)

            # Run all scenarios
            scenario_results = self.runner.run_all_scenarios(
                assistant_id=assistant.id,
                scenarios=eval_config.test_scenarios,
                num_runs=num_runs,
                mode=test_mode,
            )

            # Evaluate
            result = self.evaluator.evaluate(
                scenario_results=scenario_results,
                business_config=business_config,
                eval_config=eval_config,
                agent_name=agent_name,
                version=version,
                transcript_type=transcript_type,
                improvement_summary=improvement_summary,
            )

            return result

        except Exception as e:
            logger.error("Evaluation failed: %s", e)
            return None

        finally:
            # Clean up temp assistant
            if assistant:
                try:
                    self.vapi.delete_assistant(assistant.id)
                except Exception as e:
                    logger.warning(
                        "Failed to clean up assistant %s: %s", assistant.id, e
                    )

    def _summarize_changes(
        self,
        original: BusinessAgentConfig,
        modified: BusinessAgentConfig,
    ) -> str:
        """Generate a 2-3 word summary of what changed."""
        changes = []
        if original.system_prompt != modified.system_prompt:
            changes.append("prompt")
        if original.first_message != modified.first_message:
            changes.append("greeting")
        if original.temperature != modified.temperature:
            changes.append("temperature")
        if original.max_tokens != modified.max_tokens:
            changes.append("tokens")
        if original.personality_traits != modified.personality_traits:
            changes.append("personality")
        if original.goals != modified.goals:
            changes.append("goals")
        if original.objection_handling_strategies != modified.objection_handling_strategies:
            changes.append("objections")

        if not changes:
            return "no-changes"
        return "-".join(changes[:3])

    def _manual_validation_pause(
        self,
        agent_name: str,
        candidates: list[BusinessAgentConfig],
        vapi_config: VapiAgentConfig,
    ) -> None:
        """Pause the loop for manual voice testing of candidates."""
        print("\n" + "=" * 60)
        print("MANUAL VALIDATION MODE")
        print(f"Agent: {agent_name}")
        print(f"Candidates to test: {len(candidates)}")
        print("=" * 60)

        for i, candidate in enumerate(candidates):
            print(f"\nCandidate {i}:")
            print(f"  System prompt (first 100 chars): {candidate.system_prompt[:100]}...")
            print(f"  Temperature: {candidate.temperature}")
            print(f"  Max tokens: {candidate.max_tokens}")

            response = input(
                f"\nTest candidate {i} via voice call? (y/n/skip all): "
            ).strip().lower()

            if response == "skip all":
                break
            elif response == "y":
                merged = self.config_mgr.merge_configs(candidate, vapi_config)
                assistant = self.vapi.create_assistant(merged)
                try:
                    ConversationRunner.start_manual_voice_call(
                        api_key=self.vapi.client._token,
                        assistant_id=assistant.id,
                    )
                finally:
                    self.vapi.delete_assistant(assistant.id)

        print("\nManual validation complete. Continuing optimization...\n")
