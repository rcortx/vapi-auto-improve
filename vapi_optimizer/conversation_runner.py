"""Automated conversation execution — primary, fallback, and manual modes.

Primary: VAPI Evals API — creates mock conversations with AI judges.
Fallback: Anthropic-simulated caller via VAPI Chat API — text-based.
Manual: Human voice via vapi_python client SDK — mic-based.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    TestScenario,
    TranscriptAnalysis,
    VapiAgentConfig,
)
from vapi_optimizer.llm_backend import LLMBackend
from vapi_optimizer.transcript_store import TranscriptStore
from vapi_optimizer.vapi_client import VapiClient

logger = logging.getLogger(__name__)


@dataclass
class ConversationResult:
    """Result of a single automated conversation."""

    scenario_name: str
    run_number: int
    transcript: str
    vapi_analysis: dict = field(default_factory=dict)
    eval_pass_count: int = 0
    eval_total_count: int = 0
    call_id: Optional[str] = None
    eval_run_id: Optional[str] = None
    is_manual: bool = False
    error: Optional[str] = None

    @property
    def eval_pass_rate(self) -> float:
        if self.eval_total_count == 0:
            return 0.0
        return self.eval_pass_count / self.eval_total_count


@dataclass
class ScenarioResults:
    """Aggregated results across multiple runs of a single scenario."""

    scenario: TestScenario
    results: list[ConversationResult] = field(default_factory=list)

    @property
    def avg_pass_rate(self) -> float:
        rates = [r.eval_pass_rate for r in self.results if r.error is None]
        return sum(rates) / len(rates) if rates else 0.0


class ConversationRunner:
    """Runs test conversations against a VAPI assistant."""

    def __init__(
        self,
        vapi_client: VapiClient,
        llm: Optional[LLMBackend] = None,
        transcript_store: Optional[TranscriptStore] = None,
    ):
        self.vapi = vapi_client
        self.llm = llm
        self.transcript_store = transcript_store

    # ----------------------------------------------------------------
    # Primary: VAPI Evals API
    # ----------------------------------------------------------------

    def run_scenario_eval(
        self,
        assistant_id: str,
        scenario: TestScenario,
        num_runs: int = 1,
        judge_model: str = "gpt-4o",
    ) -> list[ConversationResult]:
        """Run a scenario via VAPI Evals API (fully automated, no mic).

        Creates an eval definition, runs it num_runs times, and
        collects results with pass/fail per rubric question.
        """
        results = []

        # Create the eval definition from the scenario
        eval_obj = self.vapi.create_eval(
            name=f"test_{scenario.name}",
            scenario=scenario,
            judge_model=judge_model,
        )

        try:
            for run_num in range(1, num_runs + 1):
                print(f"    Run {run_num}/{num_runs}...")
                result = self._execute_eval_run(
                    eval_id=eval_obj.id,
                    assistant_id=assistant_id,
                    scenario=scenario,
                    run_number=run_num,
                )
                results.append(result)
        finally:
            # Clean up the eval definition
            try:
                self.vapi.delete_eval(eval_obj.id)
            except Exception as e:
                logger.warning("Failed to delete eval %s: %s", eval_obj.id, e)

        return results

    def _execute_eval_run(
        self,
        eval_id: str,
        assistant_id: str,
        scenario: TestScenario,
        run_number: int,
    ) -> ConversationResult:
        """Execute a single eval run and extract results."""
        try:
            # Start the eval run
            run_response = self.vapi.run_eval(
                eval_id=eval_id,
                assistant_id=assistant_id,
            )

            # The run response is a dict; extract the run ID
            # VAPI returns 'evalRunId' (not 'id') from eval_controller_run
            run_id = run_response.get("evalRunId", run_response.get("id", ""))
            if not run_id:
                return ConversationResult(
                    scenario_name=scenario.name,
                    run_number=run_number,
                    transcript="",
                    error="No run ID returned from eval",
                )

            # Wait for completion
            eval_run = self.vapi.wait_for_eval_run(run_id)

            # Extract results
            pass_count = 0
            total_count = 0
            transcript_parts = []
            seen_contents: set[str] = set()  # Deduplicate across results

            logger.info(
                "Eval run %s: %d results",
                run_id,
                len(eval_run.results) if eval_run.results else 0,
            )

            for ri, result in enumerate(eval_run.results):
                total_count += 1
                if result.status == "pass":
                    pass_count += 1

                msg_count = len(result.messages) if result.messages else 0
                logger.debug(
                    "  Result %d: status=%s, messages=%d",
                    ri, result.status, msg_count,
                )

                # Extract conversation messages from the result
                for msg in result.messages:
                    if hasattr(msg, "content") and msg.content:
                        role = getattr(msg, "role", "unknown")
                        # Clean mock instruction brackets from user messages
                        content = msg.content
                        if role == "user":
                            content = self._clean_eval_user_message(content)
                        if content.strip():
                            # Deduplicate: VAPI may include cumulative messages
                            dedup_key = f"{role}:{content}"
                            if dedup_key not in seen_contents:
                                seen_contents.add(dedup_key)
                                transcript_parts.append(f"{role}: {content}")

            transcript = "\n".join(transcript_parts)

            return ConversationResult(
                scenario_name=scenario.name,
                run_number=run_number,
                transcript=transcript,
                eval_pass_count=pass_count,
                eval_total_count=total_count,
                eval_run_id=run_id,
            )

        except Exception as e:
            logger.error(
                "Eval run failed for scenario=%s run=%d: %s",
                scenario.name,
                run_number,
                e,
            )
            return ConversationResult(
                scenario_name=scenario.name,
                run_number=run_number,
                transcript="",
                error=str(e),
            )

    @staticmethod
    def _clean_eval_user_message(content: str) -> str:
        """Strip mock instruction brackets from VAPI eval user messages.

        Eval user messages contain instructions like:
            [Persona: Sarah, Marketing Manager...]\n\nHi, I'm calling about...
            [Continue conversation as Sarah. Follow the behavioral script: ...]
        We strip the bracketed instruction parts to get a clean transcript.
        """
        # Remove bracketed instructions
        cleaned = re.sub(r"\[.*?\]", "", content, flags=re.DOTALL).strip()
        return cleaned if cleaned else content

    # ----------------------------------------------------------------
    # Fallback: Anthropic-simulated caller via VAPI Chat API
    # ----------------------------------------------------------------

    def run_scenario_chat(
        self,
        assistant_id: str,
        scenario: TestScenario,
        num_runs: int = 1,
        max_turns: int = 10,
    ) -> list[ConversationResult]:
        """Run a scenario via Anthropic-simulated caller + VAPI Chat API.

        The Anthropic model plays the caller role, sending text messages
        to the VAPI assistant via the Chat API. No voice/audio involved.
        """
        if not self.llm:
            raise ValueError("LLMBackend required for chat-based testing")

        results = []
        for run_num in range(1, num_runs + 1):
            result = self._execute_chat_conversation(
                assistant_id=assistant_id,
                scenario=scenario,
                run_number=run_num,
                max_turns=max_turns,
            )
            results.append(result)
        return results

    def _execute_chat_conversation(
        self,
        assistant_id: str,
        scenario: TestScenario,
        run_number: int,
        max_turns: int = 10,
    ) -> ConversationResult:
        """Execute a single chat-based conversation."""
        try:
            transcript_parts: list[str] = []
            conversation_history: list[dict[str, str]] = []
            previous_chat_id: Optional[str] = None

            # Start with the agent's first message (via an initial empty-ish trigger)
            persona_name = scenario.persona.split(",")[0].strip()

            # First message from the caller
            caller_msg = self.llm.simulate_caller_response(
                agent_message="[Call connected. The agent hasn't spoken yet.]",
                persona_name=persona_name,
                persona_description=scenario.persona,
                script_prompt=scenario.script_prompt,
                conversation_history=[],
            )

            for turn in range(max_turns):
                # Send caller message to VAPI assistant
                transcript_parts.append(f"user: {caller_msg}")
                chat_response = self.vapi.send_chat_message(
                    assistant_id=assistant_id,
                    message=caller_msg,
                    previous_chat_id=previous_chat_id,
                )

                agent_msg = self.vapi.extract_chat_response(chat_response)
                if not agent_msg:
                    break

                transcript_parts.append(f"assistant: {agent_msg}")
                previous_chat_id = chat_response.id

                # Update conversation history for Anthropic
                conversation_history.append(
                    {"role": "assistant", "content": f"Agent said: {agent_msg}"}
                )

                # Check for conversation end signals
                lower_msg = agent_msg.lower()
                if any(
                    phrase in lower_msg
                    for phrase in ["goodbye", "have a great day", "talk soon", "bye"]
                ):
                    break

                # Generate next caller response
                caller_msg = self.llm.simulate_caller_response(
                    agent_message=agent_msg,
                    persona_name=persona_name,
                    persona_description=scenario.persona,
                    script_prompt=scenario.script_prompt,
                    conversation_history=conversation_history,
                )

                # Check if caller wants to end
                if any(
                    phrase in caller_msg.lower()
                    for phrase in ["goodbye", "bye", "gotta go", "thanks, bye"]
                ):
                    transcript_parts.append(f"user: {caller_msg}")
                    break

            transcript = "\n".join(transcript_parts)

            return ConversationResult(
                scenario_name=scenario.name,
                run_number=run_number,
                transcript=transcript,
            )

        except Exception as e:
            logger.error(
                "Chat conversation failed for scenario=%s run=%d: %s",
                scenario.name,
                run_number,
                e,
            )
            return ConversationResult(
                scenario_name=scenario.name,
                run_number=run_number,
                transcript="",
                error=str(e),
            )

    # ----------------------------------------------------------------
    # Aggregate: Run all scenarios
    # ----------------------------------------------------------------

    def run_all_scenarios(
        self,
        assistant_id: str,
        scenarios: list[TestScenario],
        num_runs: int = 2,
        mode: str = "eval",
        judge_model: str = "gpt-4o",
    ) -> list[ScenarioResults]:
        """Run all test scenarios against an assistant.

        Args:
            assistant_id: VAPI assistant ID
            scenarios: List of test scenarios
            num_runs: Number of runs per scenario
            mode: "eval" for VAPI Evals, "chat" for Anthropic fallback
            judge_model: Model for AI judges (eval mode only)

        Returns:
            List of ScenarioResults, one per scenario.
        """
        all_results = []

        for si, scenario in enumerate(scenarios):
            print(f"  Running scenario {si + 1}/{len(scenarios)}: {scenario.name} (mode={mode})")
            logger.info("Running scenario: %s (mode=%s)", scenario.name, mode)

            if mode == "eval":
                results = self.run_scenario_eval(
                    assistant_id=assistant_id,
                    scenario=scenario,
                    num_runs=num_runs,
                    judge_model=judge_model,
                )
            elif mode == "chat":
                results = self.run_scenario_chat(
                    assistant_id=assistant_id,
                    scenario=scenario,
                    num_runs=num_runs,
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")

            all_results.append(ScenarioResults(scenario=scenario, results=results))

        return all_results

    # ----------------------------------------------------------------
    # Manual voice testing support
    # ----------------------------------------------------------------

    @staticmethod
    def start_manual_voice_call(
        api_key: str,
        assistant_id: str,
    ) -> None:
        """Start a manual voice call using vapi_python client SDK.

        This requires a microphone and speakers. The user speaks
        directly with the agent. Call vapi.stop() to end.

        Returns the vapi client instance so the caller can stop it.
        """
        try:
            from vapi_python import Vapi as VapiVoiceClient
        except ImportError:
            raise ImportError(
                "vapi_python package required for manual voice testing. "
                "Install with: poetry add vapi_python"
            )

        print("\n" + "=" * 60)
        print("MANUAL VOICE TEST")
        print("=" * 60)
        print(f"Starting voice call with assistant: {assistant_id}")
        print("Speak into your microphone to talk with the agent.")
        print("Press Ctrl+C to end the call.")
        print("=" * 60 + "\n")

        voice_client = VapiVoiceClient(api_key=api_key)
        voice_client.start(assistant_id=assistant_id)

        try:
            # Block until user interrupts
            input("Press Enter to end the call...\n")
        except KeyboardInterrupt:
            pass
        finally:
            voice_client.stop()
            print("\nCall ended.")
