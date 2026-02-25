"""VAPI server SDK wrapper for assistant, call, and eval operations.

Uses vapi-server-sdk to manage voice agent assistants, run automated
test conversations via the Evals API, and retrieve transcripts/analysis.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from vapi import Vapi
from vapi.types.analysis_plan import AnalysisPlan
from vapi.types.assistant import Assistant
from vapi.types.assistant_message_judge_plan_ai import AssistantMessageJudgePlanAi
from vapi.types.call import Call
from vapi.types.chat import Chat
from vapi.types.chat_eval_assistant_message_evaluation import (
    ChatEvalAssistantMessageEvaluation,
)
from vapi.types.chat_eval_user_message_mock import ChatEvalUserMessageMock
from vapi.types.deepgram_transcriber import DeepgramTranscriber
from vapi.types.eleven_labs_voice import ElevenLabsVoice
from vapi.types.eval import Eval
from vapi.types.eval_open_ai_model import EvalOpenAiModel
from vapi.types.eval_run import EvalRun
from vapi.types.open_ai_model import OpenAiModel
from vapi.types.structured_data_plan import StructuredDataPlan
from vapi.types.success_evaluation_plan import SuccessEvaluationPlan
from vapi.types.summary_plan import SummaryPlan

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    TestScenario,
    VapiAgentConfig,
)

logger = logging.getLogger(__name__)


class VapiClient:
    """Wraps the VAPI server SDK for the optimization system."""

    def __init__(self, api_key: str):
        self.client = Vapi(token=api_key)

    # ----------------------------------------------------------------
    # Assistants
    # ----------------------------------------------------------------

    def create_assistant(self, merged_config: dict) -> Assistant:
        """Create a VAPI assistant from a merged config dict.

        Args:
            merged_config: Output of ConfigManager.merge_configs()

        Returns:
            Created Assistant object with id.
        """
        # Build model object based on provider
        model_cfg = merged_config["model"]
        model = OpenAiModel(
            provider=model_cfg["provider"],
            model=model_cfg["model"],
            temperature=model_cfg.get("temperature", 0.7),
            max_tokens=model_cfg.get("maxTokens", 250),
            messages=model_cfg.get("messages"),
        )

        # Build transcriber
        t_cfg = merged_config.get("transcriber", {})
        transcriber = DeepgramTranscriber(
            provider="deepgram",
            model=t_cfg.get("model", "nova-3"),
            language=t_cfg.get("language", "en"),
        )

        # Build voice
        v_cfg = merged_config.get("voice", {})
        voice = ElevenLabsVoice(
            provider="11labs",
            voice_id=v_cfg.get("voiceId", "21m00Tcm4TlvDq8ikWAM"),
            stability=v_cfg.get("stability"),
            similarity_boost=v_cfg.get("similarityBoost"),
        )

        # Build analysis plan
        ap_cfg = merged_config.get("analysisPlan", {})
        analysis_plan = AnalysisPlan(
            summary_plan=SummaryPlan(
                enabled=True,
                messages=[
                    {"role": "system", "content": ap_cfg.get("summaryPrompt", "")},
                ],
            ),
            success_evaluation_plan=SuccessEvaluationPlan(
                enabled=True,
                rubric=ap_cfg.get("successEvaluationRubric", "NumericScale"),
                messages=[
                    {
                        "role": "system",
                        "content": ap_cfg.get("successEvaluationPrompt", ""),
                    },
                ],
            ),
            structured_data_plan=StructuredDataPlan(
                enabled=True,
                messages=[
                    {
                        "role": "system",
                        "content": ap_cfg.get("structuredDataPrompt", ""),
                    },
                ],
            ),
        )

        assistant = self.client.assistants.create(
            name=merged_config.get("name"),
            first_message=merged_config.get("firstMessage"),
            model=model,
            transcriber=transcriber,
            voice=voice,
            analysis_plan=analysis_plan,
            max_duration_seconds=merged_config.get("maxDurationSeconds", 600),
            background_sound=merged_config.get("backgroundSound", "office"),
        )

        logger.info("Created assistant: %s (id=%s)", assistant.name, assistant.id)
        return assistant

    def get_assistant(self, assistant_id: str) -> Assistant:
        """Retrieve an assistant by ID."""
        return self.client.assistants.get(id=assistant_id)

    def update_assistant(self, assistant_id: str, **kwargs: Any) -> Assistant:
        """Update an existing assistant's config."""
        return self.client.assistants.update(id=assistant_id, **kwargs)

    def delete_assistant(self, assistant_id: str) -> None:
        """Delete an assistant."""
        self.client.assistants.delete(id=assistant_id)
        logger.info("Deleted assistant: %s", assistant_id)

    def list_assistants(self) -> list[Assistant]:
        """List all assistants."""
        return self.client.assistants.list()

    def find_assistant_by_name(self, name: str) -> Optional[Assistant]:
        """Find an existing assistant by name to avoid duplicates."""
        assistants = self.list_assistants()
        for a in assistants:
            if a.name == name:
                return a
        return None

    # ----------------------------------------------------------------
    # Calls (for automated testing)
    # ----------------------------------------------------------------

    def create_web_call(self, assistant_id: str) -> Call:
        """Create a web call for testing.

        This creates a call that can be used for automated testing
        via the VAPI platform.
        """
        call = self.client.calls.create(assistant_id=assistant_id)
        logger.info("Created call: %s (status=%s)", call.id, call.status)
        return call

    def get_call(self, call_id: str) -> Call:
        """Get call details including transcript and analysis."""
        return self.client.calls.get(id=call_id)

    def get_transcript(self, call_id: str) -> str:
        """Extract transcript text from a call."""
        call = self.get_call(call_id)
        if call.artifact and call.artifact.transcript:
            return call.artifact.transcript
        return ""

    def get_analysis(self, call_id: str) -> dict:
        """Extract analysis results from a completed call."""
        call = self.get_call(call_id)
        result: dict[str, Any] = {}
        if call.analysis:
            result["summary"] = call.analysis.summary
            result["structured_data"] = call.analysis.structured_data
            result["success_evaluation"] = call.analysis.success_evaluation
        return result

    def wait_for_call_completion(
        self,
        call_id: str,
        poll_interval: float = 3.0,
        timeout: float = 180.0,
    ) -> Call:
        """Poll until a call completes."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            call = self.get_call(call_id)
            if call.status in ("ended", "forwarding"):
                logger.info(
                    "Call %s completed (reason=%s)", call_id, call.ended_reason
                )
                return call
            logger.debug("Call %s status: %s, waiting...", call_id, call.status)
            time.sleep(poll_interval)
        raise TimeoutError(f"Call {call_id} did not complete within {timeout}s")

    # ----------------------------------------------------------------
    # Evals (primary automated testing mechanism)
    # ----------------------------------------------------------------

    def create_eval(
        self,
        name: str,
        scenario: TestScenario,
        judge_model: str = "gpt-4o",
    ) -> Eval:
        """Create a VAPI Eval (mock conversation) from a TestScenario.

        Builds alternating user messages (from script) and assistant
        evaluation messages (with AI judge plans from rubric questions).

        If scenario.mock_user_messages is provided, those are used as the
        caller's scripted dialogue between rubric evaluations. Otherwise,
        generic follow-ups are generated (but these often produce poor
        multi-turn conversations).
        """
        messages: list = []

        # First user message: scenario persona introduction
        messages.append(
            ChatEvalUserMessageMock(
                role="user",
                content=f"[Persona: {scenario.persona}]\n\n"
                f"Hi, I'm calling about your product.",
            )
        )

        # Determine follow-up user messages
        mock_msgs = scenario.mock_user_messages
        persona_name = scenario.persona.split(",")[0].strip()

        # For each rubric question, create an assistant evaluation message
        # with an AI judge plan
        for i, rubric_q in enumerate(scenario.rubric_questions):
            # Assistant evaluation: AI judge checks the response
            messages.append(
                ChatEvalAssistantMessageEvaluation(
                    role="assistant",
                    judge_plan=AssistantMessageJudgePlanAi(
                        type="ai",
                        model=EvalOpenAiModel(
                            provider="openai",
                            model=judge_model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        f"Evaluate the assistant's response. "
                                        f"Question: {rubric_q}\n\n"
                                        f"Context: This is a {scenario.description}. "
                                        f"The caller's persona: {scenario.persona}\n\n"
                                        f"Respond PASS if the criterion is met, FAIL otherwise."
                                    ),
                                }
                            ],
                        ),
                    ),
                )
            )

            # Add follow-up user messages to continue the conversation
            if i < len(scenario.rubric_questions) - 1:
                if mock_msgs and i < len(mock_msgs):
                    # Use the explicit mock user message from config
                    followup = mock_msgs[i]
                else:
                    # Fallback: generic continuation (not ideal)
                    followup = (
                        f"[Continue conversation as {persona_name}. "
                        f"Follow the behavioral script: {scenario.script_prompt[:200]}...]"
                    )
                messages.append(
                    ChatEvalUserMessageMock(
                        role="user",
                        content=followup,
                    )
                )

        eval_obj = self.client.eval.eval_controller_create(
            name=name,
            description=scenario.description,
            type="chat.mockConversation",
            messages=messages,
        )
        logger.info("Created eval: %s (id=%s)", name, eval_obj.id)
        return eval_obj

    def run_eval(self, eval_id: str, assistant_id: str) -> dict:
        """Run an eval against an assistant.

        Returns the eval run response dict.
        """
        from vapi.types.eval_run_target_assistant import EvalRunTargetAssistant

        result = self.client.eval.eval_controller_run(
            type="eval",
            eval_id=eval_id,
            target=EvalRunTargetAssistant(
                type="assistant",
                assistant_id=assistant_id,
            ),
        )
        logger.info("Started eval run for eval=%s, assistant=%s", eval_id, assistant_id)
        return result

    def get_eval_run(self, run_id: str) -> EvalRun:
        """Get eval run results."""
        return self.client.eval.eval_controller_get_run(id=run_id)

    def wait_for_eval_run(
        self,
        run_id: str,
        poll_interval: float = 3.0,
        timeout: float = 180.0,
    ) -> EvalRun:
        """Poll until an eval run completes."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            run = self.get_eval_run(run_id)
            if run.status == "ended":
                logger.info("Eval run %s completed", run_id)
                return run
            logger.debug("Eval run %s status: %s, waiting...", run_id, run.status)
            time.sleep(poll_interval)
        raise TimeoutError(f"Eval run {run_id} did not complete within {timeout}s")

    def delete_eval(self, eval_id: str) -> None:
        """Delete an eval."""
        self.client.eval.eval_controller_remove(id=eval_id)
        logger.info("Deleted eval: %s", eval_id)

    # ----------------------------------------------------------------
    # Chat (text-based conversation for Anthropic fallback)
    # ----------------------------------------------------------------

    def send_chat_message(
        self,
        assistant_id: str,
        message: str,
        session_id: Optional[str] = None,
        previous_chat_id: Optional[str] = None,
    ) -> Chat:
        """Send a text message to an assistant via the Chat API.

        Used for the Anthropic caller fallback — text-based conversation
        without voice/audio.
        """
        return self.client.chats.create(
            assistant_id=assistant_id,
            input=message,
            session_id=session_id,
            previous_chat_id=previous_chat_id,
        )

    def extract_chat_response(self, chat: Chat) -> str:
        """Extract the assistant's text response from a Chat object."""
        if chat.output:
            for msg in chat.output:
                # The output messages could be various types
                if hasattr(msg, "content") and msg.content:
                    return msg.content
        return ""
