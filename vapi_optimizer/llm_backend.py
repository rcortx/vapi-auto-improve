"""Provider-agnostic LLM interface for the optimization system.

Defines the LLMBackend Protocol that any LLM provider must implement.
Current implementations: AnthropicClient, VapiChatBackend
Future: OpenAIBackend, GeminiBackend, etc.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    ScoringCriterion,
    TranscriptAnalysis,
)


@runtime_checkable
class LLMBackend(Protocol):
    """Interface that any LLM provider must implement.

    Three core capabilities:
    1. analyze_transcript — Score a conversation against criteria
    2. generate_improvements — Produce improved agent configs
    3. simulate_caller_response — Play a caller role in test conversations
    """

    def analyze_transcript(
        self,
        transcript: str,
        scoring_criteria: list[ScoringCriterion],
        agent_config: BusinessAgentConfig,
        scenario_name: str = "",
        scenario_description: str = "",
    ) -> TranscriptAnalysis: ...

    def generate_improvements(
        self,
        current_config: BusinessAgentConfig,
        analyses: list[TranscriptAnalysis],
        scoring_criteria: list[ScoringCriterion],
        num_candidates: int = 3,
        custom_strategies: list[str] | None = None,
    ) -> tuple[list[BusinessAgentConfig], bool]: ...

    def simulate_caller_response(
        self,
        agent_message: str,
        persona_name: str,
        persona_description: str,
        script_prompt: str,
        conversation_history: list[dict[str, str]],
    ) -> str: ...
