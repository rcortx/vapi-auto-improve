"""LLM Provider facade — routes calls through primary -> fallback chain.

Implements the LLMBackend Protocol itself (composable) and adds:
- Automatic fallback when primary fails
- Circuit breaker: skip primary after N consecutive failures
- Logging of which backend handled each call
"""

from __future__ import annotations

import logging
from typing import Optional

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    ScoringCriterion,
    TranscriptAnalysis,
)
from vapi_optimizer.llm_backend import LLMBackend

logger = logging.getLogger(__name__)

CIRCUIT_BREAKER_THRESHOLD = 3


class LLMProvider:
    """Routes LLM calls through a configurable backend chain with fallback.

    Default: Anthropic (primary) -> VAPI Chat (fallback)
    Can be configured with any LLMBackend implementations.

    Circuit breaker: After CIRCUIT_BREAKER_THRESHOLD consecutive primary
    failures, the primary is skipped for the rest of the session. Resets
    on any successful primary call.
    """

    def __init__(
        self,
        primary: Optional[LLMBackend],
        fallback: LLMBackend,
    ):
        self.primary = primary
        self.fallback = fallback
        self._consecutive_failures = 0
        self._circuit_open = False

    @property
    def primary_name(self) -> str:
        return type(self.primary).__name__ if self.primary else "None"

    @property
    def fallback_name(self) -> str:
        return type(self.fallback).__name__

    def _call_with_fallback(self, method_name: str, *args, **kwargs):
        """Generic fallback dispatcher for any LLMBackend method."""
        # Try primary (if available and circuit is closed)
        if self.primary and not self._circuit_open:
            try:
                result = getattr(self.primary, method_name)(*args, **kwargs)
                # Success — reset circuit breaker
                if self._consecutive_failures > 0:
                    logger.info(
                        "LLMProvider: %s succeeded after %d prior failures — resetting circuit",
                        self.primary_name,
                        self._consecutive_failures,
                    )
                self._consecutive_failures = 0
                logger.debug("LLMProvider: %s handled %s", self.primary_name, method_name)
                return result
            except Exception as e:
                self._consecutive_failures += 1
                logger.warning(
                    "LLMProvider: %s failed on %s (failure %d/%d): %s",
                    self.primary_name,
                    method_name,
                    self._consecutive_failures,
                    CIRCUIT_BREAKER_THRESHOLD,
                    e,
                )

                if self._consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD:
                    self._circuit_open = True
                    logger.warning(
                        "LLMProvider: Circuit breaker OPEN — skipping %s for remaining calls",
                        self.primary_name,
                    )
        elif self._circuit_open:
            logger.debug(
                "LLMProvider: Circuit open — skipping %s, using %s for %s",
                self.primary_name,
                self.fallback_name,
                method_name,
            )

        # Use fallback
        logger.info("LLMProvider: Falling back to %s for %s", self.fallback_name, method_name)
        return getattr(self.fallback, method_name)(*args, **kwargs)

    # ----------------------------------------------------------------
    # LLMBackend Protocol Methods
    # ----------------------------------------------------------------

    def analyze_transcript(
        self,
        transcript: str,
        scoring_criteria: list[ScoringCriterion],
        agent_config: BusinessAgentConfig,
        scenario_name: str = "",
        scenario_description: str = "",
    ) -> TranscriptAnalysis:
        return self._call_with_fallback(
            "analyze_transcript",
            transcript=transcript,
            scoring_criteria=scoring_criteria,
            agent_config=agent_config,
            scenario_name=scenario_name,
            scenario_description=scenario_description,
        )

    def generate_improvements(
        self,
        current_config: BusinessAgentConfig,
        analyses: list[TranscriptAnalysis],
        scoring_criteria: list[ScoringCriterion],
        num_candidates: int = 3,
        custom_strategies: list[str] | None = None,
    ) -> tuple[list[BusinessAgentConfig], bool]:
        return self._call_with_fallback(
            "generate_improvements",
            current_config=current_config,
            analyses=analyses,
            scoring_criteria=scoring_criteria,
            num_candidates=num_candidates,
            custom_strategies=custom_strategies,
        )

    def simulate_caller_response(
        self,
        agent_message: str,
        persona_name: str,
        persona_description: str,
        script_prompt: str,
        conversation_history: list[dict[str, str]],
    ) -> str:
        return self._call_with_fallback(
            "simulate_caller_response",
            agent_message=agent_message,
            persona_name=persona_name,
            persona_description=persona_description,
            script_prompt=script_prompt,
            conversation_history=conversation_history,
        )
