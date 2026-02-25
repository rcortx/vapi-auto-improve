"""VAPI Chat API backend — LLMBackend implementation via VAPI.

Creates temporary utility assistants with JSON-output system prompts,
sends requests via the Chat API, and parses JSON from text responses.

Supports any model provider VAPI offers (OpenAI, Anthropic, etc.).
Used as fallback when the direct Anthropic client is unavailable,
or as the sole provider when running without an Anthropic API key.
"""

from __future__ import annotations

import json
import logging
import re
import time
from copy import deepcopy
from typing import Any

from vapi.types.anthropic_model import AnthropicModel
from vapi.types.open_ai_model import OpenAiModel

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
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
    ANTHROPIC_CALLER_USER,
    CANDIDATE_STRATEGIES,
    CONFIG_OPTIMIZER_SYSTEM,
    CONFIG_OPTIMIZER_USER,
    TRANSCRIPT_ANALYZER_SYSTEM,
    TRANSCRIPT_ANALYZER_USER,
    VAPI_LLM_CALLER_SYSTEM,
    VAPI_LLM_EDIT_INSTRUCTIONS,
    VAPI_LLM_JSON_SUFFIX,
)
from vapi_optimizer.vapi_client import VapiClient

logger = logging.getLogger(__name__)


MAX_RETRIES = 2


def _brace_fix_variants(text: str) -> list[str]:
    """Return variants of text with missing leading/trailing braces fixed.

    VAPI Chat API sometimes strips the opening { and/or closing } from JSON.
    Returns [original, "{"+text, text+"}", "{"+text+"}"] as applicable.
    """
    variants = [text]
    has_open = text.startswith("{")
    has_close = text.endswith("}")
    if not has_open:
        variants.append("{" + text)
    if not has_close:
        variants.append(text + "}")
    if not has_open and not has_close:
        variants.append("{" + text + "}")
    return variants


def _repair_malformed_json(text: str) -> str:
    """Fix common JSON malformation patterns from LLM outputs.

    Known issues:
    - Missing opening { before array elements: `},\n     "value",` should be `},\n    {"criterion_name": "value",`
    - Missing {"tool_name": before bare tool names in edits arrays
    - Trailing commas before closing brackets
    """
    # Fix: missing { before bare string values in arrays that should be objects
    # Pattern: after },\n followed by whitespace and a bare "string", insert {"criterion_name":
    repaired = re.sub(
        r'(},?\s*\n\s+)"([^"]+)",\s*\n(\s+"score")',
        r'\1{"criterion_name": "\2",\n\3',
        text,
    )
    # Fix: missing {"tool_name": before bare tool names in edits arrays
    # Pattern: },\n     "EditGoals",\n      "parameters": should become },\n    {"tool_name": "EditGoals",\n      "parameters":
    repaired = re.sub(
        r'(},?\s*\n\s+)"(Edit\w+)",\s*\n(\s+"parameters")',
        r'\1{"tool_name": "\2",\n\3',
        repaired,
    )
    # Fix: trailing commas before ] or }
    repaired = re.sub(r',(\s*[}\]])', r'\1', repaired)
    return repaired


def _extract_json(text: str, required_keys: set[str] | None = None) -> dict:
    """Robust multi-strategy JSON extraction from LLM text output.

    Strategies (tried in order):
    1. Direct JSON parse
    2. Fix missing leading/trailing braces (VAPI sometimes strips them)
    3. Markdown code fence (closed or unclosed)
    4. Brace-depth scan — prefer objects matching required_keys

    IMPORTANT: If required_keys is provided, a strategy result is only returned
    immediately if it contains ALL required keys. Otherwise it's saved as a
    fallback and later strategies are tried. This prevents returning nested
    objects (e.g., CriterionScore) when the full object (TranscriptAnalysis)
    is available.

    Args:
        text: Raw LLM response text.
        required_keys: If provided, prefer JSON objects that contain all these keys.
    """
    stripped = text.strip()
    logger.debug("_extract_json input (%d chars): %.500s", len(stripped), stripped)

    fallback: dict | None = None  # Best result without required_keys

    def _has_required(obj: dict) -> bool:
        return required_keys is not None and required_keys.issubset(obj.keys())

    def _try_parse(s: str, label: str = "") -> dict | None:
        try:
            result = json.loads(s)
            if isinstance(result, dict):
                logger.debug("_try_parse(%s): OK, keys=%s", label, list(result.keys())[:5])
                return result
            return None
        except (json.JSONDecodeError, ValueError) as e:
            logger.debug("_try_parse(%s): FAIL at pos %s: %s", label, getattr(e, 'pos', '?'), e)
            return None

    def _accept_or_save(obj: dict) -> dict | None:
        """Return obj immediately if it has required_keys, else save as fallback."""
        nonlocal fallback
        if not required_keys or _has_required(obj):
            return obj
        # Save as fallback (prefer larger objects)
        if fallback is None or len(obj) > len(fallback):
            logger.debug(
                "_extract_json: result has keys %s but need %s — saving as fallback",
                list(obj.keys()), required_keys,
            )
            fallback = obj
        return None

    # Strategy 1: Direct parse
    result = _try_parse(stripped, "S1-direct")
    if result:
        accepted = _accept_or_save(result)
        if accepted:
            return accepted

    # Strategy 2: Fix missing braces — VAPI Chat sometimes strips leading {
    # Also apply malformed JSON repair before brace-fixing
    texts_to_try = [stripped]
    repaired_stripped = _repair_malformed_json(stripped)
    if repaired_stripped != stripped:
        texts_to_try.append(repaired_stripped)

    for text_variant in texts_to_try:
        if re.match(r'\s*"[^"]+"\s*:', text_variant):
            for prefix, suffix in [("{", ""), ("{", "}")]:
                result = _try_parse(prefix + text_variant + suffix, f"S2-brace({prefix!r},{suffix!r})")
                if result:
                    accepted = _accept_or_save(result)
                    if accepted:
                        return accepted

        if text_variant.startswith("{") and not text_variant.endswith("}"):
            result = _try_parse(text_variant + "}", "S2-append-brace")
            if result:
                accepted = _accept_or_save(result)
                if accepted:
                    return accepted

    # Strategy 3: Markdown code fence — handle BOTH closed and unclosed fences
    # Helper: try parsing text with brace fixes AND malformed JSON repair
    def _try_fence_content(content: str, label: str) -> dict | None:
        for candidate_text in _brace_fix_variants(content):
            result = _try_parse(candidate_text, label)
            if result:
                return result
        # Try repairing malformed JSON (e.g., missing { in array objects)
        repaired = _repair_malformed_json(content)
        if repaired != content:
            for candidate_text in _brace_fix_variants(repaired):
                result = _try_parse(candidate_text, label + "-repaired")
                if result:
                    return result
        return None

    # Closed: ```json ... ``` (use GREEDY .* to capture the LARGEST block)
    fence_match = re.search(r"```(?:json)?\s*\n(.+)\n\s*```", stripped, re.DOTALL)
    if fence_match:
        fence_inner = fence_match.group(1).strip()
        logger.debug("S3-closed fence captured %d chars, starts: %.100s", len(fence_inner), fence_inner)
        result = _try_fence_content(fence_inner, "S3-closed")
        if result:
            accepted = _accept_or_save(result)
            if accepted:
                return accepted
    else:
        logger.debug("S3-closed fence: no regex match")

    # Unclosed fence (response truncated — no closing ```):
    unclosed_match = re.search(r"```(?:json)?\s*\n(.*)", stripped, re.DOTALL)
    if unclosed_match:
        inner = unclosed_match.group(1).strip().rstrip("`").strip()
        logger.debug("S3-unclosed fence captured %d chars, starts: %.100s", len(inner), inner)
        result = _try_fence_content(inner, "S3-unclosed")
        if result:
            accepted = _accept_or_save(result)
            if accepted:
                return accepted
        # Try closing braces/brackets for truly truncated responses
        result = _try_repair_truncated(inner)
        if result:
            accepted = _accept_or_save(result)
            if accepted:
                return accepted
        # Also try with prepended { then repair
        if not inner.startswith("{"):
            result = _try_repair_truncated("{" + inner)
            if result:
                accepted = _accept_or_save(result)
                if accepted:
                    return accepted

    # Strategy 4: Brace-depth scan — find all valid JSON objects
    candidates: list[dict] = []
    i = 0
    while i < len(stripped):
        if stripped[i] == "{":
            end = _find_matching_brace(stripped, i)
            if end != -1:
                result = _try_parse(stripped[i : end + 1], f"S4-brace@{i}")
                if result:
                    candidates.append(result)
                i = end + 1
            else:
                i += 1
        else:
            i += 1

    if candidates:
        if required_keys:
            matching = [c for c in candidates if _has_required(c)]
            if matching:
                return max(matching, key=lambda d: len(d))
        # Return largest candidate
        best = max(candidates, key=lambda d: len(d))
        accepted = _accept_or_save(best)
        if accepted:
            return accepted

    # Return best fallback if we have one
    if fallback is not None:
        logger.warning(
            "_extract_json: no result with required_keys %s, returning fallback with keys %s",
            required_keys, list(fallback.keys()),
        )
        return fallback

    raise ValueError(
        f"Could not extract valid JSON from LLM response: {stripped[:300]}..."
    )


def _try_repair_truncated(text: str) -> dict | None:
    """Try to repair truncated JSON by closing open brackets/braces."""
    # Count unclosed braces and brackets
    depth_brace = 0
    depth_bracket = 0
    in_string = False
    escape_next = False
    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket -= 1

    if depth_brace <= 0 and depth_bracket <= 0:
        return None

    # Try closing: strip trailing comma/incomplete values, then close
    repaired = text.rstrip()
    # Strip trailing incomplete string or comma
    repaired = re.sub(r',\s*"[^"]*$', "", repaired)  # trailing incomplete key
    repaired = re.sub(r',\s*$', "", repaired)  # trailing comma

    suffix = "]" * max(0, depth_bracket) + "}" * max(0, depth_brace)
    try:
        result = json.loads(repaired + suffix)
        if isinstance(result, dict):
            logger.info("Repaired truncated JSON by appending: %s", suffix)
            return result
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _find_matching_brace(text: str, start: int) -> int:
    """Find the index of the matching closing brace for text[start]='{'."""
    depth = 0
    in_string = False
    escape_next = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


class VapiChatBackend:
    """LLMBackend implementation using VAPI Chat API.

    Creates temporary utility assistants with JSON-output system prompts,
    sends requests via Chat API, and parses JSON from text responses.

    Supports any model provider VAPI offers. Default: Anthropic Claude Sonnet 4.5.
    """

    def __init__(
        self,
        vapi_client: VapiClient,
        model: str = "claude-sonnet-4-5-20250929",
        provider: str = "anthropic",
    ):
        self.vapi = vapi_client
        self.model = model
        self.provider = provider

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
        """Analyze a transcript via VAPI Chat API and return structured scores."""
        system_prompt = TRANSCRIPT_ANALYZER_SYSTEM.format(
            agent_config_json=agent_config.model_dump_json(indent=2),
            agent_role=agent_config.role,
            company_name=agent_config.company_name,
            scoring_criteria_json=json.dumps(
                [c.model_dump() for c in scoring_criteria], indent=2
            ),
        ) + VAPI_LLM_JSON_SUFFIX

        user_message = TRANSCRIPT_ANALYZER_USER.format(
            scenario_name=scenario_name,
            scenario_description=scenario_description,
            transcript=transcript,
        )

        last_error = None
        for attempt in range(MAX_RETRIES + 1):
            assistant_id = None
            try:
                assistant_id = self._create_utility_assistant(
                    name="analyzer",
                    system_prompt=system_prompt,
                    temperature=0.1,  # Very low for structured output
                    max_tokens=4096,
                )

                response_text = self._chat(assistant_id, user_message)
                analysis_keys = {"overall_score", "criterion_scores", "strengths", "weaknesses"}
                data = _extract_json(response_text, required_keys=analysis_keys)

                # Verify we got the top-level TranscriptAnalysis, not a nested object
                if not analysis_keys.issubset(data.keys()):
                    raise ValueError(
                        f"Extracted JSON missing required keys. Got: {list(data.keys())}, "
                        f"need: {analysis_keys}"
                    )

                # Clamp scores to valid range
                data = self._clamp_scores(data)

                return TranscriptAnalysis.model_validate(data)

            except Exception as e:
                last_error = e
                logger.warning(
                    "VapiChatBackend.analyze_transcript attempt %d/%d failed: %s",
                    attempt + 1,
                    MAX_RETRIES + 1,
                    e,
                )
            finally:
                if assistant_id:
                    self._delete_utility_assistant(assistant_id)

        raise last_error  # type: ignore[misc]

    def generate_improvements(
        self,
        current_config: BusinessAgentConfig,
        analyses: list[TranscriptAnalysis],
        scoring_criteria: list[ScoringCriterion],
        num_candidates: int = 3,
        custom_strategies: list[str] | None = None,
    ) -> tuple[list[BusinessAgentConfig], bool]:
        """Generate improved agent configs via VAPI Chat API."""
        strategies = custom_strategies or CANDIDATE_STRATEGIES
        candidates: list[BusinessAgentConfig] = []

        # Compute summary statistics (mirrors AnthropicClient logic)
        all_scores = [a.overall_score for a in analyses]
        overall_score = sum(all_scores) / len(all_scores) if all_scores else 0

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

        all_weaknesses: list[str] = []
        all_failures: list[str] = []
        for a in analyses:
            all_weaknesses.extend(a.weaknesses)
            all_failures.extend(a.critical_failures)
        common_weaknesses = list(dict.fromkeys(all_weaknesses))[:5]
        critical_failures = list(dict.fromkeys(all_failures))[:3]
        scenario_scores_str = f"Average: {overall_score:.1f}/10"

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
                logger.error(
                    "VapiChatBackend: Failed to generate candidate %d: %s", i, e
                )
                continue

            if stop:
                logger.info(
                    "VapiChatBackend: LLM signaled finish at candidate %d", i
                )
                return [], True

            if candidate is not None:
                candidates.append(candidate)

        return candidates, False

    def simulate_caller_response(
        self,
        agent_message: str,
        persona_name: str,
        persona_description: str,
        script_prompt: str,
        conversation_history: list[dict[str, str]],
    ) -> str:
        """Generate a simulated caller response via VAPI Chat API."""
        system_prompt = VAPI_LLM_CALLER_SYSTEM.format(
            persona_description=persona_description,
            script_prompt=script_prompt,
        )

        # Build conversation context
        history_text = ""
        if conversation_history:
            history_text = "\n\nConversation so far:\n"
            for msg in conversation_history:
                history_text += f"{msg['role']}: {msg['content']}\n"

        user_message = ANTHROPIC_CALLER_USER.format(
            agent_message=agent_message,
            persona_name=persona_name,
        ) + history_text

        assistant_id = None
        try:
            assistant_id = self._create_utility_assistant(
                name="caller",
                system_prompt=system_prompt,
                temperature=0.7,
                max_tokens=256,
            )
            return self._chat(assistant_id, user_message)
        finally:
            if assistant_id:
                self._delete_utility_assistant(assistant_id)

    # ----------------------------------------------------------------
    # Internal helpers
    # ----------------------------------------------------------------

    def _create_utility_assistant(
        self,
        name: str,
        system_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str:
        """Create a temporary utility assistant and return its ID."""
        ts = int(time.time())
        assistant_name = f"_llm_util_{name}_{ts}"

        if self.provider == "anthropic":
            model = AnthropicModel(
                provider="anthropic",
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system_prompt}],
            )
        else:
            model = OpenAiModel(
                provider="openai",
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system_prompt}],
            )

        assistant = self.vapi.client.assistants.create(
            name=assistant_name,
            model=model,
        )
        logger.debug("Created utility assistant: %s (id=%s, provider=%s, model=%s)", assistant_name, assistant.id, self.provider, self.model)
        return assistant.id

    def _delete_utility_assistant(self, assistant_id: str) -> None:
        """Delete a temporary utility assistant."""
        try:
            self.vapi.client.assistants.delete(id=assistant_id)
            logger.debug("Deleted utility assistant: %s", assistant_id)
        except Exception as e:
            logger.warning("Failed to delete utility assistant %s: %s", assistant_id, e)

    def _chat(self, assistant_id: str, message: str) -> str:
        """Send a message to an assistant via Chat API and return the text response."""
        chat = self.vapi.send_chat_message(
            assistant_id=assistant_id,
            message=message,
        )
        response = self.vapi.extract_chat_response(chat)
        if not response:
            raise ValueError("Empty response from VAPI Chat API")
        logger.info("VAPI Chat raw response (%d chars): %.200s", len(response), response)
        # Dump full response for debugging
        logger.debug("VAPI Chat FULL response:\n%s\n--- END RESPONSE ---", response)
        return response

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
        """Generate a single candidate config via VAPI Chat API."""
        system_prompt = CONFIG_OPTIMIZER_SYSTEM.format(
            current_config_json=current_config.model_dump_json(indent=2),
            overall_score=f"{overall_score:.1f}",
            scenario_scores=scenario_scores_str,
            worst_criteria=worst_criteria_str,
            common_weaknesses=json.dumps(common_weaknesses),
            critical_failures=json.dumps(critical_failures),
            strategy_description=strategy,
        ) + VAPI_LLM_EDIT_INSTRUCTIONS

        user_message = CONFIG_OPTIMIZER_USER.format(
            analyses_json=json.dumps(
                [a.model_dump() for a in analyses], indent=2
            ),
            strategy_description=strategy,
        )

        last_error = None
        for attempt in range(MAX_RETRIES + 1):
            assistant_id = None
            try:
                assistant_id = self._create_utility_assistant(
                    name="optimizer",
                    system_prompt=system_prompt,
                    temperature=0.1,  # Very low for structured output
                    max_tokens=4096,
                )

                response_text = self._chat(assistant_id, user_message)
                data = _extract_json(response_text, required_keys={"edits"})

                # Check for finish signal
                if data.get("should_finish", False):
                    reason = data.get("finish_reason", "No reason provided")
                    logger.info("VapiChatBackend: Finish signal — %s", reason)
                    return None, True

                # Apply edits
                return self._apply_edits(current_config, data.get("edits", []))

            except Exception as e:
                last_error = e
                logger.warning(
                    "VapiChatBackend._generate_single_candidate attempt %d/%d failed: %s",
                    attempt + 1,
                    MAX_RETRIES + 1,
                    e,
                )
            finally:
                if assistant_id:
                    self._delete_utility_assistant(assistant_id)

        raise last_error  # type: ignore[misc]

    def _apply_edits(
        self,
        base_config: BusinessAgentConfig,
        edits: list[dict[str, Any]],
    ) -> tuple[BusinessAgentConfig | None, bool]:
        """Apply edit operations to a config copy.

        Mirrors the logic from AnthropicClient._generate_single_candidate
        (lines 264-322 of anthropic_client.py).
        """
        candidate = deepcopy(base_config)
        any_changes = False

        for edit in edits:
            tool_name = edit.get("tool_name", "")
            params = edit.get("parameters", {})

            if tool_name == "FinishOptimization":
                parsed = FinishOptimization.model_validate(params)
                logger.info(
                    "FinishOptimization: %s (confidence: %.2f)",
                    parsed.reason,
                    parsed.confidence,
                )
                return None, True

            try:
                if tool_name == "EditSystemPrompt":
                    parsed = EditSystemPrompt.model_validate(params)
                    candidate.system_prompt = parsed.new_system_prompt
                    any_changes = True
                    logger.info("EditSystemPrompt: %s", parsed.reasoning[:100])

                elif tool_name == "EditFirstMessage":
                    parsed = EditFirstMessage.model_validate(params)
                    candidate.first_message = parsed.new_first_message
                    any_changes = True
                    logger.info("EditFirstMessage: %s", parsed.reasoning[:100])

                elif tool_name == "EditModelParams":
                    parsed = EditModelParams.model_validate(params)
                    if parsed.temperature is not None:
                        candidate.temperature = parsed.temperature
                    if parsed.max_tokens is not None:
                        candidate.max_tokens = parsed.max_tokens
                    any_changes = True
                    logger.info("EditModelParams: %s", parsed.reasoning[:100])

                elif tool_name == "EditPersonalityTraits":
                    parsed = EditPersonalityTraits.model_validate(params)
                    candidate.personality_traits = parsed.new_traits
                    any_changes = True
                    logger.info("EditPersonalityTraits: %s", parsed.reasoning[:100])

                elif tool_name == "EditGoals":
                    parsed = EditGoals.model_validate(params)
                    candidate.goals = parsed.new_goals
                    any_changes = True
                    logger.info("EditGoals: %s", parsed.reasoning[:100])

                elif tool_name == "EditObjectionHandling":
                    parsed = EditObjectionHandling.model_validate(params)
                    candidate.objection_handling_strategies = parsed.new_strategies
                    any_changes = True
                    logger.info("EditObjectionHandling: %s", parsed.reasoning[:100])

                else:
                    logger.warning("Unknown tool_name in edit: %s — skipping", tool_name)

            except Exception as e:
                logger.warning("Failed to apply edit %s: %s — skipping", tool_name, e)

        return (candidate if any_changes else None), False

    @staticmethod
    def _clamp_scores(data: dict) -> dict:
        """Clamp scores to valid 1.0-10.0 range."""
        if "overall_score" in data:
            data["overall_score"] = max(1.0, min(10.0, float(data["overall_score"])))
        if "criterion_scores" in data:
            for cs in data["criterion_scores"]:
                if "score" in cs:
                    cs["score"] = max(1.0, min(10.0, float(cs["score"])))
        return data
