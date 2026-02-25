"""VAPI Voice Agent Optimization System.

Automatically improves voice agent performance through iterative
evaluation and optimization using VAPI + LLM APIs (Anthropic, VAPI Chat, etc.).
"""

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    VapiAgentConfig,
    EvalConfig,
    AnalysisPlanConfig,
    TestScenario,
    ScoringCriterion,
    TranscriptAnalysis,
    CriterionScore,
    VersionMetadata,
    OptimizationState,
    IterationResult,
)
from vapi_optimizer.config_manager import ConfigManager
from vapi_optimizer.anthropic_client import AnthropicClient
from vapi_optimizer.vapi_client import VapiClient
from vapi_optimizer.conversation_runner import ConversationRunner
from vapi_optimizer.evaluator import Evaluator
from vapi_optimizer.optimizer import Optimizer
from vapi_optimizer.transcript_store import TranscriptStore
from vapi_optimizer.llm_backend import LLMBackend
from vapi_optimizer.vapi_llm_client import VapiChatBackend
from vapi_optimizer.llm_provider import LLMProvider

__all__ = [
    "BusinessAgentConfig",
    "VapiAgentConfig",
    "EvalConfig",
    "AnalysisPlanConfig",
    "TestScenario",
    "ScoringCriterion",
    "TranscriptAnalysis",
    "CriterionScore",
    "VersionMetadata",
    "OptimizationState",
    "IterationResult",
    "ConfigManager",
    "AnthropicClient",
    "VapiClient",
    "ConversationRunner",
    "Evaluator",
    "Optimizer",
    "TranscriptStore",
    "LLMBackend",
    "VapiChatBackend",
    "LLMProvider",
]
