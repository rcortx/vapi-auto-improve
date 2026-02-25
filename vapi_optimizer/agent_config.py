"""Pydantic models for all agent configuration schemas.

Defines the data contract for the entire optimization system:
- BusinessAgentConfig: LLM personality, goals, system prompt (what gets optimized)
- VapiAgentConfig: Voice, transcriber, VAPI-specific settings (stable infra)
- EvalConfig: Test scenarios, scoring criteria, iteration parameters
- Analysis/metadata models for tracking optimization state
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ============================================================
# Business Agent Config (optimized by Anthropic)
# ============================================================


class BusinessAgentConfig(BaseModel):
    """The 'brain' of the agent — what it says and how it behaves.

    This is the primary target of optimization. Anthropic analyzes
    transcripts and uses tool calls to modify these fields.
    """

    name: str = Field(description="Human-readable agent name")
    role: str = Field(description="Agent role, e.g. 'Sales Development Representative'")
    company_name: str = Field(description="Company the agent represents")
    company_description: str = Field(
        description="Brief description of the company/product"
    )

    system_prompt: str = Field(
        description="The full system prompt for the voice agent LLM"
    )
    first_message: str = Field(
        description="First message the agent says when call starts"
    )

    # LLM parameters
    model_provider: Literal["openai", "anthropic", "google", "groq", "custom-llm"] = (
        "openai"
    )
    model_name: str = "gpt-4o"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=250, description="Max tokens per response turn")

    # Personality and behavior
    personality_traits: list[str] = Field(
        default_factory=list,
        description="e.g. ['professional', 'empathetic', 'direct']",
    )
    goals: list[str] = Field(
        default_factory=list,
        description="e.g. ['Qualify leads by BANT', 'Book demo meetings']",
    )
    objection_handling_strategies: list[str] = Field(
        default_factory=list,
        description="Specific objection handling approaches",
    )


# ============================================================
# VAPI Agent Config (infrastructure — usually not optimized)
# ============================================================


class TranscriberConfig(BaseModel):
    """Speech-to-text configuration."""

    provider: Literal[
        "deepgram", "assembly-ai", "google", "openai", "gladia", "azure"
    ] = "deepgram"
    model: str = "nova-3"
    language: str = "en"


class VoiceConfig(BaseModel):
    """Text-to-speech voice configuration."""

    provider: Literal[
        "11labs", "playht", "cartesia", "deepgram", "azure", "openai"
    ] = "11labs"
    voice_id: str = Field(description="Provider-specific voice ID")
    stability: Optional[float] = None
    similarity_boost: Optional[float] = None


class AnalysisPlanConfig(BaseModel):
    """VAPI's built-in analysisPlan for automatic post-call analysis."""

    summary_prompt: str = Field(
        default="You are an expert note-taker. Summarize this sales call in 2-3 sentences, "
        "focusing on what was discussed, the prospect's needs, and the outcome.",
    )
    structured_data_prompt: str = Field(
        default="Extract the following structured data from this sales conversation.",
    )
    structured_data_schema: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prospect_name": {"type": "string"},
                "company_size": {"type": "string"},
                "budget_mentioned": {"type": "boolean"},
                "pain_points": {"type": "array", "items": {"type": "string"}},
                "next_steps": {"type": "string"},
                "demo_booked": {"type": "boolean"},
                "objections_raised": {"type": "array", "items": {"type": "string"}},
            },
        },
    )
    success_evaluation_prompt: str = Field(
        default="Evaluate whether this sales call was successful. Consider: "
        "Did the agent qualify the lead? Did they handle objections well? "
        "Did they move toward booking a demo? Was the conversation natural?",
    )
    success_evaluation_rubric: Literal[
        "NumericScale",
        "DescriptiveScale",
        "Checklist",
        "PassFail",
        "PercentageScale",
        "AutomaticRubric",
    ] = "NumericScale"


class VapiAgentConfig(BaseModel):
    """VAPI-specific configuration — voice, transcriber, call settings.

    These settings are usually stable and not changed during optimization.
    """

    transcriber: TranscriberConfig = Field(default_factory=TranscriberConfig)
    voice: VoiceConfig
    analysis_plan: AnalysisPlanConfig = Field(default_factory=AnalysisPlanConfig)

    # Call settings
    silence_timeout_seconds: int = 30
    max_duration_seconds: int = 600
    background_sound: Optional[str] = "office"
    hipaa_enabled: bool = False


# ============================================================
# Evaluation Config
# ============================================================


class TestScenario(BaseModel):
    """A single test scenario for automated conversation testing.

    The script_prompt describes the simulated caller's behavior.
    The rubric_questions define what the AI judge evaluates.
    """

    name: str = Field(
        description="Unique scenario identifier, e.g. 'budget_objection'"
    )
    description: str = Field(description="Human-readable scenario description")
    persona: str = Field(
        description="Description of the simulated caller persona"
    )
    script_prompt: str = Field(
        description="Multi-turn behavioral prompt for the AI tester / simulated caller"
    )
    rubric_questions: list[str] = Field(
        description="Questions an LLM uses to evaluate the agent's performance"
    )
    mock_user_messages: list[str] | None = Field(
        default=None,
        description="Scripted user messages for VAPI eval mock conversations. "
        "These are sent as the caller's side of the dialogue, one between each "
        "rubric evaluation. Should have len(rubric_questions) - 1 entries. "
        "If not provided, generic follow-ups are generated.",
    )
    judge_type: Literal["exact", "regex", "ai"] = "ai"
    weight: float = Field(
        default=1.0, description="Weight in overall scenario scoring"
    )


class ScoringCriterion(BaseModel):
    """A single criterion for Anthropic-based transcript evaluation."""

    name: str
    description: str
    weight: float = 1.0
    scoring_prompt: str = Field(
        description="Detailed prompt for Anthropic to score this criterion (1-10)"
    )


class EvalConfig(BaseModel):
    """Full evaluation configuration for a business agent."""

    test_scenarios: list[TestScenario] = Field(
        description="Different conversation scenarios to test"
    )
    scoring_criteria: list[ScoringCriterion] = Field(
        description="Criteria for Anthropic to score transcripts"
    )

    # Iteration settings
    num_candidates: int = Field(
        default=3, description="Number of candidate configs per iteration (K)"
    )
    max_iterations: int = Field(default=5)
    improvement_threshold: float = Field(
        default=0.3,
        description="Minimum improvement over baseline to accept a candidate",
    )
    plateau_window: int = Field(
        default=2,
        description="Stop if no improvement for this many consecutive iterations",
    )
    num_eval_runs_per_scenario: int = Field(
        default=2,
        description="Number of times to run each scenario for statistical confidence",
    )


# ============================================================
# Anthropic Tool Call Models (for config optimization)
# ============================================================


class EditSystemPrompt(BaseModel):
    """Modify the agent's system prompt."""

    new_system_prompt: str = Field(description="The complete new system prompt")
    reasoning: str = Field(description="Why this change should improve performance")


class EditFirstMessage(BaseModel):
    """Modify the agent's opening message."""

    new_first_message: str = Field(description="The new first message")
    reasoning: str = Field(description="Why this change should improve performance")


class EditModelParams(BaseModel):
    """Modify LLM parameters (temperature, max_tokens)."""

    temperature: Optional[float] = Field(
        None, description="New temperature (0.0-2.0)"
    )
    max_tokens: Optional[int] = Field(None, description="New max tokens per turn")
    reasoning: str = Field(description="Why this change should improve performance")


class EditPersonalityTraits(BaseModel):
    """Modify the agent's personality traits."""

    new_traits: list[str] = Field(
        description="Complete new list of personality traits"
    )
    reasoning: str = Field(description="Why this change should improve performance")


class EditGoals(BaseModel):
    """Modify the agent's goals."""

    new_goals: list[str] = Field(description="Complete new list of goals")
    reasoning: str = Field(description="Why this change should improve performance")


class EditObjectionHandling(BaseModel):
    """Modify objection handling strategies."""

    new_strategies: list[str] = Field(
        description="Complete new list of strategies"
    )
    reasoning: str = Field(description="Why this change should improve performance")


class FinishOptimization(BaseModel):
    """Signal that further optimization would yield diminishing returns."""

    reason: str = Field(description="Why further optimization would not help")
    confidence: float = Field(
        description="Confidence that we've reached near-optimal (0.0-1.0)",
        ge=0.0,
        le=1.0,
    )


# All tool models for Anthropic tool use
OPTIMIZATION_TOOLS = [
    EditSystemPrompt,
    EditFirstMessage,
    EditModelParams,
    EditPersonalityTraits,
    EditGoals,
    EditObjectionHandling,
    FinishOptimization,
]


# ============================================================
# Analysis & Scoring Results
# ============================================================


class CriterionScore(BaseModel):
    """Score for a single evaluation criterion."""

    criterion_name: str
    score: float = Field(description="Score from 1.0 to 10.0", ge=1.0, le=10.0)
    evidence: str = Field(
        description="Specific transcript quotes supporting this score"
    )
    suggestions: list[str] = Field(
        description="Specific improvement suggestions for this criterion"
    )


class TranscriptAnalysis(BaseModel):
    """Structured analysis of a single conversation transcript.

    Returned by Anthropic as a structured output.
    """

    overall_score: float = Field(description="Overall score 1.0-10.0", ge=1.0, le=10.0)
    criterion_scores: list[CriterionScore]
    strengths: list[str]
    weaknesses: list[str]
    critical_failures: list[str] = Field(
        default_factory=list,
        description="Deal-breaking failures (e.g., gave wrong info, was rude)",
    )
    improvement_priority: list[str] = Field(
        description="Ordered list of what to fix first"
    )


# ============================================================
# Optimization State & Metadata
# ============================================================


class VersionMetadata(BaseModel):
    """Metadata for a specific agent config version."""

    version: int
    parent_version: Optional[int] = None
    timestamp: str
    overall_score: float
    scenario_scores: dict[str, float] = Field(default_factory=dict)
    criterion_scores: dict[str, float] = Field(default_factory=dict)
    improvement_summary: str = ""
    changes_made: list[str] = Field(default_factory=list)
    vapi_assistant_id: Optional[str] = None


class IterationResult(BaseModel):
    """Result of a single optimization iteration."""

    iteration: int
    baseline_version: int
    baseline_score: float
    candidate_scores: list[float]
    best_candidate_index: int
    best_candidate_score: float
    accepted: bool
    changes_summary: str
    new_version: Optional[int] = None


class OptimizationStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    PLATEAU = "plateau"
    EARLY_STOP = "early_stop"
    ERROR = "error"


class OptimizationState(BaseModel):
    """Tracks the state of the full optimization run."""

    agent_name: str
    starting_version: int
    current_version: int
    best_version: int
    best_score: float
    iteration_history: list[IterationResult] = Field(default_factory=list)
    status: OptimizationStatus = OptimizationStatus.RUNNING
    total_api_calls: int = 0
