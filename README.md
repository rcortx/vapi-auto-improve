# VAPI Voice Agent Optimization System

Automatically improves a VAPI voice agent's performance through iterative evaluation and optimization. Built for the VAPI take-home assignment.

## Quick Start

### Prerequisites

- Python 3.12+
- [Poetry](https://python-poetry.org/) for dependency management
- VAPI API key ([get one here](https://dashboard.vapi.ai/)) — **required**
- Anthropic API key ([get one here](https://console.anthropic.com/)) — **optional** (system falls back to VAPI Chat API)
- PortAudio (only needed for manual voice testing): `brew install portaudio`

### Setup

```bash
# Clone and enter the project
git clone <repo-url>
cd learn-ml

# Install dependencies
poetry install

# Set up API keys
cp .env.example .env
# Edit .env and add your keys:
#   VAPI_API_KEY=your_vapi_key          (required)
#   ANTHROPIC_API_KEY=your_anthropic_key (optional — omit to use VAPI-only mode)
```

### Run the Optimization

```bash
# Quick test full CMD:
poetry run python -m vapi_optimizer -v --log-file /tmp/vapi_opt.log optimize --agent sdr_agent --max-iterations 1 --candidates 1 --mode eval 2>&1

# Full optimization loop (automated, no mic needed)
poetry run python -m vapi_optimizer optimize --agent sdr_agent

# With custom parameters
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent \
    --max-iterations 3 \
    --candidates 2 \
    --mode eval

# Using chat-based testing (Anthropic caller fallback, no audio)
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent \
    --mode chat

# With manual voice validation (requires microphone)
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent \
    --manual
```

### Other Commands

```bash
# Evaluate the current/latest agent version
poetry run python -m vapi_optimizer evaluate --agent sdr_agent

# Evaluate a specific version
poetry run python -m vapi_optimizer evaluate --agent sdr_agent --version 0

# Show optimization history
poetry run python -m vapi_optimizer history --agent sdr_agent

# List all agents
poetry run python -m vapi_optimizer list
```

### Interactive Notebook

```bash
poetry run jupyter lab notebooks/vapi_optimizer_interactive.ipynb
```

The notebook lets you:
- Inspect and modify agent configs
- Run individual test scenarios
- Stream real-time Anthropic analysis
- Manual voice testing (with mic)
- Run the full optimization loop
- Visualize score progression with Plotly charts

## Architecture

```
vapi_optimizer/          # Main Python package
├── agent_config.py      # Pydantic models (data contract for the system)
├── llm_backend.py       # LLMBackend Protocol — provider-agnostic LLM interface
├── anthropic_client.py  # AnthropicBackend: Claude structured output + tool calls
├── vapi_llm_client.py   # VapiChatBackend: GPT-4o via VAPI Chat API (fallback)
├── llm_provider.py      # LLMProvider: automatic failover with circuit breaker
├── vapi_client.py       # VAPI server SDK: assistants, evals, calls, chat
├── conversation_runner.py # 3 test modes: VAPI evals, LLM chat, manual voice
├── evaluator.py         # Dual-layer evaluation (30% VAPI + 70% LLM analysis)
├── optimizer.py         # Core optimization loop
├── config_manager.py    # Version management, config merging
├── transcript_store.py  # Descriptive transcript storage
├── prompts.py           # Centralized prompt templates
└── cli.py               # CLI entry point

agents_config/           # Agent configurations (JSON files)
└── sdr_agent/
    ├── business_config.json   # System prompt, goals, personality (OPTIMIZED)
    ├── vapi_config.json       # Voice, transcriber, VAPI settings (STABLE)
    ├── eval_config.json       # Test scenarios, scoring criteria
    └── versions/              # Versioned snapshots
        ├── v0/                # Baseline
        ├── v1/                # After iteration 1
        └── ...

transcripts/             # Saved conversation transcripts
└── sdr_agent/
    └── *.json           # Descriptive filenames with version, scenario, timestamp

notebooks/
└── vapi_optimizer_interactive.ipynb
```

## How It Works

### 1. Testing (Automated)

The system uses **VAPI's Evals API** to run mock conversations — no microphone or human voice needed. An AI tester simulates the caller following predefined personas and scripts. AI judges evaluate each agent response against rubric questions.

Three testing modes are available:
- **`eval`** (default): VAPI Evals API — full voice pipeline simulation with AI judges
- **`chat`**: Anthropic simulates the caller, VAPI Chat API provides agent responses — text only, faster
- **`manual`**: Human speaks with the agent via microphone using `vapi_python` SDK

### 2. Evaluation (Dual-Layer)

Each conversation is scored on two layers:
- **VAPI layer** (30% weight): Pass/fail per rubric question via AI judges
- **LLM analysis layer** (70% weight): Deep transcript analysis scoring 5 criteria (1-10 scale)

The LLM analysis layer uses whichever provider is available (Anthropic Claude or VAPI Chat GPT-4o) — see [LLM Provider Architecture](#llm-provider-architecture) below.

The 5 test scenarios cover: warm lead qualification, budget objection, competitor comparison, cold/uninterested prospect, and technical questions.

### 3. Optimization (LLM + Config Edits)

After evaluation, the LLM analyzes all transcripts and generates K=3 candidate improved configs:
- **Candidate 0**: Fix the worst-scoring criterion
- **Candidate 1**: Fix critical failures
- **Candidate 2**: Holistic improvement

With Anthropic, config edits are generated via native tool calls. With VAPI Chat (GPT-4o), the same edits are returned as JSON-in-text. Both produce the same `BusinessAgentConfig` modifications. The `FinishOptimization` signal lets the LLM indicate when further improvement isn't worthwhile.

### 4. Validation & Acceptance

Each candidate is tested through the same test suite. The best candidate is accepted only if it scores higher than baseline + threshold (0.3 points). If no improvement occurs for 2 consecutive iterations, the optimizer stops (plateau detection).

## LLM Provider Architecture

The system uses a **provider-agnostic LLM interface** (`LLMBackend` Protocol) that decouples the optimization logic from any specific LLM vendor. Any provider that implements three methods — `analyze_transcript`, `generate_improvements`, `simulate_caller_response` — can power the system.

### Provider Implementations

| Provider | Class | Model | How It Works |
|----------|-------|-------|-------------|
| **Anthropic** (primary) | `AnthropicClient` | Claude Sonnet 4.6 | Native structured output + tool calls. Most capable. |
| **VAPI Chat** (fallback) | `VapiChatBackend` | GPT-4o via VAPI | Creates temp utility assistants, Chat API, JSON-in-text parsing. Always available if you have a VAPI key. |

### `LLMBackend` Protocol

```python
class LLMBackend(Protocol):
    def analyze_transcript(...) -> TranscriptAnalysis
    def generate_improvements(...) -> tuple[list[BusinessAgentConfig], bool]
    def simulate_caller_response(...) -> str
```

Both `AnthropicClient` and `VapiChatBackend` satisfy this Protocol, as does `LLMProvider` itself (it's composable).

### `LLMProvider` — Automatic Failover

`LLMProvider` wraps a primary and fallback backend. Every LLM call follows this flow:

1. Try the **primary** backend (Anthropic)
2. If it fails (auth error, rate limit, timeout, etc.) → log the error → try the **fallback** (VAPI Chat)
3. If fallback also fails → raise the error

A **circuit breaker** tracks consecutive primary failures. After 3 consecutive failures, the primary is bypassed entirely for the rest of the session — calls go directly to fallback, eliminating retry latency.

```
LLMProvider
├── primary: AnthropicClient (optional — can be None)
├── fallback: VapiChatBackend (always available)
└── circuit breaker: skip primary after 3 consecutive failures
```

### VAPI Chat API as LLM Backend

**Why JSON-in-text?** VAPI's Chat API has two constraints:
- **Tool calls** require a webhook server URL — they can't be returned inline from the Chat API
- **Structured outputs** are only available for post-call analysis, not real-time Chat API responses

So `VapiChatBackend` instructs GPT-4o to return JSON as plain text, then uses robust multi-strategy extraction:

1. **Direct parse** — `json.loads(text)`
2. **Fix truncated braces** — VAPI Chat sometimes strips the leading `{` from responses. If the text starts with a JSON key pattern (`"key":`), prepend `{` and re-parse.
3. **Markdown code fence** — extract from `` ```json ... ``` ``
4. **Brace-depth scan** — find all `{...}` objects, return the largest one

Each method call creates a temporary VAPI assistant (`_llm_util_{name}_{timestamp}`), sends one Chat API request, parses the response, and deletes the assistant in a `finally` block.

### Running Without Anthropic

The system is fully functional with only a VAPI API key:

```bash
# .env — only VAPI key needed
VAPI_API_KEY=your_vapi_key
# ANTHROPIC_API_KEY is optional — omit or leave empty

# All commands work in VAPI-only mode
poetry run python -m vapi_optimizer optimize --agent sdr_agent
poetry run python -m vapi_optimizer evaluate --agent sdr_agent
poetry run python -m vapi_optimizer list
```

When `ANTHROPIC_API_KEY` is not set, the CLI prints a warning and creates `LLMProvider(primary=None, fallback=VapiChatBackend)` — all LLM calls route directly to VAPI Chat (GPT-4o).

### Adding a New Provider

To add a new LLM provider (e.g., OpenAI direct, Gemini, local models):

1. Create a class implementing the three `LLMBackend` methods
2. Wire it into `cli.py` alongside the existing providers
3. Pass it to `LLMProvider` as primary or fallback

No changes needed to the evaluator, optimizer, or conversation runner — they only depend on the `LLMBackend` Protocol.

## Fallback & Resilience

### Default Behavior

```
Anthropic (Claude Sonnet 4.6)       VAPI Chat (GPT-4o)
       │                                  │
       ▼                                  ▼
   ┌──────────────────────────────────────────┐
   │           LLMProvider                     │
   │  primary ────► try Anthropic first        │
   │     │                                     │
   │  on failure ──► try VAPI Chat fallback    │
   │     │                                     │
   │  circuit breaker: 3 failures ──► skip     │
   │    primary for rest of session            │
   └──────────────────────────────────────────┘
```

### Failure Scenarios

| Scenario | What Happens | System Behavior |
|----------|-------------|-----------------|
| **No Anthropic key** | `LLMProvider(primary=None, fallback=vapi_chat)` | Runs entirely on VAPI Chat API (GPT-4o). Fully functional. |
| **Anthropic credits exhausted mid-run** | First few calls succeed, then 401/402 errors | Circuit breaker activates after 3 failures. Remaining iterations use VAPI Chat. |
| **Anthropic rate limited** | 429 errors from Anthropic | Falls back to VAPI Chat per-call. Circuit breaker may activate if persistent. |
| **VAPI Chat API also fails** | Both providers down | Evaluator falls back to neutral 5.0 score; optimizer stops early. Terminal state. |
| **JSON parsing failure from GPT-4o** | Invalid or malformed JSON in response | Candidate skipped (warning logged). Other candidates still generated. Retried up to 3 times per call. |
| **Orphaned temp assistants** | Rate limits during cleanup `finally` block | Named `_llm_util_*` for identification. Can be cleaned up manually via VAPI dashboard. Cleanup test verifies no orphans. |
| **Mixed-provider scores in same run** | Anthropic scored some transcripts, VAPI scored others | Same 1-10 scale, but may have systematic bias. Each call is independent. Documented as expected behavior. |
| **Provider switch mid-iteration** | Anthropic fails partway through evaluating candidates | Acceptable — each LLM call is independent. Iteration results remain valid. |
| **Network timeout** | TCP connection hangs | Python SDK raises timeout exception → caught by fallback logic → VAPI Chat tried. |

### Circuit Breaker Details

The circuit breaker prevents wasting time on a known-broken primary:

- **Threshold**: 3 consecutive failures (configurable via `CIRCUIT_BREAKER_THRESHOLD`)
- **Activation**: After 3 consecutive primary failures, `_circuit_open = True`
- **Effect**: All subsequent calls skip the primary and go directly to fallback
- **Reset**: Any successful primary call resets the counter to 0 and closes the circuit
- **Scope**: Per-session (resets when the process restarts)

### Retry Logic

`VapiChatBackend` methods that require JSON parsing (`analyze_transcript`, `generate_improvements`) retry up to 3 times (MAX_RETRIES = 2, so 3 total attempts) with fresh utility assistant creation on each attempt. `simulate_caller_response` does not retry since it returns plain text.

## Configuration

### Agent Config (`business_config.json`)

This is what gets optimized:

```json
{
    "name": "SDR Agent - TechCorp",
    "role": "Sales Development Representative",
    "system_prompt": "You are Alex, a friendly SDR for TechCorp...",
    "first_message": "Hi there! Thanks for your interest...",
    "model_provider": "openai",
    "model_name": "gpt-4o",
    "temperature": 0.7,
    "max_tokens": 250,
    "personality_traits": ["professional", "empathetic", "curious"],
    "goals": ["Qualify leads by BANT", "Book demo meetings", ...],
    "objection_handling_strategies": [...]
}
```

### Eval Config (`eval_config.json`)

Drives the testing and iteration parameters:

```json
{
    "test_scenarios": [...],       // 5 scenarios with personas and rubrics
    "scoring_criteria": [...],     // 5 criteria with weights
    "num_candidates": 3,           // K candidates per iteration
    "max_iterations": 5,           // Max optimization rounds
    "improvement_threshold": 0.3,  // Min improvement to accept
    "plateau_window": 2,           // Stop after N rounds without improvement
    "num_eval_runs_per_scenario": 2  // Runs per scenario for confidence
}
```

## Output

### Transcripts

Saved to `transcripts/sdr_agent/` with descriptive filenames:

```
v0_baseline_warm-lead-qualification_run1_2026-02-25T14-30-00.json
v0_candidate0_budget-objection_improve-prompt_run1_2026-02-25T14-35-00.json
v1_baseline_competitor-comparison_run2_2026-02-25T14-40-00.json
```

Each transcript file includes the raw conversation, VAPI analysis, Anthropic analysis, and the agent config snapshot.

### Version History

```bash
$ poetry run python -m vapi_optimizer history --agent sdr_agent

Version History for sdr_agent:
------------------------------------------------------------
  v0
    Score: 5.20/10
    Summary: Initial baseline

  v1 (from v0)
    Score: 6.40/10
    Summary: prompt-goals-objections
    Changes: Improved BANT qualification, shorter responses

  v2 (from v1)
    Score: 6.80/10
    Summary: prompt-personality
    Changes: Added empathy cues, better closing technique
```

## API Cost Estimate

Per optimization run (5 iterations, K=3, 5 scenarios, 2 runs each):

**With Anthropic (primary mode):**

| Component | Calls | Est. Cost |
|-----------|-------|-----------|
| VAPI Eval runs | ~130 | Depends on VAPI plan |
| Anthropic analysis | ~130 | ~$5-10 (Sonnet 4.6) |
| Anthropic optimization | ~15 | ~$2-5 |
| **Total** | | **~$10-20 + VAPI** |

**VAPI-only mode (no Anthropic):**

| Component | Calls | Est. Cost |
|-----------|-------|-----------|
| VAPI Eval runs | ~130 | Depends on VAPI plan |
| VAPI Chat API (GPT-4o analysis) | ~130 | Included in VAPI plan |
| VAPI Chat API (GPT-4o optimization) | ~15 | Included in VAPI plan |
| **Total** | | **VAPI plan only** |

Reduce costs with `--max-iterations 2 --candidates 2`.

## Testing

### Running Tests

```bash
# Unit tests only (no API keys needed, fast)
poetry run python tests/test_integration.py --unit

# Full test suite (requires VAPI_API_KEY, optionally ANTHROPIC_API_KEY)
poetry run python tests/test_integration.py
```

### Test Coverage

| Section | Tests | API Required |
|---------|-------|-------------|
| Config management | 5 | None |
| Evaluator scoring logic | 2 | None |
| Optimization loop | 3 | None |
| Transcript cleaning & storage | 2 | None |
| JSON extraction (pure logic) | 6 | None |
| LLMBackend Protocol conformance | 3 | VAPI |
| VAPI assistant CRUD + eval pipeline | 2 | VAPI |
| Anthropic structured analysis | 1 | Anthropic |
| VapiChatBackend integration | 4 | VAPI |
| LLMProvider integration (fallback, circuit breaker) | 3 | VAPI |
| End-to-end pipeline (chat mode, evaluator, optimization) | 3 | VAPI |

All integration tests use real API calls — zero mocks for API interactions.

## Design Document

See [vapi_assignment_design.md](vapi_assignment_design.md) for detailed architecture diagrams, evaluation methodology, and design decisions.
