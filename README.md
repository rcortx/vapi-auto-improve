# VAPI Voice Agent Optimization System

Automatically improves a VAPI voice agent's performance through iterative evaluation and optimization. Built for the VAPI take-home assignment.

## Quick Start

### Prerequisites

- Python 3.13+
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

**Simplest e2e test first** — uses `basic_eval_config.json` (1 scenario, 1 run, 1 candidate). Takes ~2 minutes, minimal API usage:

```bash
poetry run python -m vapi_optimizer -v --log-file /tmp/vapi_opt.log \
    optimize --agent sdr_agent --eval-config basic_eval_config.json
```

Watch progress: `tail -f /tmp/vapi_opt.log`

This runs the full pipeline: eval → analyze transcript → generate 1 improved config → test it → accept/reject. If it works, you know the system is functional end-to-end.

**Full optimization** (5 scenarios, 2 runs each, 3 candidates, up to 5 iterations):

```bash
# Full optimization loop (automated, no mic needed)
poetry run python -m vapi_optimizer optimize --agent sdr_agent

# With custom parameters and log file (tail -f to watch progress)
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent \
    --max-iterations 3 \
    --candidates 2 \
    --log-file /tmp/vapi_opt.log

# Using VAPI Evals API mode (AI judges, full voice pipeline simulation)
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent \
    --mode eval

# With manual voice validation (requires microphone)
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent \
    --manual
```

The `--eval-config` flag lets you choose which eval config file to use (must exist in `agents_config/sdr_agent/`). Defaults to `eval_config.json` (full 5-scenario suite).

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
├── vapi_llm_client.py   # VapiChatBackend: Claude Sonnet 4.5 via VAPI Chat API (fallback)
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
    ├── business_config.json       # System prompt, goals, personality (OPTIMIZED)
    ├── vapi_config.json           # Voice, transcriber, VAPI settings (STABLE)
    ├── eval_config.json           # Full test suite (5 scenarios, 2 runs each)
    ├── basic_eval_config.json     # Minimal smoke test (1 scenario, 1 run, 1 candidate)
    └── versions/                  # Versioned snapshots
        ├── v0/                    # Baseline
        ├── v1/                    # After iteration 1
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
- **`chat`** (default): LLM simulates the caller, VAPI Chat API provides agent responses — text only, works out-of-the-box with just a VAPI key
- **`eval`**: VAPI Evals API — full voice pipeline simulation with AI judges
- **`manual`**: Human speaks with the agent via microphone using `vapi_python` SDK

### 2. Evaluation (Dual-Layer)

Each conversation is scored on two layers:
- **VAPI layer** (30% weight): Pass/fail per rubric question via AI judges
- **LLM analysis layer** (70% weight): Deep transcript analysis scoring 5 criteria (1-10 scale)

The LLM analysis layer uses whichever provider is available — Anthropic direct (Claude Sonnet 4.6) or VAPI Chat fallback (Claude Sonnet 4.5) — see [LLM Provider Architecture](#llm-provider-architecture) below.

The 5 test scenarios cover: warm lead qualification, budget objection, competitor comparison, cold/uninterested prospect, and technical questions.

### 3. Optimization (LLM + Config Edits)

After evaluation, the LLM analyzes all transcripts and generates K=3 candidate improved configs:
- **Candidate 0**: Fix the worst-scoring criterion
- **Candidate 1**: Fix critical failures
- **Candidate 2**: Holistic improvement

With Anthropic, config edits are generated via native tool calls. With VAPI Chat (Claude Sonnet 4.5), the same edits are returned as JSON-in-text. Both produce the same `BusinessAgentConfig` modifications. The `FinishOptimization` signal lets the LLM indicate when further improvement isn't worthwhile.

### 4. Validation & Acceptance

Each candidate is tested through the same test suite. The best candidate is accepted only if it scores higher than baseline + threshold (0.3 points). If no improvement occurs for 2 consecutive iterations, the optimizer stops (plateau detection).

## LLM Provider Architecture

The system uses a **provider-agnostic LLM interface** (`LLMBackend` Protocol) that decouples the optimization logic from any specific LLM vendor. Any provider that implements three methods — `analyze_transcript`, `generate_improvements`, `simulate_caller_response` — can power the system.

### Provider Implementations

| Provider | Class | Model | How It Works |
|----------|-------|-------|-------------|
| **Anthropic** (primary) | `AnthropicClient` | Claude Sonnet 4.6 | Native structured output + tool calls. Most capable. |
| **VAPI Chat** (fallback) | `VapiChatBackend` | Claude Sonnet 4.5 via VAPI | Creates temp utility assistants, Chat API, JSON-in-text parsing. Always available if you have a VAPI key. |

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

So `VapiChatBackend` instructs Claude Sonnet 4.5 to return JSON as plain text, then uses robust multi-strategy extraction with a `required_keys` parameter to ensure the correct top-level object is returned (e.g., `TranscriptAnalysis` instead of a nested `CriterionScore`):

1. **Direct parse** — `json.loads(text)`
2. **Fix missing braces** — VAPI Chat sometimes strips the leading `{` and/or trailing `}`. The `_brace_fix_variants()` helper tries all combinations.
3. **Markdown code fence** — extract from `` ```json ... ``` `` (both closed and unclosed fences). Applies brace-fix variants and `_repair_malformed_json()` which fixes common LLM output errors like missing `{"criterion_name":` before array elements.
4. **Brace-depth scan** — find all `{...}` objects, prefer those containing `required_keys`, fall back to largest.

All strategies check `required_keys` before returning — results without required keys are saved as fallback candidates so later strategies can find the correct object. Each method call creates a temporary VAPI assistant (`_llm_util_{name}_{timestamp}`), sends one Chat API request, parses the response, and deletes the assistant in a `finally` block.

### Known VAPI Chat JSON Parsing Quirks

When using `VapiChatBackend` (Claude Sonnet 4.5 via VAPI Chat API), we observed several JSON response anomalies that the multi-strategy extractor handles:

| Quirk | Example | How It's Handled |
|-------|---------|-----------------|
| **Missing opening `{`** | Response starts with `"overall_score": 4.2, ...` instead of `{"overall_score": ...` | `_brace_fix_variants()` prepends `{` and retries |
| **Missing code fence + opening `{`** | Response has `` ```json\n  "overall_score": 4.2 `` — fence present but `{` stripped inside | Strategy 3 extracts fence content, then `_brace_fix_variants()` fixes it |
| **Malformed JSON in arrays** | Model drops `{"criterion_name":` before array elements: `},\n  "conversation_flow",\n  "score": 5.5` | `_repair_malformed_json()` regex re-inserts the missing object opener |
| **Nested object returned instead of root** | `_extract_json` returns a `CriterionScore` (4 keys) instead of `TranscriptAnalysis` (6 keys) | `required_keys` parameter ensures all strategies prefer the full top-level object |
| **Extreme stripping** | Response starts with ` 7.8,\n  "criterion_scores":` — code fence, `{`, AND first key stripped | Falls back to brace-depth scan; may fail if too much content is stripped. Retried up to 3 times. |

**Rate limits**: VAPI Chat API may return 429 errors after many rapid requests. The system retries with backoff, but sustained rate limiting (e.g., from multiple test runs in quick succession) can cause failures. Wait 1-2 minutes between runs if you hit rate limits.

**Recommendation**: If you encounter persistent JSON parsing failures or rate limits during a full optimization run (5 scenarios × 2 runs = 20+ LLM calls), try the minimal config first:

```bash
poetry run python -m vapi_optimizer optimize \
    --agent sdr_agent --eval-config basic_eval_config.json
```

This uses only 1 scenario with 1 run (2 LLM analysis calls + 1 improvement call total), which is much less likely to hit rate limits or accumulate parsing failures.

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

When `ANTHROPIC_API_KEY` is not set, the CLI prints a warning and creates `LLMProvider(primary=None, fallback=VapiChatBackend)` — all LLM calls route directly to VAPI Chat (Claude Sonnet 4.5).

### Adding a New Provider

To add a new LLM provider (e.g., OpenAI direct, Gemini, local models):

1. Create a class implementing the three `LLMBackend` methods
2. Wire it into `cli.py` alongside the existing providers
3. Pass it to `LLMProvider` as primary or fallback

No changes needed to the evaluator, optimizer, or conversation runner — they only depend on the `LLMBackend` Protocol.

## Fallback & Resilience

### Default Behavior

```
Anthropic (Claude Sonnet 4.6)       VAPI Chat (Claude Sonnet 4.5)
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
| **No Anthropic key** | `LLMProvider(primary=None, fallback=vapi_chat)` | Runs entirely on VAPI Chat API (Claude Sonnet 4.5). Fully functional. |
| **Anthropic credits exhausted mid-run** | First few calls succeed, then 401/402 errors | Circuit breaker activates after 3 failures. Remaining iterations use VAPI Chat. |
| **Anthropic rate limited** | 429 errors from Anthropic | Falls back to VAPI Chat per-call. Circuit breaker may activate if persistent. |
| **VAPI Chat API also fails** | Both providers down | Evaluator falls back to neutral 5.0 score; optimizer stops early. Terminal state. |
| **JSON parsing failure from Claude Sonnet 4.5** | Invalid or malformed JSON in response | Multi-strategy extractor with `_repair_malformed_json()` handles most cases. If all strategies fail, candidate is skipped (warning logged). Retried up to 3 times per call. |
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

### Eval Config (`eval_config.json` / `basic_eval_config.json`)

Drives the testing and iteration parameters. Two configs are provided:

| Config | Scenarios | Runs/Scenario | Candidates | Iterations | Use Case |
|--------|-----------|---------------|------------|------------|----------|
| `eval_config.json` (default) | 5 | 2 | 3 | 5 | Full optimization with statistical confidence |
| `basic_eval_config.json` | 1 | 1 | 1 | 1 | Quick e2e smoke test (~2 min, minimal API usage) |

Select which config to use with `--eval-config`:

```bash
# Quick smoke test
poetry run python -m vapi_optimizer optimize --agent sdr_agent --eval-config basic_eval_config.json

# Full suite (default)
poetry run python -m vapi_optimizer optimize --agent sdr_agent
```

Config structure:

```json
{
    "test_scenarios": [...],       // Scenarios with personas and rubrics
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
| VAPI Chat API (Claude Sonnet 4.5 analysis) | ~130 | Included in VAPI plan |
| VAPI Chat API (Claude Sonnet 4.5 optimization) | ~15 | Included in VAPI plan |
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
| JSON extraction (pure logic) | 11 | None |
| LLMBackend Protocol conformance | 3 | VAPI |
| VAPI assistant CRUD + eval pipeline | 2 | VAPI |
| Anthropic structured analysis | 1 | Anthropic |
| VapiChatBackend integration | 4 | VAPI |
| LLMProvider integration (fallback, circuit breaker) | 3 | VAPI |
| End-to-end pipeline (chat mode, evaluator, optimization) | 3 | VAPI |

All integration tests use real API calls — zero mocks for API interactions.

## Design Document

See [vapi_assignment_design.md](vapi_assignment_design.md) for detailed architecture diagrams, evaluation methodology, and design decisions.
