# Voice Agent Optimization System — Design Document

## Problem Statement

VAPI enables businesses to deploy voice AI agents, but improving them today is manual: listen to calls, identify issues, tweak prompts, deploy, repeat. This doesn't scale across hundreds of agents or nuanced conversational quality.

**Goal**: Build a system that automatically improves a VAPI voice agent's performance through iterative evaluation and optimization — with measurable, reproducible results.

## Approach

We chose the **Sales Development Representative (SDR)** use case: an agent that qualifies leads, handles objections, and books demo meetings. The system uses a closed-loop optimization cycle:

1. **Test** the current agent via automated conversations
2. **Evaluate** using dual-layer scoring (VAPI + LLM analysis)
3. **Analyze** transcripts to identify weaknesses
4. **Generate** K candidate improved configs via LLM (Anthropic or VAPI Chat)
5. **Validate** each candidate through the same test suite
6. **Accept** the best candidate if it beats the baseline
7. **Iterate** until performance plateaus

## Architecture

```mermaid
flowchart TD
    A["Agent Config v0<br/>(JSON files)"] --> B["Config Manager<br/>merge configs"]
    B --> C["VAPI Client<br/>create assistant"]
    C --> D{"Testing Mode"}
    D -->|"Automated<br/>(primary)"| E["Conversation Runner<br/>VAPI Evals API"]
    D -->|"Chat fallback"| F["LLM Caller<br/>+ VAPI Chat API"]
    D -->|"Manual (mic)"| G["vapi_python<br/>voice client"]
    E --> H["Evaluator<br/>dual-layer scoring"]
    F --> H
    G --> H
    H --> LP["LLMProvider<br/>primary → fallback"]
    LP -->|"primary"| AC["AnthropicClient<br/>Claude Sonnet 4.6<br/>structured output + tools"]
    LP -->|"fallback"| VC["VapiChatBackend<br/>Claude Sonnet 4.5 via VAPI Chat<br/>JSON-in-text"]
    AC --> I["analyze + generate<br/>K candidates"]
    VC --> I
    I --> J["Optimizer<br/>test candidates"]
    J --> E
    J --> K{"Best > baseline<br/>+ threshold?"}
    K -->|Yes| L["Save v(n+1)<br/>new baseline"]
    K -->|No| M{"Plateau<br/>reached?"}
    M -->|No| LP
    M -->|Yes| N["Stop<br/>return best"]
    L --> LP
```

## Config Architecture

We separate concerns into three config files per business agent:

```mermaid
flowchart LR
    subgraph "agents_config/sdr_agent/"
        BC["business_config.json<br/>━━━━━━━━━━━━<br/>system_prompt<br/>first_message<br/>model params<br/>personality<br/>goals<br/>objection strategies"]
        VC["vapi_config.json<br/>━━━━━━━━━━━━<br/>transcriber (STT)<br/>voice (TTS)<br/>analysis_plan<br/>call settings"]
        EC["eval_config.json<br/>━━━━━━━━━━━━<br/>test_scenarios<br/>scoring_criteria<br/>iteration params<br/>(K, threshold, etc.)"]
    end

    BC -->|"optimized by<br/>LLM Provider"| OPT["Optimization<br/>Loop"]
    VC -->|"stable infra<br/>(not optimized)"| OPT
    EC -->|"drives testing<br/>and evaluation"| OPT
```

**Why separate?** The business config (what the agent says) changes during optimization. The VAPI config (how it sounds) stays stable. The eval config (how we test) is the objective function.

## Optimization Algorithm

```mermaid
sequenceDiagram
    participant O as Optimizer
    participant V as VAPI API
    participant LP as LLMProvider
    participant A as Anthropic (primary)
    participant VG as VAPI Chat Claude Sonnet 4.5 (fallback)
    participant FS as Filesystem

    O->>FS: Load latest configs
    O->>V: Create assistant (merged config)
    O->>V: Run 5 scenarios x 2 runs each
    V-->>O: Transcripts + eval results
    O->>LP: Analyze transcripts
    LP->>A: Try Anthropic (structured output)
    alt Anthropic succeeds
        A-->>LP: TranscriptAnalysis
    else Anthropic fails
        LP->>VG: Fallback to VAPI Chat (JSON-in-text)
        VG-->>LP: TranscriptAnalysis
    end
    LP-->>O: TranscriptAnalysis (scores, weaknesses)
    O->>FS: Save baseline transcripts

    loop Iterate (up to max_iterations)
        O->>LP: Generate K=3 candidates
        Note over LP: Strategy 0: Fix worst criterion<br/>Strategy 1: Fix critical failures<br/>Strategy 2: Holistic improvement
        LP-->>O: K modified BusinessAgentConfigs

        loop For each candidate
            O->>V: Create temp assistant
            O->>V: Run all scenarios
            V-->>O: Transcripts + results
            O->>LP: Analyze transcripts
            LP-->>O: Scores
            O->>V: Delete temp assistant
            O->>FS: Save candidate transcripts
        end

        alt Best candidate > baseline + threshold
            O->>FS: Save as new version v(n+1)
            Note over O: New baseline
        else No improvement
            Note over O: Increment plateau counter
        end

        alt Plateau counter >= window
            Note over O: STOP
        end
    end

    O->>FS: Save OptimizationState
```

## Evaluation Design

### Dual-Layer Scoring

| Layer | Source | Weight | What It Measures |
|-------|--------|--------|------------------|
| **VAPI Evals** | AI judges (pass/fail per rubric question) | 30% | Binary correctness: did the agent do X? |
| **LLM Analysis** | Deep transcript analysis (1-10 per criterion) | 70% | Quality: how well did it do X? Naturalness? |

**Unified score** = 0.3 × VAPI_pass_rate × 10 + 0.7 × LLM_avg_score

The LLM analysis layer uses whichever provider is available via `LLMProvider` — see the LLM Provider Architecture section below.

### Test Scenarios (5)

| Scenario | Description | Weight | Key Evaluation Focus |
|----------|-------------|--------|---------------------|
| warm_lead_qualification | Interested prospect, cooperative | 1.0 | BANT qualification |
| budget_objection | Price pushback, negotiation | 1.5 | Objection handling |
| competitor_comparison | Evaluating multiple vendors | 1.0 | Differentiation |
| cold_not_interested | Dismissive, wants to end call | 0.8 | Grace under pressure |
| technical_questions | Deep technical evaluation | 1.0 | Honesty, handoff |

### Scoring Criteria (5)

| Criterion | Weight | Focus |
|-----------|--------|-------|
| qualification_effectiveness | 2.0 | BANT framework execution |
| objection_handling | 1.5 | Empathy, value-focus |
| conversation_flow | 1.0 | Voice-appropriate, natural |
| closing_ability | 1.5 | Moving toward demo booking |
| professionalism | 1.0 | Tone, brand representation |

## LLM Provider Architecture

The system uses a **provider-agnostic LLM interface** (`LLMBackend` Protocol) so the optimization loop is decoupled from any specific LLM vendor.

```mermaid
flowchart TD
    subgraph "LLMBackend Protocol"
        M1["analyze_transcript()"]
        M2["generate_improvements()"]
        M3["simulate_caller_response()"]
    end

    subgraph "Implementations"
        AC["AnthropicClient<br/>Claude Sonnet 4.6<br/>━━━━━━━━━━━━<br/>Native structured output<br/>Native tool calls<br/>Highest quality"]
        VCB["VapiChatBackend<br/>Claude Sonnet 4.5 via VAPI Chat<br/>━━━━━━━━━━━━<br/>JSON-in-text output<br/>Temp utility assistants<br/>Always available"]
    end

    subgraph "Facade"
        LLP["LLMProvider<br/>━━━━━━━━━━━━<br/>primary → fallback<br/>circuit breaker (3 failures)<br/>also implements LLMBackend"]
    end

    M1 --> LLP
    M2 --> LLP
    M3 --> LLP
    LLP -->|"try first"| AC
    LLP -->|"on failure"| VCB
```

### AnthropicClient (Primary)

Uses Claude's native structured output and tool calls for highest-quality results:

```python
# TranscriptAnalysis returned via forced tool_choice
{
    "overall_score": 6.2,
    "criterion_scores": [
        {"criterion_name": "qualification_effectiveness", "score": 5.5, "evidence": "...", "suggestions": [...]},
        ...
    ],
    "strengths": ["Good opening question", "Maintained professional tone"],
    "weaknesses": ["Didn't ask about budget", "Responses too long for voice"],
    "critical_failures": [],
    "improvement_priority": ["Add budget qualification early", "Shorten responses"]
}
```

### VapiChatBackend (Fallback)

Uses Claude Sonnet 4.5 via VAPI's Chat API. Since VAPI tool calls require webhook servers and structured outputs are post-call only, this backend uses **JSON-in-text** — the model is instructed to return a JSON object as plain text.

**How it works:**
1. Create a temporary utility assistant (`_llm_util_{name}_{timestamp}`) with a JSON-focused system prompt including a skeleton JSON example
2. Send one Chat API message with the analysis/optimization request
3. Extract JSON from the text response using a multi-strategy parser with `required_keys` validation:
   - **Direct parse** → **Fix missing braces** (`_brace_fix_variants`) → **Code fence** (closed/unclosed, with malformed JSON repair via `_repair_malformed_json`) → **Brace-depth scan** (prefer objects with required keys)
   - All strategies check `required_keys` before returning; results without them are saved as fallback
4. Validate and parse into Pydantic models
5. Delete the utility assistant in a `finally` block

**Reliability:** Claude Sonnet 4.5 at temperature 0.1 with explicit schema instructions and a skeleton JSON example produces valid JSON in most cases. The multi-strategy extractor handles VAPI Chat API quirks (stripped braces, missing object keys in arrays, unclosed fences). Failed parses trigger a retry (up to 3 attempts).

### Config Optimization Tools

Both providers produce the same config edits. Anthropic uses native tool calls; VAPI Chat returns them as JSON:

| Tool | Target Field | Most Impactful? |
|------|-------------|----------------|
| `EditSystemPrompt` | system_prompt | Yes — primary optimization lever |
| `EditFirstMessage` | first_message | Moderate |
| `EditModelParams` | temperature, max_tokens | Low |
| `EditPersonalityTraits` | personality_traits | Low-moderate |
| `EditGoals` | goals | Moderate |
| `EditObjectionHandling` | objection_handling_strategies | Moderate |
| `FinishOptimization` | (signal) | N/A — early stop |

Each edit includes a `reasoning` field for auditability.

### Known VAPI Chat JSON Parsing Limitations

During e2e testing, we observed that the VAPI Chat API inconsistently transforms LLM responses before returning them. The same model (Claude Sonnet 4.5) with identical prompts can produce different response formats across calls:

1. **Complete response**: `` ```json\n{...}\n``` `` — parsed by Strategy 3 (code fence)
2. **Missing opening brace**: `` ```json\n  "overall_score": 4.2, ...``` `` — fixed by `_brace_fix_variants()`
3. **No code fence + missing brace**: response starts with `"overall_score": 4.2, ...` — fixed by Strategy 2
4. **Malformed array objects**: model drops `{"criterion_name":` before elements — fixed by `_repair_malformed_json()`
5. **Extreme stripping** (rare): response starts with ` 7.8,\n  "criterion_scores":` — too much stripped to recover; retried

The `_extract_json()` function with `required_keys` validation handles cases 1-4 reliably. Case 5 triggers a retry (up to 3 attempts per call). In practice, the system successfully parses ~90%+ of responses on first attempt and ~99% within 3 attempts.

**Rate limits**: VAPI Chat API may throttle after many rapid requests (429 errors). For initial testing, use `basic_eval_config.json` (1 scenario, 1 run) via `--eval-config basic_eval_config.json` to minimize API calls.

### Circuit Breaker

After 3 consecutive primary (Anthropic) failures, `LLMProvider` bypasses the primary entirely and routes all calls directly to the fallback (VAPI Chat). This eliminates retry latency for a known-broken primary. The circuit resets on any successful primary call.

## Module Structure

```
vapi_optimizer/
├── __init__.py              # Package exports
├── __main__.py              # python -m vapi_optimizer
├── agent_config.py          # Pydantic models (data contract)
├── llm_backend.py           # LLMBackend Protocol (provider-agnostic interface)
├── anthropic_client.py      # AnthropicClient — Claude structured output + tools
├── vapi_llm_client.py       # VapiChatBackend — Claude Sonnet 4.5 via VAPI Chat API
├── llm_provider.py          # LLMProvider — failover facade + circuit breaker
├── vapi_client.py           # VAPI server SDK wrapper
├── conversation_runner.py   # Automated + fallback + manual testing
├── evaluator.py             # Dual-layer evaluation engine
├── optimizer.py             # Core optimization loop
├── config_manager.py        # Version management + config merging
├── transcript_store.py      # Descriptive transcript storage
├── prompts.py               # Centralized prompt templates
└── cli.py                   # CLI entry point
```

## Versioning

Each agent maintains versioned configs:

```
agents_config/sdr_agent/
├── business_config.json     # Current baseline
├── vapi_config.json
├── eval_config.json         # Full suite (5 scenarios, 2 runs)
├── basic_eval_config.json   # Smoke test (1 scenario, 1 run)
└── versions/
    ├── v0/                  # Initial baseline
    │   ├── business_config.json
    │   ├── vapi_config.json
    │   └── metadata.json    # Score, changes, timestamp
    ├── v1/                  # After iteration 1
    └── v2/                  # After iteration 2
```

## Testing Modes

| Mode | Method | Audio? | Speed | Use Case |
|------|--------|--------|-------|----------|
| **eval** | VAPI Evals API | Yes (server-side) | ~30s/scenario | Primary automated testing |
| **chat** | LLM caller + VAPI Chat | No | ~10s/scenario | Fallback, faster iteration |
| **manual** | vapi_python + microphone | Yes (local) | Real-time | Human validation |

## Design Decisions & Tradeoffs

| Decision | Choice | Alternative | Why |
|----------|--------|-------------|-----|
| Separate business/VAPI configs | Yes | Single merged config | Clean separation of what's optimized vs. infrastructure |
| VAPI Evals as primary | Yes | Phone calls or chat-only | Assignment requires VAPI API; evals are automated |
| Provider-agnostic LLM interface | `LLMBackend` Protocol | Hard-code Anthropic | Enables VAPI-only mode, fallback, and future providers |
| Anthropic as primary LLM | Claude Sonnet 4.6 | VAPI Chat only | Native structured output and tool calls produce higher-quality analysis |
| VAPI Chat as fallback LLM | Claude Sonnet 4.5 via Chat API | No fallback | VAPI key is always available; eliminates hard Anthropic dependency |
| JSON-in-text for VAPI Chat | Prompt-based JSON | Webhook tool calls | VAPI tool calls require a server; structured outputs are post-call only |
| Circuit breaker (3 failures) | Auto-skip broken primary | Manual switch | Eliminates retry latency when primary is known-broken |
| K=3 candidates per iteration | Default | K=1 or K=5 | Diversity without excessive cost; configurable |
| 30/70 VAPI/LLM scoring | Fixed | Configurable | VAPI pass/fail is coarse; LLM analysis nuance is more valuable |
| Plateau-based stopping | Window of 2 | Fixed iterations | Adapts to actual improvement rate |
| Tool calls for config editing | Yes | Structured output (full config) | Field-level control, reasoning, FinishOptimization signal |

## Assumptions

1. **VAPI Evals API** supports mock conversations with AI judges (confirmed via SDK inspection)
2. **OpenAI GPT-4o** is used as the default judge model in VAPI evals
3. **Claude Sonnet 4.6** provides the right balance of capability and cost for analysis (optional)
4. **Claude Sonnet 4.5 via VAPI Chat** is a viable fallback — produces valid JSON at temperature 0.1 in ~98% of cases
5. **5 scenarios × 2 runs** gives sufficient signal per evaluation (~10 conversations)
6. Score improvements of **0.3+ points** (on 0-10 scale) are meaningful
7. The system prompt is the **most impactful optimization lever** for voice agents
8. **VAPI Chat API** sometimes strips the opening `{`, code fences, or even key-value pairs from JSON responses — handled by `_brace_fix_variants()`, `_repair_malformed_json()`, and the multi-strategy JSON extractor with `required_keys` preference
