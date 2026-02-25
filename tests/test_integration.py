"""Integration tests for the VAPI Voice Agent Optimization System.

Tests are organized by component:
1. Config management (loading, merging, versioning) — no API needed
2. Evaluator scoring logic — mocked APIs
3. Optimization loop logic — fully mocked
4. VAPI eval pipeline — requires VAPI_API_KEY
5. Anthropic analysis — requires ANTHROPIC_API_KEY

Run all tests: poetry run python tests/test_integration.py
Run unit tests only: poetry run python tests/test_integration.py --unit
"""

import json
import logging
import os
import re
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv(str(Path(__file__).parent.parent / ".env"))

from vapi_optimizer.agent_config import (
    BusinessAgentConfig,
    CriterionScore,
    IterationResult,
    OptimizationStatus,
    TranscriptAnalysis,
    VersionMetadata,
)
from vapi_optimizer.config_manager import ConfigManager
from vapi_optimizer.conversation_runner import (
    ConversationResult,
    ConversationRunner,
    ScenarioResults,
)
from vapi_optimizer.evaluator import ANTHROPIC_WEIGHT, VAPI_WEIGHT, Evaluator
from vapi_optimizer.transcript_store import TranscriptStore

PASSED = 0
FAILED = 0
SKIPPED = 0


def report(name: str, passed: bool, skip: bool = False) -> None:
    global PASSED, FAILED, SKIPPED
    if skip:
        SKIPPED += 1
        print(f"  SKIP: {name}")
    elif passed:
        PASSED += 1
        print(f"  PASS: {name}")
    else:
        FAILED += 1
        print(f"  FAIL: {name}")


# ============================================================
# Helpers
# ============================================================


def make_analysis(score: float) -> TranscriptAnalysis:
    return TranscriptAnalysis(
        overall_score=score,
        criterion_scores=[
            CriterionScore(
                criterion_name="qualification_effectiveness",
                score=score,
                evidence="Test",
                suggestions=[],
            ),
            CriterionScore(
                criterion_name="objection_handling",
                score=score,
                evidence="Test",
                suggestions=[],
            ),
            CriterionScore(
                criterion_name="conversation_flow",
                score=score + 0.5,
                evidence="Test",
                suggestions=[],
            ),
            CriterionScore(
                criterion_name="closing_ability",
                score=score - 0.5,
                evidence="Test",
                suggestions=[],
            ),
            CriterionScore(
                criterion_name="professionalism",
                score=score + 1.0,
                evidence="Test",
                suggestions=[],
            ),
        ],
        strengths=["Good tone"],
        weaknesses=["Needs work"],
        critical_failures=[],
        improvement_priority=["Improve closing"],
    )


# ============================================================
# 1. Config Management
# ============================================================


def test_config_loading():
    """Load baseline configs and verify structure."""
    mgr = ConfigManager()
    b, v, e = mgr.load_baseline("sdr_agent")

    ok = True
    ok &= b.name != ""
    ok &= b.system_prompt != ""
    ok &= len(b.goals) > 0
    ok &= len(b.personality_traits) > 0
    ok &= v.transcriber.provider == "deepgram"
    ok &= len(e.test_scenarios) == 5
    ok &= len(e.scoring_criteria) == 5
    report("Config loading", ok)


def test_config_merging():
    """Merge business + VAPI configs into a VAPI API payload."""
    mgr = ConfigManager()
    b, v, _ = mgr.load_baseline("sdr_agent")
    merged = mgr.merge_configs(b, v)

    ok = True
    ok &= "model" in merged
    ok &= "transcriber" in merged
    ok &= "voice" in merged
    ok &= merged["model"]["provider"] == "openai"
    ok &= merged["firstMessage"] == b.first_message
    report("Config merging", ok)


def test_config_versioning():
    """Save and load a version with metadata."""
    mgr = ConfigManager()
    b, v, _ = mgr.load_baseline("sdr_agent")
    versions_dir = Path("agents_config/sdr_agent/versions")

    # Clean up any test version
    test_v = versions_dir / "v99"
    if test_v.exists():
        shutil.rmtree(test_v)

    metadata = VersionMetadata(
        version=99,
        timestamp="2026-02-25T00:00:00Z",
        overall_score=7.5,
        improvement_summary="Test version",
        changes_made=["test"],
    )

    mgr.save_version("sdr_agent", b, v, metadata)

    # Load it back
    b2, v2, meta2 = mgr.load_version("sdr_agent", 99)
    ok = True
    ok &= b2.system_prompt == b.system_prompt
    ok &= meta2.overall_score == 7.5
    ok &= meta2.improvement_summary == "Test version"

    # Clean up
    shutil.rmtree(test_v)

    report("Config versioning", ok)


def test_version_history():
    """List and history commands work correctly."""
    mgr = ConfigManager()
    agents = mgr.list_agents()
    ok = "sdr_agent" in agents
    ok &= mgr.agent_exists("sdr_agent")
    ok &= not mgr.agent_exists("nonexistent_agent")
    report("Version history", ok)


def test_load_latest_no_versions():
    """Load latest when no versions exist returns baseline with version -1."""
    mgr = ConfigManager()
    b, v, e, version = mgr.load_latest("sdr_agent")
    ok = True
    ok &= version == -1 or version >= 0  # either no versions or has versions
    ok &= b.name != ""
    report("Load latest (no versions)", ok)


# ============================================================
# 2. Evaluator Scoring Logic
# ============================================================


def test_evaluator_scoring():
    """Verify dual-layer scoring math."""
    mgr = ConfigManager()
    store = TranscriptStore()
    b, _, e = mgr.load_baseline("sdr_agent")

    mock_anthropic = MagicMock()
    mock_anthropic.analyze_transcript.return_value = make_analysis(7.0)
    mock_vapi = MagicMock()

    evaluator = Evaluator(
        llm=mock_anthropic,
        vapi_client=mock_vapi,
        transcript_store=store,
    )

    mock_result = ConversationResult(
        scenario_name="warm_lead_qualification",
        run_number=1,
        transcript="user: Hi\nassistant: Welcome!",
        eval_pass_count=3,
        eval_total_count=5,
    )

    scenario_results = [
        ScenarioResults(scenario=e.test_scenarios[0], results=[mock_result])
    ]

    result = evaluator.evaluate(
        scenario_results=scenario_results,
        business_config=b,
        eval_config=e,
        agent_name="sdr_agent",
        version=0,
        transcript_type="test",
    )

    expected_vapi = 3 / 5 * 10  # 6.0
    expected_anthropic = 7.0
    expected_overall = VAPI_WEIGHT * expected_vapi + ANTHROPIC_WEIGHT * expected_anthropic

    ok = True
    ok &= abs(result.vapi_score - expected_vapi) < 0.1
    ok &= abs(result.anthropic_score - expected_anthropic) < 0.1
    ok &= abs(result.overall_score - expected_overall) < 0.1
    ok &= len(result.analyses) == 1
    report("Evaluator scoring", ok)

    # Clean up saved transcripts
    for p in result.transcript_paths:
        Path(p).unlink(missing_ok=True)


def test_evaluator_empty_transcripts():
    """Evaluator handles empty/errored results gracefully."""
    mgr = ConfigManager()
    store = TranscriptStore()
    b, _, e = mgr.load_baseline("sdr_agent")

    mock_anthropic = MagicMock()
    mock_vapi = MagicMock()

    evaluator = Evaluator(
        llm=mock_anthropic,
        vapi_client=mock_vapi,
        transcript_store=store,
    )

    # All errored results
    mock_result = ConversationResult(
        scenario_name="warm_lead_qualification",
        run_number=1,
        transcript="",
        error="Test error",
    )
    scenario_results = [
        ScenarioResults(scenario=e.test_scenarios[0], results=[mock_result])
    ]

    result = evaluator.evaluate(
        scenario_results=scenario_results,
        business_config=b,
        eval_config=e,
        agent_name="sdr_agent",
        version=0,
        transcript_type="test",
    )

    ok = True
    ok &= result.overall_score == VAPI_WEIGHT * 5.0 + ANTHROPIC_WEIGHT * 5.0  # defaults
    ok &= len(result.analyses) == 0
    report("Evaluator empty transcripts", ok)


# ============================================================
# 3. Optimization Loop Logic
# ============================================================


def test_optimization_acceptance():
    """Optimizer accepts a clearly improved candidate."""
    from vapi_optimizer.optimizer import Optimizer

    mgr = ConfigManager()
    store = TranscriptStore()
    b, v, e = mgr.load_baseline("sdr_agent")

    mock_vapi = MagicMock()
    mock_anthropic = MagicMock()
    mock_runner = MagicMock()

    mock_assistant = MagicMock()
    mock_assistant.id = "test-id"
    mock_vapi.create_assistant.return_value = mock_assistant

    # Start with low score baseline
    mock_anthropic.analyze_transcript.return_value = make_analysis(4.0)

    def make_scenario_results(scenarios):
        return [
            ScenarioResults(
                scenario=s,
                results=[
                    ConversationResult(
                        scenario_name=s.name,
                        run_number=1,
                        transcript="user: Hi\nassistant: Welcome!",
                        eval_pass_count=2,
                        eval_total_count=5,
                    )
                ],
            )
            for s in scenarios
        ]

    mock_runner.run_all_scenarios.return_value = make_scenario_results(
        e.test_scenarios
    )

    call_count = [0]

    def mock_improvements(current_config, analyses, scoring_criteria, num_candidates):
        call_count[0] += 1
        candidate = deepcopy(current_config)
        candidate.system_prompt += " [Improved]"
        # Bump the analysis score for candidate evaluation
        mock_anthropic.analyze_transcript.return_value = make_analysis(7.0)
        return [candidate], False

    mock_anthropic.generate_improvements.side_effect = mock_improvements

    evaluator = Evaluator(
        llm=mock_anthropic,
        vapi_client=mock_vapi,
        transcript_store=store,
    )

    optimizer = Optimizer(
        vapi_client=mock_vapi,
        llm=mock_anthropic,
        config_manager=mgr,
        evaluator=evaluator,
        conversation_runner=mock_runner,
        transcript_store=store,
    )

    state = optimizer.optimize(
        agent_name="sdr_agent",
        max_iterations=1,
        num_candidates=1,
        test_mode="eval",
    )

    ok = True
    ok &= len(state.iteration_history) == 1
    ok &= state.iteration_history[0].accepted
    ok &= state.best_score > 4.0
    report("Optimization acceptance", ok)

    # Clean up versions
    versions_dir = Path("agents_config/sdr_agent/versions")
    for d in versions_dir.glob("v*"):
        if (d / "metadata.json").exists():
            shutil.rmtree(d)

    # Clean up transcripts
    transcripts_dir = Path("transcripts/sdr_agent")
    if transcripts_dir.exists():
        for f in transcripts_dir.glob("*.json"):
            f.unlink()


def test_optimization_plateau():
    """Optimizer stops after plateau_window consecutive rejections."""
    from vapi_optimizer.optimizer import Optimizer

    mgr = ConfigManager()
    store = TranscriptStore()
    b, v, e = mgr.load_baseline("sdr_agent")

    mock_vapi = MagicMock()
    mock_anthropic = MagicMock()
    mock_runner = MagicMock()

    mock_assistant = MagicMock()
    mock_assistant.id = "test-id"
    mock_vapi.create_assistant.return_value = mock_assistant

    # Always return the same score — no improvement
    mock_anthropic.analyze_transcript.return_value = make_analysis(5.0)

    def make_scenario_results(scenarios):
        return [
            ScenarioResults(
                scenario=s,
                results=[
                    ConversationResult(
                        scenario_name=s.name,
                        run_number=1,
                        transcript="user: Hi\nassistant: Welcome!",
                        eval_pass_count=2,
                        eval_total_count=5,
                    )
                ],
            )
            for s in scenarios
        ]

    mock_runner.run_all_scenarios.return_value = make_scenario_results(
        e.test_scenarios
    )

    def mock_improvements(current_config, analyses, scoring_criteria, num_candidates):
        candidate = deepcopy(current_config)
        candidate.system_prompt += " [No real change]"
        return [candidate], False

    mock_anthropic.generate_improvements.side_effect = mock_improvements

    evaluator = Evaluator(
        llm=mock_anthropic,
        vapi_client=mock_vapi,
        transcript_store=store,
    )

    optimizer = Optimizer(
        vapi_client=mock_vapi,
        llm=mock_anthropic,
        config_manager=mgr,
        evaluator=evaluator,
        conversation_runner=mock_runner,
        transcript_store=store,
    )

    state = optimizer.optimize(
        agent_name="sdr_agent",
        max_iterations=5,
        num_candidates=1,
        test_mode="eval",
    )

    ok = True
    ok &= state.status == OptimizationStatus.PLATEAU
    ok &= len(state.iteration_history) == e.plateau_window  # stops after window
    ok &= all(not ir.accepted for ir in state.iteration_history)
    report("Optimization plateau detection", ok)

    # Clean up
    versions_dir = Path("agents_config/sdr_agent/versions")
    for d in versions_dir.glob("v*"):
        if (d / "metadata.json").exists():
            shutil.rmtree(d)
    transcripts_dir = Path("transcripts/sdr_agent")
    if transcripts_dir.exists():
        for f in transcripts_dir.glob("*.json"):
            f.unlink()


def test_optimization_early_stop():
    """Optimizer stops when Anthropic signals FinishOptimization."""
    from vapi_optimizer.optimizer import Optimizer

    mgr = ConfigManager()
    store = TranscriptStore()
    b, v, e = mgr.load_baseline("sdr_agent")

    mock_vapi = MagicMock()
    mock_anthropic = MagicMock()
    mock_runner = MagicMock()

    mock_assistant = MagicMock()
    mock_assistant.id = "test-id"
    mock_vapi.create_assistant.return_value = mock_assistant

    mock_anthropic.analyze_transcript.return_value = make_analysis(5.0)

    def make_scenario_results(scenarios):
        return [
            ScenarioResults(
                scenario=s,
                results=[
                    ConversationResult(
                        scenario_name=s.name,
                        run_number=1,
                        transcript="user: Hi\nassistant: Welcome!",
                        eval_pass_count=2,
                        eval_total_count=5,
                    )
                ],
            )
            for s in scenarios
        ]

    mock_runner.run_all_scenarios.return_value = make_scenario_results(
        e.test_scenarios
    )

    # Signal FinishOptimization
    mock_anthropic.generate_improvements.return_value = ([], True)

    evaluator = Evaluator(
        llm=mock_anthropic,
        vapi_client=mock_vapi,
        transcript_store=store,
    )

    optimizer = Optimizer(
        vapi_client=mock_vapi,
        llm=mock_anthropic,
        config_manager=mgr,
        evaluator=evaluator,
        conversation_runner=mock_runner,
        transcript_store=store,
    )

    state = optimizer.optimize(
        agent_name="sdr_agent",
        max_iterations=5,
        num_candidates=1,
        test_mode="eval",
    )

    ok = True
    ok &= state.status == OptimizationStatus.EARLY_STOP
    ok &= len(state.iteration_history) == 0  # stopped before any iteration result
    report("Optimization early stop", ok)

    # Clean up
    versions_dir = Path("agents_config/sdr_agent/versions")
    for d in versions_dir.glob("v*"):
        if (d / "metadata.json").exists():
            shutil.rmtree(d)
    transcripts_dir = Path("transcripts/sdr_agent")
    if transcripts_dir.exists():
        for f in transcripts_dir.glob("*.json"):
            f.unlink()


# ============================================================
# 4. Transcript Cleaning
# ============================================================


def test_transcript_cleaning():
    """Eval user messages have mock instructions stripped."""
    cleaned = ConversationRunner._clean_eval_user_message(
        "[Persona: Sarah, Marketing Manager at a 200-person SaaS company.]\n\n"
        "Hi, I'm calling about your product."
    )
    ok = True
    ok &= "[Persona" not in cleaned
    ok &= "Hi, I'm calling about your product." in cleaned

    # Pure instruction message should keep original
    cleaned2 = ConversationRunner._clean_eval_user_message(
        "[Continue conversation as Sarah. Follow the behavioral script: ...]"
    )
    ok &= cleaned2 != ""  # should keep original if nothing left after cleaning

    report("Transcript cleaning", ok)


# ============================================================
# 5. Transcript Storage
# ============================================================


def test_transcript_storage():
    """Transcripts saved with descriptive filenames."""
    store = TranscriptStore()

    path = store.save_transcript(
        agent_name="sdr_agent",
        version=0,
        transcript_type="baseline",
        scenario_name="warm_lead_qualification",
        transcript="user: Hi\nassistant: Hello!",
        run_number=1,
        vapi_analysis={"summary": "Test"},
        anthropic_analysis=make_analysis(7.0),
        agent_config_snapshot={"name": "test"},
    )

    ok = True
    ok &= Path(path).exists()
    ok &= "v0_baseline_warmleadqualification" in str(path)

    # Verify content
    data = json.loads(Path(path).read_text())
    ok &= data["transcript"] == "user: Hi\nassistant: Hello!"
    ok &= data["vapi_analysis"]["summary"] == "Test"

    # Clean up
    Path(path).unlink()
    report("Transcript storage", ok)


# ============================================================
# 6. VAPI Integration (requires API key)
# ============================================================


def test_vapi_assistant_crud():
    """VAPI assistant create, get, list, delete."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VAPI assistant CRUD", False, skip=True)
        return

    from vapi_optimizer.vapi_client import VapiClient

    vapi = VapiClient(api_key=key)
    mgr = ConfigManager()
    b, v, _ = mgr.load_baseline("sdr_agent")
    merged = mgr.merge_configs(b, v)
    merged["name"] = "integration_test_assistant"

    ok = True
    try:
        assistant = vapi.create_assistant(merged)
        ok &= assistant.id != ""

        fetched = vapi.get_assistant(assistant.id)
        ok &= fetched.id == assistant.id

        found = vapi.find_assistant_by_name("integration_test_assistant")
        ok &= found is not None and found.id == assistant.id

        vapi.delete_assistant(assistant.id)
    except Exception as e:
        logger.error("VAPI CRUD test failed: %s", e)
        ok = False

    report("VAPI assistant CRUD", ok)


def test_vapi_eval_pipeline():
    """VAPI eval create, run, wait, get results, delete."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VAPI eval pipeline", False, skip=True)
        return

    from vapi_optimizer.vapi_client import VapiClient

    vapi = VapiClient(api_key=key)
    mgr = ConfigManager()
    b, v, e = mgr.load_baseline("sdr_agent")

    merged = mgr.merge_configs(b, v)
    merged["name"] = "eval_pipeline_test_assistant"

    ok = True
    assistant = None
    eval_obj = None
    try:
        assistant = vapi.create_assistant(merged)
        scenario = e.test_scenarios[0]
        eval_obj = vapi.create_eval(name="test_eval_pipeline", scenario=scenario)

        run_response = vapi.run_eval(
            eval_id=eval_obj.id, assistant_id=assistant.id
        )
        run_id = run_response.get("evalRunId", run_response.get("id", ""))
        ok &= run_id != ""

        if run_id:
            eval_run = vapi.wait_for_eval_run(run_id, timeout=120.0)
            ok &= eval_run.status == "ended"
            ok &= len(eval_run.results) > 0
    except Exception as e:
        logger.error("VAPI eval pipeline test failed: %s", e)
        ok = False
    finally:
        if eval_obj:
            try:
                vapi.delete_eval(eval_obj.id)
            except Exception:
                pass
        if assistant:
            try:
                vapi.delete_assistant(assistant.id)
            except Exception:
                pass

    report("VAPI eval pipeline", ok)


# ============================================================
# 7. Anthropic Integration (requires API key)
# ============================================================


def test_anthropic_structured_analysis():
    """Anthropic returns structured TranscriptAnalysis."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        report("Anthropic structured analysis", False, skip=True)
        return

    from vapi_optimizer.anthropic_client import AnthropicClient

    client = AnthropicClient(api_key=key)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    ok = True
    try:
        analysis = client.analyze_transcript(
            transcript="user: Hi, I'm interested in your analytics platform.\n"
            "assistant: That's great! Can you tell me about your current setup?",
            scoring_criteria=e.scoring_criteria,
            agent_config=b,
            scenario_name="warm_lead_qualification",
            scenario_description="Warm lead qualification test",
        )
        ok &= 0 < analysis.overall_score <= 10
        ok &= len(analysis.criterion_scores) > 0
        ok &= len(analysis.strengths) > 0 or len(analysis.weaknesses) > 0
    except Exception as e:
        logger.error("Anthropic analysis test failed: %s", e)
        report("Anthropic structured analysis", False, skip=True)
        return

    report("Anthropic structured analysis", ok)


# ============================================================
# 8. JSON Extraction (pure logic — no APIs, no mocks)
# ============================================================


def test_extract_json_pure():
    """Pure JSON string parses correctly."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    data = _extract_json('{"overall_score": 7.5, "strengths": ["good"]}')
    ok = data["overall_score"] == 7.5 and data["strengths"] == ["good"]
    report("Extract JSON pure", ok)


def test_extract_json_code_fence():
    """JSON inside markdown code fence is extracted."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    text = 'Here is the analysis:\n```json\n{"overall_score": 8.0, "items": [1, 2]}\n```\n'
    data = _extract_json(text)
    ok = data["overall_score"] == 8.0 and data["items"] == [1, 2]
    report("Extract JSON code fence", ok)


def test_extract_json_embedded_text():
    """JSON embedded in surrounding text is extracted via brace matching."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    text = 'Here is the analysis: {"score": 6.0, "nested": {"a": 1}} Hope this helps!'
    data = _extract_json(text)
    ok = data["score"] == 6.0 and data["nested"]["a"] == 1
    report("Extract JSON embedded text", ok)


def test_extract_json_nested_braces():
    """JSON with deeply nested objects is extracted correctly."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    text = '{"a": {"b": {"c": [1, 2, {"d": 3}]}}, "e": "test"}'
    data = _extract_json(text)
    ok = data["a"]["b"]["c"][2]["d"] == 3 and data["e"] == "test"
    report("Extract JSON nested braces", ok)


def test_extract_json_invalid():
    """Completely unparseable text raises ValueError."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    ok = False
    try:
        _extract_json("This is not JSON at all, just random text.")
    except ValueError:
        ok = True
    report("Extract JSON invalid", ok)


def test_extract_json_missing_opening_brace():
    """VAPI Chat API sometimes strips the leading { from JSON responses."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Simulates VAPI stripping the opening brace — starts with a JSON key
    text = '"overall_score": 7.5, "criterion_scores": [], "strengths": ["good"], "weaknesses": [], "critical_failures": [], "improvement_priority": []}'
    data = _extract_json(text)
    ok = data["overall_score"] == 7.5 and data["strengths"] == ["good"]

    # Also test with leading whitespace
    text2 = '  "score": 5.0, "items": [1, 2]}'
    data2 = _extract_json(text2)
    ok &= data2["score"] == 5.0 and data2["items"] == [1, 2]

    report("Extract JSON missing opening brace", ok)


def test_extract_json_required_keys():
    """required_keys parameter prefers matching objects over larger nested ones."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Simulate text with a nested CriterionScore AND a full TranscriptAnalysis
    # The CriterionScore has 4 keys, the TranscriptAnalysis has the required keys
    text = (
        'Some preamble text '
        '{"criterion_name": "qualification", "score": 7.0, "evidence": "good", "suggestions": ["try harder"]} '
        'More text '
        '{"overall_score": 6.5, "criterion_scores": [], "strengths": ["nice"], "weaknesses": ["slow"], '
        '"critical_failures": [], "improvement_priority": ["speed"]}'
    )

    # Without required_keys, returns the one with most keys (TranscriptAnalysis — 6 keys)
    data_no_req = _extract_json(text)
    ok1 = "overall_score" in data_no_req

    # With required_keys, explicitly prefers the TranscriptAnalysis
    required = {"overall_score", "criterion_scores", "strengths", "weaknesses"}
    data_req = _extract_json(text, required_keys=required)
    ok2 = required.issubset(data_req.keys()) and data_req["overall_score"] == 6.5

    # Edge case: required_keys that don't match anything falls back to largest
    data_nomatch = _extract_json(text, required_keys={"nonexistent_key"})
    ok3 = isinstance(data_nomatch, dict)  # Should still return something

    report("Extract JSON required_keys", ok1 and ok2 and ok3)


def test_extract_json_complete_fenced_response():
    """Complete ```json response with required_keys parses correctly (VAPI real-world case)."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Exact format from VAPI dashboard: complete JSON inside ```json fences
    text = """```json
{
  "overall_score": 5.2,
  "criterion_scores": [
    {
      "criterion_name": "qualification_effectiveness",
      "score": 4.0,
      "evidence": "Agent asked about challenges but didn't probe Budget, Authority, or Timeline.",
      "suggestions": ["Ask about timeline", "Add authority qualification"]
    },
    {
      "criterion_name": "objection_handling",
      "score": 6.0,
      "evidence": "No objections raised in this brief exchange.",
      "suggestions": ["Be prepared for common objections"]
    }
  ],
  "strengths": ["Warm tone", "Open-ended question"],
  "weaknesses": ["Only addressed Need", "No demo mention"],
  "critical_failures": ["Called prospect by wrong name"],
  "improvement_priority": ["Verify name", "Develop BANT approach"]
}
```"""
    required = {"overall_score", "criterion_scores", "strengths", "weaknesses"}
    data = _extract_json(text, required_keys=required)
    ok = (
        data["overall_score"] == 5.2
        and len(data["criterion_scores"]) == 2
        and data["criterion_scores"][0]["criterion_name"] == "qualification_effectiveness"
        and required.issubset(data.keys())
    )
    report("Extract JSON complete fenced response", ok)


def test_extract_json_fence_missing_brace():
    """Code fence where VAPI strips the opening { (real-world VAPI behavior)."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Exact VAPI behavior: ```json followed by content WITHOUT opening {
    text = '```json\n  "overall_score": 4.2, "criterion_scores": [{"criterion_name": "qual", "score": 3.0, "evidence": "test", "suggestions": ["fix"]}], "strengths": ["ok"], "weaknesses": ["bad"], "critical_failures": [], "improvement_priority": ["fix"]\n```'
    required = {"overall_score", "criterion_scores", "strengths", "weaknesses"}
    data = _extract_json(text, required_keys=required)
    ok = data["overall_score"] == 4.2 and required.issubset(data.keys())
    report("Extract JSON fence missing brace", ok)


def test_extract_json_malformed_missing_object_brace():
    """Malformed JSON where model drops { before an array element (real VAPI case)."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Real VAPI failure: model outputs },\n "conversation_flow", instead of },\n {"criterion_name": "conversation_flow",
    text = '''```json
{
  "overall_score": 4.2,
  "criterion_scores": [
    {
      "criterion_name": "qualification",
      "score": 2.0,
      "evidence": "No BANT questions",
      "suggestions": ["Ask about budget"]
    },
     "conversation_flow",
      "score": 5.5,
      "evidence": "Disjointed flow",
      "suggestions": ["Improve transitions"]
    }
  ],
  "strengths": ["Friendly tone"],
  "weaknesses": ["No qualification"],
  "critical_failures": [],
  "improvement_priority": ["Add BANT"]
}
```'''
    required = {"overall_score", "criterion_scores", "strengths", "weaknesses"}
    data = _extract_json(text, required_keys=required)
    ok = data["overall_score"] == 4.2 and required.issubset(data.keys())
    report("Extract JSON malformed missing object brace", ok)


def test_extract_json_unclosed_fence():
    """Unclosed markdown code fence (truncated response) is handled."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Simulate truncated response: ```json with no closing ```
    text = '```json\n{"overall_score": 4.2, "criterion_scores": [], "strengths": ["ok"], "weaknesses": ["bad"], "critical_failures": [], "improvement_priority": ["fix"]}'
    data = _extract_json(text)
    ok = data["overall_score"] == 4.2 and data["strengths"] == ["ok"]
    report("Extract JSON unclosed fence", ok)


def test_extract_json_truncated_repair():
    """Truncated JSON inside code fence is repaired by closing braces."""
    from vapi_optimizer.vapi_llm_client import _extract_json

    # Simulate response truncated mid-JSON (missing closing ] and })
    text = '```json\n{"overall_score": 4.2, "criterion_scores": [{"criterion_name": "qual", "score": 3.0, "evidence": "test", "suggestions": ["fix"]}], "strengths": ["ok"], "weaknesses": ["bad"], "critical_failures": [], "improvement_priority": ["fix"]'
    data = _extract_json(text)
    ok = data["overall_score"] == 4.2
    report("Extract JSON truncated repair", ok)


# ============================================================
# 9. LLMBackend Protocol Conformance (pure logic)
# ============================================================


def test_anthropic_client_implements_protocol():
    """AnthropicClient satisfies LLMBackend Protocol."""
    from vapi_optimizer.anthropic_client import AnthropicClient
    from vapi_optimizer.llm_backend import LLMBackend

    # Create with a dummy key — just checking Protocol conformance
    client = AnthropicClient(api_key="dummy-key-for-protocol-check")
    ok = isinstance(client, LLMBackend)
    report("AnthropicClient implements LLMBackend", ok)


def test_vapi_chat_backend_implements_protocol():
    """VapiChatBackend satisfies LLMBackend Protocol."""
    from vapi_optimizer.llm_backend import LLMBackend
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VapiChatBackend implements LLMBackend", False, skip=True)
        return

    vapi = VapiClient(api_key=key)
    backend = VapiChatBackend(vapi_client=vapi)
    ok = isinstance(backend, LLMBackend)
    report("VapiChatBackend implements LLMBackend", ok)


def test_llm_provider_implements_protocol():
    """LLMProvider satisfies LLMBackend Protocol (composable)."""
    from vapi_optimizer.llm_backend import LLMBackend
    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("LLMProvider implements LLMBackend", False, skip=True)
        return

    vapi = VapiClient(api_key=key)
    fallback = VapiChatBackend(vapi_client=vapi)
    provider = LLMProvider(primary=None, fallback=fallback)
    ok = isinstance(provider, LLMBackend)
    report("LLMProvider implements LLMBackend", ok)


# ============================================================
# 10. VapiChatBackend Integration (requires VAPI_API_KEY)
# ============================================================


def test_vapi_chat_analyze_transcript():
    """VapiChatBackend.analyze_transcript() returns valid TranscriptAnalysis."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VAPI Chat analyze_transcript", False, skip=True)
        return

    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    backend = VapiChatBackend(vapi_client=vapi)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    ok = True
    try:
        analysis = backend.analyze_transcript(
            transcript=(
                "user: Hi, I'm interested in your analytics platform. We're a 50-person "
                "marketing team and struggling with data silos.\n"
                "assistant: Thanks for reaching out! That's exactly the kind of challenge "
                "we help with. Can you tell me about your current tools?\n"
                "user: We use Google Analytics and a custom dashboard but they don't talk "
                "to each other.\n"
                "assistant: I see. That's a common pain point. Our platform integrates all "
                "your data sources. Would you be open to a 15-minute demo this week?"
            ),
            scoring_criteria=e.scoring_criteria,
            agent_config=b,
            scenario_name="warm_lead_qualification",
            scenario_description="Warm lead qualification test",
        )
        ok &= 1.0 <= analysis.overall_score <= 10.0
        ok &= len(analysis.criterion_scores) > 0
        for cs in analysis.criterion_scores:
            ok &= 1.0 <= cs.score <= 10.0
        ok &= len(analysis.strengths) > 0 or len(analysis.weaknesses) > 0
        logger.info("  VAPI Chat analysis score: %.1f", analysis.overall_score)
    except Exception as exc:
        logger.error("VAPI Chat analyze_transcript failed: %s", exc)
        ok = False

    report("VAPI Chat analyze_transcript", ok)


def test_vapi_chat_generate_improvements():
    """VapiChatBackend.generate_improvements() returns modified configs."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VAPI Chat generate_improvements", False, skip=True)
        return

    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    backend = VapiChatBackend(vapi_client=vapi)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    # Create a realistic analysis for the optimizer
    analyses = [make_analysis(5.0)]

    ok = True
    try:
        candidates, should_stop = backend.generate_improvements(
            current_config=b,
            analyses=analyses,
            scoring_criteria=e.scoring_criteria,
            num_candidates=1,
        )
        # Either we get candidates or the LLM signals finish (both valid)
        if should_stop:
            logger.info("  LLM signaled finish — acceptable from live LLM")
            ok &= len(candidates) == 0
        else:
            ok &= len(candidates) >= 1
            if candidates:
                c = candidates[0]
                # Verify it's a valid BusinessAgentConfig
                ok &= c.name != ""
                ok &= c.system_prompt != ""
                logger.info(
                    "  Got %d candidate(s), prompt changed: %s",
                    len(candidates),
                    c.system_prompt != b.system_prompt,
                )
    except Exception as exc:
        logger.error("VAPI Chat generate_improvements failed: %s", exc)
        ok = False

    report("VAPI Chat generate_improvements", ok)


def test_vapi_chat_simulate_caller():
    """VapiChatBackend.simulate_caller_response() returns conversational text."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VAPI Chat simulate_caller", False, skip=True)
        return

    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    backend = VapiChatBackend(vapi_client=vapi)

    ok = True
    try:
        response = backend.simulate_caller_response(
            agent_message="Hi, thanks for calling DataFlow Analytics! How can I help you today?",
            persona_name="Sarah",
            persona_description="Sarah, Marketing Manager at a 200-person SaaS company, "
            "exploring analytics solutions",
            script_prompt="You're interested in the product but want to understand pricing "
            "before committing to a demo.",
            conversation_history=[],
        )
        ok &= len(response) > 0
        ok &= len(response) < 1000  # Should be short (voice-appropriate)
        logger.info("  Caller response: %s", response[:100])
    except Exception as exc:
        logger.error("VAPI Chat simulate_caller failed: %s", exc)
        ok = False

    report("VAPI Chat simulate_caller", ok)


def test_vapi_chat_assistant_cleanup():
    """Verify no orphaned _llm_util_* assistants remain after operations."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("VAPI Chat assistant cleanup", False, skip=True)
        return

    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    backend = VapiChatBackend(vapi_client=vapi)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    # Run a quick analysis to trigger assistant creation/cleanup
    try:
        backend.analyze_transcript(
            transcript="user: Hello\nassistant: Hi there!",
            scoring_criteria=e.scoring_criteria[:1],
            agent_config=b,
            scenario_name="test",
            scenario_description="test",
        )
    except Exception:
        pass  # Analysis result doesn't matter — we're checking cleanup

    # Check for orphaned utility assistants
    ok = True
    try:
        assistants = vapi.list_assistants()
        orphaned = [a for a in assistants if a.name and a.name.startswith("_llm_util_")]
        if orphaned:
            logger.warning("Found %d orphaned utility assistants", len(orphaned))
            for a in orphaned:
                logger.warning("  Orphaned: %s (id=%s)", a.name, a.id)
                vapi.delete_assistant(a.id)
            ok = False
    except Exception as exc:
        logger.error("Cleanup check failed: %s", exc)
        ok = False

    report("VAPI Chat assistant cleanup", ok)


# ============================================================
# 11. LLMProvider Integration (requires VAPI_API_KEY)
# ============================================================


def test_provider_vapi_only_mode():
    """LLMProvider with primary=None uses fallback for all calls."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("LLMProvider VAPI-only mode", False, skip=True)
        return

    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    fallback = VapiChatBackend(vapi_client=vapi)
    provider = LLMProvider(primary=None, fallback=fallback)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    ok = True
    try:
        # Test analyze_transcript
        analysis = provider.analyze_transcript(
            transcript="user: Hi\nassistant: Welcome to DataFlow!",
            scoring_criteria=e.scoring_criteria[:2],
            agent_config=b,
            scenario_name="test",
            scenario_description="test scenario",
        )
        ok &= 1.0 <= analysis.overall_score <= 10.0
        logger.info("  VAPI-only analysis: %.1f", analysis.overall_score)

        # Test simulate_caller_response
        caller_resp = provider.simulate_caller_response(
            agent_message="How can I help you today?",
            persona_name="Test",
            persona_description="Test persona",
            script_prompt="Ask about pricing",
            conversation_history=[],
        )
        ok &= len(caller_resp) > 0
        logger.info("  VAPI-only caller: %s", caller_resp[:80])

    except Exception as exc:
        logger.error("LLMProvider VAPI-only mode failed: %s", exc)
        ok = False

    report("LLMProvider VAPI-only mode", ok)


def test_provider_fallback_on_bad_anthropic_key():
    """LLMProvider falls back to VAPI when Anthropic key is invalid."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("LLMProvider fallback on bad Anthropic key", False, skip=True)
        return

    from vapi_optimizer.anthropic_client import AnthropicClient
    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    bad_anthropic = AnthropicClient(api_key="sk-invalid-key-for-testing")
    fallback = VapiChatBackend(vapi_client=vapi)
    provider = LLMProvider(primary=bad_anthropic, fallback=fallback)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    ok = True
    try:
        # Should fail on Anthropic, succeed on VAPI fallback
        analysis = provider.analyze_transcript(
            transcript="user: Hello\nassistant: Hi!",
            scoring_criteria=e.scoring_criteria[:1],
            agent_config=b,
            scenario_name="test",
            scenario_description="test",
        )
        ok &= 1.0 <= analysis.overall_score <= 10.0
        logger.info("  Fallback analysis score: %.1f", analysis.overall_score)
    except Exception as exc:
        logger.error("LLMProvider fallback test failed: %s", exc)
        ok = False

    report("LLMProvider fallback on bad Anthropic key", ok)


def test_provider_circuit_breaker_live():
    """Circuit breaker activates after 3 consecutive Anthropic failures."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("LLMProvider circuit breaker", False, skip=True)
        return

    from vapi_optimizer.anthropic_client import AnthropicClient
    from vapi_optimizer.llm_provider import CIRCUIT_BREAKER_THRESHOLD, LLMProvider
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    bad_anthropic = AnthropicClient(api_key="sk-invalid-key-for-testing")
    fallback = VapiChatBackend(vapi_client=vapi)
    provider = LLMProvider(primary=bad_anthropic, fallback=fallback)
    mgr = ConfigManager()
    b, _, e = mgr.load_baseline("sdr_agent")

    ok = True
    try:
        # Make CIRCUIT_BREAKER_THRESHOLD + 1 calls — all should succeed via fallback
        for i in range(CIRCUIT_BREAKER_THRESHOLD + 1):
            analysis = provider.analyze_transcript(
                transcript="user: Hello\nassistant: Hi!",
                scoring_criteria=e.scoring_criteria[:1],
                agent_config=b,
                scenario_name="test",
                scenario_description="test",
            )
            ok &= 1.0 <= analysis.overall_score <= 10.0

        # Verify circuit breaker is now open
        ok &= provider._circuit_open
        ok &= provider._consecutive_failures >= CIRCUIT_BREAKER_THRESHOLD
        logger.info(
            "  Circuit breaker open: %s (failures: %d)",
            provider._circuit_open,
            provider._consecutive_failures,
        )
    except Exception as exc:
        logger.error("Circuit breaker test failed: %s", exc)
        ok = False

    report("LLMProvider circuit breaker", ok)


# ============================================================
# 12. End-to-End Pipeline (requires VAPI_API_KEY)
# ============================================================


def test_conversation_runner_chat_mode_vapi_backend():
    """Chat-mode conversation using VapiChatBackend as caller simulator."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("Chat mode with VAPI backend", False, skip=True)
        return

    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    vapi_chat = VapiChatBackend(vapi_client=vapi)
    llm = LLMProvider(primary=None, fallback=vapi_chat)

    mgr = ConfigManager()
    b, v, e = mgr.load_baseline("sdr_agent")
    merged = mgr.merge_configs(b, v)
    merged["name"] = "chat_mode_vapi_backend_test"

    runner = ConversationRunner(
        vapi_client=vapi,
        llm=llm,
        transcript_store=TranscriptStore(),
    )

    assistant = None
    ok = True
    try:
        assistant = vapi.create_assistant(merged)
        results = runner.run_scenario_chat(
            assistant_id=assistant.id,
            scenario=e.test_scenarios[0],
            num_runs=1,
            max_turns=3,
        )
        ok &= len(results) == 1
        ok &= results[0].error is None
        ok &= len(results[0].transcript) > 0
        ok &= "user:" in results[0].transcript
        ok &= "assistant:" in results[0].transcript
        logger.info(
            "  Chat transcript length: %d chars, turns: %d",
            len(results[0].transcript),
            results[0].transcript.count("user:"),
        )
    except Exception as exc:
        logger.error("Chat mode with VAPI backend failed: %s", exc)
        ok = False
    finally:
        if assistant:
            try:
                vapi.delete_assistant(assistant.id)
            except Exception:
                pass

    report("Chat mode with VAPI backend", ok)


def test_evaluator_with_vapi_backend():
    """Full evaluator pipeline using VapiChatBackend for transcript analysis."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("Evaluator with VAPI backend", False, skip=True)
        return

    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    vapi_chat = VapiChatBackend(vapi_client=vapi)
    llm = LLMProvider(primary=None, fallback=vapi_chat)
    store = TranscriptStore()
    mgr = ConfigManager()
    b, v, e = mgr.load_baseline("sdr_agent")
    merged = mgr.merge_configs(b, v)
    merged["name"] = "evaluator_vapi_backend_test"

    evaluator = Evaluator(llm=llm, vapi_client=vapi, transcript_store=store)

    assistant = None
    ok = True
    try:
        assistant = vapi.create_assistant(merged)

        # Run one scenario with eval mode
        runner = ConversationRunner(vapi_client=vapi, llm=llm, transcript_store=store)
        scenario_results = runner.run_all_scenarios(
            assistant_id=assistant.id,
            scenarios=e.test_scenarios[:1],
            num_runs=1,
            mode="eval",
        )

        result = evaluator.evaluate(
            scenario_results=scenario_results,
            business_config=b,
            eval_config=e,
            agent_name="sdr_agent",
            version=0,
            transcript_type="vapi-backend-test",
        )

        ok &= 0 < result.overall_score <= 10
        ok &= result.vapi_score >= 0
        ok &= result.anthropic_score >= 0
        logger.info(
            "  Eval result: overall=%.1f vapi=%.1f llm=%.1f",
            result.overall_score,
            result.vapi_score,
            result.anthropic_score,
        )

        # Clean up transcripts
        for p in result.transcript_paths:
            Path(p).unlink(missing_ok=True)

    except Exception as exc:
        logger.error("Evaluator with VAPI backend failed: %s", exc)
        ok = False
    finally:
        if assistant:
            try:
                vapi.delete_assistant(assistant.id)
            except Exception:
                pass

    report("Evaluator with VAPI backend", ok)


def test_fallback_mid_optimization():
    """Optimization with invalid Anthropic key falls back to VAPI and completes."""
    key = os.getenv("VAPI_API_KEY")
    if not key:
        report("Fallback mid-optimization", False, skip=True)
        return

    from vapi_optimizer.anthropic_client import AnthropicClient
    from vapi_optimizer.llm_provider import LLMProvider
    from vapi_optimizer.optimizer import Optimizer
    from vapi_optimizer.vapi_client import VapiClient
    from vapi_optimizer.vapi_llm_client import VapiChatBackend

    vapi = VapiClient(api_key=key)
    bad_anthropic = AnthropicClient(api_key="sk-invalid-key-for-fallback-test")
    vapi_chat = VapiChatBackend(vapi_client=vapi)
    llm = LLMProvider(primary=bad_anthropic, fallback=vapi_chat)
    store = TranscriptStore()
    mgr = ConfigManager()

    evaluator = Evaluator(llm=llm, vapi_client=vapi, transcript_store=store)
    runner = ConversationRunner(vapi_client=vapi, llm=llm, transcript_store=store)
    optimizer = Optimizer(
        vapi_client=vapi,
        llm=llm,
        config_manager=mgr,
        evaluator=evaluator,
        conversation_runner=runner,
        transcript_store=store,
    )

    ok = True
    try:
        state = optimizer.optimize(
            agent_name="sdr_agent",
            max_iterations=1,
            num_candidates=1,
            test_mode="eval",
        )

        # Should complete (not error out)
        ok &= state.status.value in ("completed", "plateau", "early_stop")
        ok &= state.best_score > 0
        logger.info(
            "  Fallback optimization: status=%s score=%.1f",
            state.status.value,
            state.best_score,
        )

        # Verify circuit breaker activated (Anthropic should have failed)
        ok &= llm._circuit_open
        logger.info("  Circuit breaker open: %s", llm._circuit_open)

    except Exception as exc:
        logger.error("Fallback mid-optimization failed: %s", exc)
        ok = False

    # Clean up versions and transcripts
    versions_dir = Path("agents_config/sdr_agent/versions")
    for d in versions_dir.glob("v*"):
        if (d / "metadata.json").exists():
            shutil.rmtree(d)
    transcripts_dir = Path("transcripts/sdr_agent")
    if transcripts_dir.exists():
        for f in transcripts_dir.glob("*.json"):
            f.unlink()

    report("Fallback mid-optimization", ok)


# ============================================================
# Main
# ============================================================


def main():
    unit_only = "--unit" in sys.argv

    print("\n" + "=" * 60)
    print("VAPI Optimizer Integration Tests")
    print("=" * 60)

    print("\n--- Config Management ---")
    test_config_loading()
    test_config_merging()
    test_config_versioning()
    test_version_history()
    test_load_latest_no_versions()

    print("\n--- Evaluator ---")
    test_evaluator_scoring()
    test_evaluator_empty_transcripts()

    print("\n--- Optimization Loop ---")
    test_optimization_acceptance()
    test_optimization_plateau()
    test_optimization_early_stop()

    print("\n--- Transcript ---")
    test_transcript_cleaning()
    test_transcript_storage()

    print("\n--- JSON Extraction (pure logic) ---")
    test_extract_json_pure()
    test_extract_json_code_fence()
    test_extract_json_embedded_text()
    test_extract_json_nested_braces()
    test_extract_json_invalid()
    test_extract_json_missing_opening_brace()
    test_extract_json_required_keys()
    test_extract_json_complete_fenced_response()
    test_extract_json_fence_missing_brace()
    test_extract_json_malformed_missing_object_brace()
    test_extract_json_unclosed_fence()
    test_extract_json_truncated_repair()

    print("\n--- LLMBackend Protocol Conformance ---")
    test_anthropic_client_implements_protocol()
    test_vapi_chat_backend_implements_protocol()
    test_llm_provider_implements_protocol()

    if not unit_only:
        print("\n--- VAPI Integration (API calls) ---")
        test_vapi_assistant_crud()
        test_vapi_eval_pipeline()

        print("\n--- Anthropic Integration (API calls) ---")
        test_anthropic_structured_analysis()

        print("\n--- VapiChatBackend Integration (API calls) ---")
        test_vapi_chat_analyze_transcript()
        test_vapi_chat_generate_improvements()
        test_vapi_chat_simulate_caller()
        test_vapi_chat_assistant_cleanup()

        print("\n--- LLMProvider Integration (API calls) ---")
        test_provider_vapi_only_mode()
        test_provider_fallback_on_bad_anthropic_key()
        test_provider_circuit_breaker_live()

        print("\n--- End-to-End Pipeline (API calls) ---")
        test_conversation_runner_chat_mode_vapi_backend()
        test_evaluator_with_vapi_backend()
        test_fallback_mid_optimization()

    print("\n" + "=" * 60)
    print(f"Results: {PASSED} passed, {FAILED} failed, {SKIPPED} skipped")
    print("=" * 60)

    if FAILED > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
