"""Test Anthropic tool-based config optimization."""

import os
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

from dotenv import load_dotenv

load_dotenv("/Users/rbcorx/work/b2b_startup/code/learn-ml/.env")

from vapi_optimizer.anthropic_client import AnthropicClient
from vapi_optimizer.config_manager import ConfigManager
from vapi_optimizer.agent_config import TranscriptAnalysis, CriterionScore

key = os.getenv("ANTHROPIC_API_KEY")
client = AnthropicClient(api_key=key)
mgr = ConfigManager()
b, v, e = mgr.load_baseline("sdr_agent")

print("=== Test: Tool-based config optimization ===")

# Create a mock analysis with poor scores to trigger improvements
mock_analysis = TranscriptAnalysis(
    overall_score=4.5,
    criterion_scores=[
        CriterionScore(
            criterion_name="qualification_effectiveness",
            score=3.0,
            evidence="Agent never asked about budget or timeline.",
            suggestions=["Add BANT questions early"],
        ),
        CriterionScore(
            criterion_name="objection_handling",
            score=4.0,
            evidence="Agent gave up too quickly when prospect said too expensive.",
            suggestions=["Focus on ROI"],
        ),
        CriterionScore(
            criterion_name="conversation_flow",
            score=6.0,
            evidence="Generally natural but responses too long.",
            suggestions=["Shorten responses"],
        ),
        CriterionScore(
            criterion_name="closing_ability",
            score=4.0,
            evidence="Never proposed a demo.",
            suggestions=["Always propose next step"],
        ),
        CriterionScore(
            criterion_name="professionalism",
            score=7.0,
            evidence="Polite and professional.",
            suggestions=[],
        ),
    ],
    strengths=["Professional tone"],
    weaknesses=[
        "Poor qualification",
        "Weak objection handling",
        "No closing attempt",
        "Responses too long for voice",
    ],
    critical_failures=["Never asked about budget despite prospect bringing up cost"],
    improvement_priority=[
        "Add BANT qualification",
        "Improve objection handling",
        "Add closing strategy",
    ],
)

candidates, should_stop = client.generate_improvements(
    current_config=b,
    analyses=[mock_analysis],
    scoring_criteria=e.scoring_criteria,
    num_candidates=2,
)

print(f"  Should stop: {should_stop}")
print(f"  Candidates generated: {len(candidates)}")
for i, c in enumerate(candidates):
    changed = []
    if c.system_prompt != b.system_prompt:
        changed.append("system_prompt")
    if c.first_message != b.first_message:
        changed.append("first_message")
    if c.temperature != b.temperature:
        changed.append("temperature")
    if c.goals != b.goals:
        changed.append("goals")
    if c.personality_traits != b.personality_traits:
        changed.append("personality")
    if c.objection_handling_strategies != b.objection_handling_strategies:
        changed.append("objections")
    print(f"  Candidate {i}: changed fields = {changed}")
    print(f"    System prompt first 100 chars: {c.system_prompt[:100]}...")

assert len(candidates) > 0, "No candidates generated!"
assert not should_stop, "Should not have stopped with low scores"
print("  Test PASSED")
