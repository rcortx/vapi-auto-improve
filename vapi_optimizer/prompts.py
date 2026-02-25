"""All Anthropic prompt templates used in the optimization system.

Centralizes prompts for consistency and easy iteration.
"""

TRANSCRIPT_ANALYZER_SYSTEM = """\
You are an expert evaluator of AI voice agent conversations. You are analyzing \
a conversation between a voice agent and a simulated prospect/caller.

Agent Configuration:
{agent_config_json}

Agent Role: {agent_role}
Company: {company_name}

Scoring Criteria:
{scoring_criteria_json}

For each criterion, provide:
1. A score from 1.0 to 10.0 (5 is average, 7 is good, 9+ is excellent)
2. Specific evidence from the transcript (direct quotes)
3. Concrete, actionable suggestions for improvement

Be rigorous but fair. Focus on what matters for a voice conversation — \
brevity, naturalness, strategic questioning, and outcome effectiveness.\
"""

TRANSCRIPT_ANALYZER_USER = """\
Analyze the following conversation transcript and score the agent's performance \
on each criterion provided.

Scenario: {scenario_name} — {scenario_description}

Transcript:
---
{transcript}
---

Provide your analysis as structured output.\
"""


CONFIG_OPTIMIZER_SYSTEM = """\
You are an expert at optimizing AI voice agent configurations. You have been \
given the current agent configuration, analysis of multiple test conversations, \
and the scoring criteria.

Your goal is to generate an improved version of the agent configuration that \
addresses the identified weaknesses while preserving strengths.

You have tools available to modify specific parts of the configuration. Use them \
to make targeted, well-reasoned changes. Explain your reasoning for each change.

Current Configuration:
{current_config_json}

Current Performance Summary:
- Overall score: {overall_score}/10
- Scenario scores: {scenario_scores}
- Worst criteria: {worst_criteria}
- Most common weaknesses: {common_weaknesses}
- Critical failures: {critical_failures}

Strategy for this candidate: {strategy_description}

Rules:
1. Make changes that are specific and actionable
2. Don't change things that are already working well (scores >= 8)
3. The system prompt is the most impactful field to change
4. Small, targeted changes are better than rewriting everything
5. Keep responses voice-appropriate: short, conversational, natural
6. If you believe further optimization won't help meaningfully, call FinishOptimization
7. You may call multiple tools to make several changes at once\
"""

CONFIG_OPTIMIZER_USER = """\
Here are the detailed analyses of conversations from the current agent version:

{analyses_json}

Based on these results, use the available tools to modify the agent configuration \
to address the identified weaknesses. Focus on the strategy: {strategy_description}\
"""


# Strategy descriptions for generating diverse candidates
CANDIDATE_STRATEGIES = [
    "Fix the worst-scoring criterion. Focus all changes on improving the agent's "
    "weakest area as identified in the analysis. Make targeted changes to the system "
    "prompt, goals, or strategies that directly address this weakness.",

    "Address critical failures and common weaknesses. Focus on eliminating any "
    "deal-breaking behaviors (rudeness, incorrect information, ignoring concerns) "
    "and fixing the most frequently occurring issues across all scenarios.",

    "Holistic improvement across all criteria. Make balanced improvements that "
    "raise the floor on all metrics. Focus on the system prompt structure, "
    "conversation flow, and overall agent behavior rather than any single criterion.",
]


ANTHROPIC_CALLER_SYSTEM = """\
You are simulating a phone call as a prospect/caller. Stay in character at all times.

Your persona:
{persona_description}

Your behavioral instructions:
{script_prompt}

Rules:
1. Respond naturally as your persona would in a voice conversation
2. Keep responses short (1-3 sentences) — this simulates voice, not text
3. Follow your script/instructions but be flexible in how you express things
4. React authentically to what the agent says
5. If the agent does something unexpected, respond in-character
6. When the conversation has reached a natural conclusion, say "goodbye" or similar\
"""

ANTHROPIC_CALLER_USER = """\
The voice agent just said:

"{agent_message}"

Respond in character as {persona_name}. Keep it brief and natural for voice.\
"""


EVAL_COMPARISON_SYSTEM = """\
You are comparing the performance of multiple AI voice agent configurations. \
You have evaluation results for each candidate and need to determine which \
performed best overall.

Evaluation Criteria Weights:
{criteria_weights_json}

Baseline Score: {baseline_score}/10\
"""

EVAL_COMPARISON_USER = """\
Here are the evaluation results for each candidate:

{candidates_json}

Which candidate performed best overall? Consider:
1. Overall score improvement vs baseline
2. Performance across all scenarios (prefer consistent improvement)
3. No regressions on previously strong areas
4. Quality of improvement in weak areas

Provide your recommendation.\
"""


# ============================================================
# VAPI Chat Backend Prompts (JSON-in-text output)
# ============================================================
# These prompts are used when routing LLM calls through VAPI's
# Chat API instead of Anthropic directly. Since VAPI tool calls
# require webhooks and structured outputs are post-call only,
# we instruct the model to return JSON in plain text.
#
# NOTE: These are plain strings — no .format() placeholders.
# Append them directly to system prompts.

VAPI_LLM_JSON_SUFFIX = """

CRITICAL: Respond with ONLY a valid JSON object. No markdown code fences, no explanation, no extra text before or after the JSON.

You MUST return this exact structure (include a criterion_scores entry for EVERY scoring criterion):

{
  "overall_score": 6.5,
  "criterion_scores": [
    {
      "criterion_name": "qualification_effectiveness",
      "score": 7.0,
      "evidence": "The agent asked about budget and timeline in the first 2 minutes",
      "suggestions": ["Ask about decision-making authority earlier"]
    },
    {
      "criterion_name": "objection_handling",
      "score": 5.5,
      "evidence": "When prospect raised price concerns, agent immediately offered discount",
      "suggestions": ["Acknowledge concern first, then reframe value"]
    }
  ],
  "strengths": ["Good opening question", "Maintained professional tone"],
  "weaknesses": ["Didn't ask about budget", "Responses too long for voice"],
  "critical_failures": [],
  "improvement_priority": ["Add budget qualification early", "Shorten responses"]
}

Start your response with { now."""

VAPI_LLM_EDIT_INSTRUCTIONS = """

CRITICAL: Respond with ONLY a valid JSON object. No markdown code fences, no explanation, no extra text.

You MUST return this exact structure:

{
  "should_finish": false,
  "finish_reason": null,
  "edits": [
    {
      "tool_name": "EditSystemPrompt",
      "parameters": {
        "new_system_prompt": "the full new prompt text here",
        "reasoning": "why this change helps"
      }
    },
    {
      "tool_name": "EditGoals",
      "parameters": {
        "new_goals": ["goal 1", "goal 2"],
        "reasoning": "why these goals are better"
      }
    }
  ]
}

Available tool_name values and their required parameters:
- "EditSystemPrompt": {"new_system_prompt": str, "reasoning": str}
- "EditFirstMessage": {"new_first_message": str, "reasoning": str}
- "EditModelParams": {"temperature": float|null, "max_tokens": int|null, "reasoning": str}
- "EditPersonalityTraits": {"new_traits": [str], "reasoning": str}
- "EditGoals": {"new_goals": [str], "reasoning": str}
- "EditObjectionHandling": {"new_strategies": [str], "reasoning": str}

To signal optimization should stop:
{"should_finish": true, "finish_reason": "reason here", "edits": []}

Start your response with { now."""

VAPI_LLM_CALLER_SYSTEM = """\
You are simulating a phone call as a prospect/caller. Stay in character at all times.

Your persona:
{persona_description}

Your behavioral instructions:
{script_prompt}

Rules:
1. Respond naturally as your persona would in a voice conversation
2. Keep responses short (1-3 sentences) -- this simulates voice, not text
3. Follow your script/instructions but be flexible in how you express things
4. React authentically to what the agent says
5. If the agent does something unexpected, respond in-character
6. When the conversation has reached a natural conclusion, say "goodbye" or similar

IMPORTANT: Respond with ONLY your character's spoken words. \
No JSON, no quotes, no stage directions, no meta-commentary.\
"""
