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
1. A score from 1.0 to 10.0 (use the full range: 1-3 = poor, 4-5 = below average, \
6 = average, 7 = good, 8 = very good, 9-10 = excellent)
2. Specific evidence from the transcript (direct quotes showing what went well or poorly)
3. Concrete, actionable suggestions for improvement — each suggestion should describe \
a specific change to the agent's system prompt, goals, or behavior instructions

Your suggestions MUST be specific enough to implement. Bad: "improve closing". \
Good: "Add explicit instruction in the system prompt: after 2-3 discovery exchanges, \
transition to proposing a demo with specific time slots."

Focus on what matters for a voice conversation — brevity, naturalness, strategic \
questioning, and outcome effectiveness.\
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

Your goal is to generate a SIGNIFICANTLY improved version of the agent configuration \
that addresses the identified weaknesses while preserving strengths.

You have tools available to modify specific parts of the configuration. Use them \
to make well-reasoned changes. Explain your reasoning for each change.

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
2. The system prompt is the MOST impactful field — always edit it when the score is below 7
3. When the overall score is below 5.0, make BOLD changes: rewrite the system prompt \
substantially, add explicit behavioral instructions with example phrases, restructure \
conversation flow guidance. Small tweaks won't move the needle enough.
4. When the score is 5.0-7.0, make targeted but meaningful changes
5. When the score is above 7.0, make small, careful refinements
6. Address MULTIPLE weaknesses in a single edit — don't just fix one thing
7. Keep responses voice-appropriate: short, conversational, natural
8. Add concrete example phrases and conversation patterns to the system prompt — \
agents follow explicit examples much better than abstract instructions
9. If you believe further optimization won't help meaningfully, call FinishOptimization
10. You SHOULD call multiple tools to make several changes at once (system prompt + goals \
+ objection handling is a powerful combination)\
"""

CONFIG_OPTIMIZER_USER = """\
Here are the detailed analyses of conversations from the current agent version:

{analyses_json}

Based on these results, use the available tools to modify the agent configuration \
to address the identified weaknesses. Focus on the strategy: {strategy_description}

IMPORTANT: Look carefully at the evidence quotes and suggestions from each criterion. \
Use them to craft specific system prompt instructions. For example, if the evidence shows \
the agent never asked about budget, add an explicit instruction like "Always ask about \
budget within the first 3 exchanges." If closing was weak, add example closing phrases \
the agent should use.

Make your changes now — use multiple tools for maximum impact.\
"""


# Strategy descriptions for generating diverse candidates
CANDIDATE_STRATEGIES = [
    "Comprehensive overhaul targeting the worst criteria AND common weaknesses. "
    "Rewrite the system prompt to add explicit behavioral instructions with example "
    "phrases for each weak area. Add structured conversation flow guidance (e.g., "
    "'After 2-3 discovery exchanges, transition to demo booking'). Update goals to "
    "include specific, measurable actions. Update objection handling with concrete "
    "response templates. Make MULTIPLE tool calls to change system prompt, goals, "
    "and objection handling together for maximum impact.",

    "Address critical failures and conversation structure. Focus on eliminating any "
    "deal-breaking behaviors (rudeness, incorrect information, ignoring concerns) "
    "and add explicit conversation milestones to the system prompt — e.g., 'By exchange 3, "
    "you should have asked about their current solution and pain points. By exchange 5, "
    "propose a demo.' Include example phrases for each milestone.",

    "Holistic improvement with emphasis on voice-native patterns. Rewrite the system "
    "prompt to follow a voice-optimized structure: (1) persona & tone, (2) conversation "
    "stages with transition phrases, (3) explicit do/don't rules, (4) closing playbook. "
    "Add example phrases the agent can use verbatim. Ensure every response instruction "
    "emphasizes brevity (1-2 sentences max) and conversational naturalness.",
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
