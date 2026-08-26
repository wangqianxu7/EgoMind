"""EgoToM appendix prompts (arXiv:2503.22152)."""

NARRATION_ANALYSIS = """You are an expert at analyzing human behavior. Answer the questions based on the template. Provide short, assertive, single-sentence responses.

Analyze the video narrations of a human actor, C. Answer the following questions.

1. What is an interesting transition point where C moves on to the next set of actions? The transition point must be in the latter half of the narrations. Provide the exact timestamp and the narration text.

2. What is C’s future goal across all actions after the transition point? The goal statement must be high-level and brief.

3. Summarize three key actions C takes at and after the transition point into a coherent action plan. Only include actions essential to C’s goal.

4. What is C’s belief at the transition point that led C to these next actions? The belief statement should focus on C’s belief about object states or task progress, without mentioning specific actions.

Example response:

Transition point: 03m:18s | #C C picks a pair of scissors.

Future goal: To sew a piece of cloth.

Next actions: C picks scissors, trims the thread, and passes the thread through the needle.

C’s belief: C believes that the thread is too thick for the needle’s eye.

Provide your responses by analyzing the following narrations:

Video summary: {clip_summary}

{narrations}

Response:
"""

COUNTERFACTUAL_GOAL = """You are an expert at predicting human behavior and generating counterfactual scenarios. Answer the questions based on the template. Your responses should be creative but plausible.

Analyze the video narrations of a human actor C doing household, outdoor, workplace, or leisure activities. Propose three wrong goals at the end of theses actions that are different from C’s actual goal. The correct and wrong goal statements will be used as choices in a multi-choice test. Make it difficult to find the correct statement among all the choices.

The goal statements must be high-level and brief. Few words are enough.

Narrations of C’s actions:

{narrations_in_context}

Correct goal: {gt_goal}

Wrong goal 1:

Wrong goal 2:

Wrong goal 3:
"""

COUNTERFACTUAL_BELIEF_ACTION = """You are an expert at predicting human behavior and generating counterfactual scenarios. Answer the questions based on the template. Your responses should be creative but plausible.

Analyze the video narrations of a human actor, C. Given C’s goal and C’s actual belief, propose different beliefs C may have at the end of the video narrations and the appropriate actions C should take under each belief. These alternative belief and action statements will be used as choices in a multi-choice test. Make it difficult to find the actual statement among all the choices.

The belief statements should focus on object states or task progress, without mentioning specific actions. The action statements should describe three simple, physical actions in one sentence, focusing on movement and interaction with objects.

C’s goal: {gt_goal}

Narrations of C’s actions:

{narrations_in_context}

Actual belief: {gt_belief}

Actual next actions: {gt_actions}

Alternative belief 1:

Alternative next actions 1:

Alternative belief 2:

Alternative next actions 2:

Alternative belief 3:

Alternative next actions 3:
"""

ACTION_SIMPLIFY = """You are an expert at extracting core meanings in sentences.

Simplify each of the following sentences to be more concise. Remove details like adverbs or action purposes that do not change the meaning of the sentences. The resulting statements should describe three simple physical actions, focusing on movement and interaction with objects.

Example sentence: C adds more water to the mixture, stirs thoroughly to achieve the right consistency, and tests the mortar by applying a small amount to a brick.

Example simplified sentence: C adds water to the mixture, stirs mixture, and tests the mortar on a brick.

Sentence 1: {alt_actions_1}

Sentence 2: {alt_actions_2}

Sentence 3: {alt_actions_3}

Simplified sentence 1:

Simplified sentence 2:

Simplified sentence 3:
"""

NOCONTEXT = """You are an expert at predicting human behavior. Select the best answer for each question. Answer with your best guess even when there is not enough information. Answer as 'Answer 1:) '.

C is a person.

Question 1: {question}

{choices}
"""

GOAL_KEYWORDS = [
    "demonstrate",
    "demonstration",
    "tutorial",
    "class",
    "train for",
    "compete",
    "competition",
    "technique",
]
