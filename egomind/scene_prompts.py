"""Prompts for VLM event mining, LLM intent timelines, and scene judging.

Event-window wording follows EyeWO ESTP-Gen: first-person, visible-only,
no frame-by-frame dump, expand the narration with spatial/object/state detail.
"""

EVENT_WINDOW = """You are labeling a first-person egocentric clip of camera wearer C.
The images are sampled at about 2 FPS. Each image matches one timestamp below.
Only describe what is visibly present. Do not guess off-screen objects or hidden intent.
Do not caption frame by frame: group a continuous action into one event.
If a narration is given, expand it with visible color, spatial layout, hands, and state change. Do not contradict the video.

Window: {t0:.1f}s – {t1:.1f}s
Frame timestamps (seconds): {frame_times}
Narrations in this window:
{narrations}

Return JSON only:
{{
  "events": [
    {{
      "start": 120.0,
      "end": 124.0,
      "actor": "C",
      "action": "opens the white refrigerator with the right hand",
      "objects": ["refrigerator"],
      "state_before": "door closed",
      "state_after": "door open",
      "visibility": 0.92,
      "uncertain": false,
      "spatial": "refrigerator is in front-left of C"
    }}
  ]
}}
If nothing distinctive is visible, return {{"events": []}}.
"""

INTENT_TIMELINE = """You reconstruct C's intent from an event timeline.
Build Goal -> Sub-goal -> Immediate Intent -> Action -> Outcome links.
Each intent must cite at least one evidence interval.
Use only events that are visually supported. Mark source as observed, derived, or generated.

Events:
{events}

Narrations (prefix):
{narrations}

Optional GoalStep / EgoToM hints:
{hints}

Return JSON:
{{
  "intents": [
    {{
      "goal": "prepare food",
      "subgoal": "retrieve an ingredient",
      "immediate_intent": "get milk",
      "belief": "C believes milk is in the refrigerator",
      "source": "derived",
      "evidence_intervals": [[80.0, 92.0], [118.0, 126.0]]
    }}
  ]
}}
"""

SCENE_JUDGE = """Score whether this scene is worth a streaming intent question.
Do not invent visibility. Respect the rule scores already computed.
Prefer scenes with a clear object, a state change, or a goal-directed hand action.
Downscore generic walk / look / stand.

Scene:
{scene}

Rule scores: {rule_scores}

Return JSON:
{{
  "scores": {{
    "descriptive": 0.0,
    "explanatory": 0.0,
    "predictive": 0.0,
    "counterfactual": 0.0
  }},
  "selected_types": ["explanatory"],
  "reason": "short reason"
}}
Scores are 0-1. Only select a type if it is truly licensed by evidence.
"""

COUNTERFACTUAL_JUDGE = """Judge whether this intervention is valid and the replan is reasonable.
Original state: {original_state}
Intervention: {intervention}
Updated intent: {updated_intent}
Replanned action: {replanned_action}
Original next action: {original_action}

Return JSON:
{{
  "ok": true,
  "reason": "..."
}}
ok is true only if the intervention changes a real precondition and the replan is a plausible alternative, not a paraphrase of the original action.
"""
