"""Event timeline, intent timeline, and dimension-aware Scene Router."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from egomind.questions.common import is_camera, is_generic_action, strip_tag, tokenize
from egomind.schema import Intent, SCHEMA_VERSION, SceneCandidate, SceneEvent
from egomind.scene_prompts import EVENT_WINDOW, INTENT_TIMELINE, SCENE_JUDGE
from egomind.source_clips import overlaps_uncertain
from egomind.windows import sliding_windows

CompleteFn = Callable[..., str]


def _json_blob(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def infer_objects(text: str) -> list[str]:
    toks = [w for w in re.findall(r"[a-z]{3,}", strip_tag(text).lower())]
    stop = {
        "the", "and", "with", "from", "then", "into", "onto", "over", "that",
        "this", "picks", "puts", "takes", "opens", "closes", "holds",
    }
    out = []
    for w in toks:
        if w in stop or w == "c":
            continue
        if w not in out:
            out.append(w)
        if len(out) >= 4:
            break
    return out


def events_from_narrations(
    records: list[dict],
    duration: float,
    *,
    cuid: str = "clip",
    pad: float = 2.0,
) -> list[dict[str, Any]]:
    events = []
    for i, rec in enumerate(records):
        text = rec.get("text") or rec.get("narration_text") or ""
        t = float(rec.get("t_rel", rec.get("timestamp_sec", 0.0)))
        if t < 0.5 or t > duration - 0.5:
            continue
        uncertain = bool(rec.get("uncertain")) or bool(re.search(r"#unknown|#unsure", text, re.I))
        events.append(
            SceneEvent(
                event_id=f"{cuid}|evt|{i}|{int(t)}",
                start=max(0.0, t - 1.0),
                end=min(duration, t + pad),
                actor="C" if is_camera(text) else "O",
                action=strip_tag(text),
                objects=infer_objects(text),
                visibility=0.35 if is_generic_action(text) else 0.75,
                uncertain=uncertain,
                source="narration",
            ).model_dump()
        )
    return events


def iou(a: dict, b: dict) -> float:
    lo = max(float(a["start"]), float(b["start"]))
    hi = min(float(a["end"]), float(b["end"]))
    inter = max(0.0, hi - lo)
    union = max(float(a["end"]), float(b["end"])) - min(float(a["start"]), float(b["start"]))
    return inter / union if union > 1e-6 else 0.0


def action_similar(a: str, b: str) -> bool:
    ta, tb = tokenize(a), tokenize(b)
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.6


def merge_events(events: list[dict], merge_iou: float = 0.4) -> list[dict]:
    ordered = sorted(events, key=lambda e: (float(e["start"]), float(e["end"])))
    out: list[dict] = []
    for ev in ordered:
        if (
            out
            and iou(out[-1], ev) >= merge_iou
            and action_similar(out[-1]["action"], ev["action"])
        ):
            cur = out[-1]
            cur["end"] = max(float(cur["end"]), float(ev["end"]))
            cur["start"] = min(float(cur["start"]), float(ev["start"]))
            cur["visibility"] = max(float(cur.get("visibility") or 0), float(ev.get("visibility") or 0))
            cur["uncertain"] = bool(cur.get("uncertain") or ev.get("uncertain"))
            objs = list(dict.fromkeys((cur.get("objects") or []) + (ev.get("objects") or [])))
            cur["objects"] = objs
        else:
            out.append(dict(ev))
    return out


def parse_vlm_events(raw: str, window: tuple[float, float], cuid: str, idx: int) -> list[dict]:
    blob = _json_blob(raw) or {}
    out = []
    t0, t1 = window
    for j, ev in enumerate(blob.get("events") or []):
        start = float(ev.get("start", t0))
        end = float(ev.get("end", t1))
        start = min(max(start, t0), t1)
        end = min(max(end, start), t1)
        out.append(
            SceneEvent(
                event_id=f"{cuid}|vlm|{idx}|{j}",
                start=start,
                end=end,
                actor=str(ev.get("actor") or "C"),
                action=str(ev.get("action") or "").strip(),
                objects=list(ev.get("objects") or []),
                state_before=ev.get("state_before"),
                state_after=ev.get("state_after"),
                spatial=str(ev["spatial"]) if ev.get("spatial") else None,
                visibility=float(ev.get("visibility") or 0.7),
                uncertain=bool(ev.get("uncertain")),
                source="vlm",
            ).model_dump()
        )
    return [e for e in out if e["action"]]


def _fmt_frame_times(times: list[float] | None) -> str:
    if not times:
        return "(not listed)"
    return ", ".join(f"{t:.1f}" for t in times)


def mine_window_events(
    client: Any,
    complete: CompleteFn,
    *,
    narrations: str,
    t0: float,
    t1: float,
    cuid: str,
    idx: int,
    images: list[bytes] | None = None,
    frame_times: list[float] | None = None,
) -> list[dict]:
    prompt = EVENT_WINDOW.format(
        t0=t0,
        t1=t1,
        narrations=narrations,
        frame_times=_fmt_frame_times(frame_times),
    )
    try:
        raw = complete(client, prompt, max_tokens=400, images=images)
    except TypeError:
        raw = complete(client, prompt, max_tokens=400)
    return parse_vlm_events(raw, (t0, t1), cuid, idx)


def window_narrations(records: list[dict], t0: float, t1: float) -> str:
    lines = []
    for rec in records:
        t = float(rec.get("t_rel", rec.get("timestamp_sec", 0.0)))
        if t0 - 1e-6 <= t <= t1 + 1e-6:
            text = rec.get("text") or rec.get("narration_text") or ""
            lines.append(f"{t:.1f}s | {text}")
    return "\n".join(lines) or "(no narrations in window)"


def intents_from_trial(trial: dict | None) -> list[dict]:
    if not trial or not trial.get("ok"):
        return []
    t = float(trial["transition_rel_sec"])
    dur = float(trial.get("clip_duration") or t + 30)
    return [
        Intent(
            goal=trial.get("gt_goal"),
            immediate_intent=trial.get("gt_actions"),
            belief=trial.get("gt_belief"),
            source="generated",
            evidence_intervals=[[max(0.0, t - 8.0), min(dur, t + 12.0)]],
        ).model_dump()
    ]


def parse_intents(raw: str) -> list[dict]:
    blob = _json_blob(raw) or {}
    out = []
    for rec in blob.get("intents") or []:
        try:
            out.append(Intent.model_validate(rec).model_dump())
        except Exception:  # noqa: BLE001
            continue
    return out


def mine_intents(
    client: Any,
    complete: CompleteFn,
    *,
    events: list[dict],
    narrations: str,
    hints: str = "",
) -> list[dict]:
    raw = complete(
        client,
        INTENT_TIMELINE.format(
            events=json.dumps(events[:16], ensure_ascii=False)[:3500],
            narrations=narrations[:1200],
            hints=(hints or "(none)")[:800],
        ),
        max_tokens=300,
    )
    return parse_intents(raw)


def rule_scores(event: dict, nxt: dict | None, prior: dict | None) -> dict[str, float]:
    vis = float(event.get("visibility") or 0.5)
    distinctive = not is_generic_action(event.get("action") or "")
    has_obj = bool(event.get("objects"))
    state_change = bool(event.get("state_before") or event.get("state_after"))
    d = vis * (0.95 if distinctive else 0.25)
    e = 0.2
    if distinctive and (has_obj or state_change) and prior:
        e = 0.88
    elif distinctive and has_obj:
        e = 0.62
    p = 0.12
    if nxt:
        dt = float(nxt["start"]) - float(event["end"])
        if 4.0 <= dt <= 55.0:
            p = 0.86 if distinctive else 0.4
    c = 0.15
    if (state_change or has_obj) and distinctive:
        c = 0.72
        if not nxt:
            c = 0.35
    return {
        "descriptive": round(min(1.0, d), 3),
        "explanatory": round(min(1.0, e), 3),
        "predictive": round(min(1.0, p), 3),
        "counterfactual": round(min(1.0, c), 3),
    }


def parse_judge(raw: str) -> dict[str, Any] | None:
    return _json_blob(raw)


def route_event(
    event: dict,
    nxt: dict | None,
    prior: dict | None,
    *,
    threshold: float = 0.55,
    judge: dict[str, Any] | None = None,
) -> tuple[dict[str, float], list[str], str]:
    scores = rule_scores(event, nxt, prior)
    reason = "rule: visibility/goal-directedness/lookahead"
    if judge and isinstance(judge.get("scores"), dict):
        mixed = {}
        for k, v in scores.items():
            jv = float(judge["scores"].get(k, v))
            mixed[k] = round(0.5 * v + 0.5 * jv, 3)
        scores = mixed
        reason = str(judge.get("reason") or reason)
        selected = [t for t in (judge.get("selected_types") or []) if scores.get(t, 0) >= threshold]
        if selected:
            return scores, selected, reason
    selected = [k for k, v in scores.items() if v >= threshold]
    return scores, selected, reason


def build_scene_candidates(
    clip: dict,
    *,
    events: list[dict] | None = None,
    intents: list[dict] | None = None,
    threshold: float = 0.55,
    judges: list[dict | None] | None = None,
) -> list[dict]:
    cuid = clip["cuid"]
    vuid = clip["vuid"]
    dur = float(clip["clip_duration"])
    uncertain_spans = clip.get("uncertain_intervals") or []
    evs = events if events is not None else events_from_narrations(
        clip.get("narration_records") or [], dur, cuid=cuid
    )
    evs = merge_events(evs)
    intents = intents or []
    scenes = []
    reject_counts: dict[str, int] = {}
    for i, ev in enumerate(evs):
        mid = 0.5 * (float(ev["start"]) + float(ev["end"]))
        if ev.get("uncertain") or overlaps_uncertain(mid, uncertain_spans):
            reject_counts["uncertain"] = reject_counts.get("uncertain", 0) + 1
            continue
        if ev.get("actor") != "C":
            reject_counts["not_camera"] = reject_counts.get("not_camera", 0) + 1
            continue
        nxt = evs[i + 1] if i + 1 < len(evs) else None
        prior = evs[i - 1] if i else None
        judge = judges[i] if judges and i < len(judges) else None
        scores, selected, reason = route_event(ev, nxt, prior, threshold=threshold, judge=judge)
        if not selected:
            reject_counts["low_score"] = reject_counts.get("low_score", 0) + 1
            scenes.append(
                SceneCandidate(
                    scene_id=f"{cuid}|scene|{i}|{int(ev['start'])}",
                    cuid=cuid,
                    vuid=vuid,
                    start=float(ev["start"]),
                    end=float(ev["end"]),
                    events=[SceneEvent.model_validate(ev)],
                    scores=scores,
                    selected_types=[],
                    reason=reason,
                    reject_reason="low_score",
                    evidence_intervals=[[float(ev["start"]), float(ev["end"])]],
                ).model_dump()
            )
            continue
        intent = None
        if intents:
            intent = intents[min(i, len(intents) - 1)]
        scenes.append(
            SceneCandidate(
                scene_id=f"{cuid}|scene|{i}|{int(ev['start'])}",
                cuid=cuid,
                vuid=vuid,
                start=float(ev["start"]),
                end=float(ev["end"]),
                events=[SceneEvent.model_validate(ev)],
                intent=Intent.model_validate(intent) if intent else None,
                scores=scores,
                selected_types=selected,
                reason=reason,
                evidence_intervals=[[float(ev["start"]), float(ev["end"])]],
            ).model_dump()
        )
    for sc in scenes:
        sc["schema_version"] = SCHEMA_VERSION
        sc["_reject_stats"] = reject_counts
    return scenes


def judge_scene(client: Any, complete: CompleteFn, scene: dict, rule: dict[str, float]) -> dict[str, Any] | None:
    raw = complete(
        client,
        SCENE_JUDGE.format(scene=json.dumps(scene, ensure_ascii=False)[:2500], rule_scores=json.dumps(rule)),
        max_tokens=250,
    )
    return parse_judge(raw)
