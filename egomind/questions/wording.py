"""Ground question stems and answers in the visible action, not a fixed template."""

from __future__ import annotations

import math
import re

from egomind.questions.common import distractors, strip_tag

_C = re.compile(r"^(?:#C\s+)?C\s+", re.I)
_VERBISH = {
    "picks",
    "puts",
    "takes",
    "opens",
    "closes",
    "holds",
    "cuts",
    "drops",
    "moves",
    "turns",
    "inserts",
    "wears",
    "walks",
    "looks",
    "hits",
    "pulls",
    "pushes",
    "lifts",
    "grabs",
    "places",
    "sets",
    "guides",
    "aligns",
    "trims",
    "saws",
    "pours",
    "adds",
    "stirs",
    "carries",
    "reaches",
    "positions",
    "removes",
    "dips",
    "rubs",
    "draws",
    "sews",
    "passes",
}


def bare(text: str) -> str:
    s = strip_tag(text or "").strip(" .")
    s = _C.sub("", s).strip()
    if s:
        s = s[0].lower() + s[1:]
    return s


_SKIP_OBJ = _VERBISH | {
    "his",
    "her",
    "its",
    "their",
    "this",
    "that",
    "one",
    "hand",
    "hands",
    "body",
    "right",
    "left",
    "beneath",
    "towards",
    "toward",
    "under",
    "over",
    "another",
    "other",
}


def short_obj(event: dict, max_words: int = 3) -> str | None:
    for raw in event.get("objects") or []:
        obj = str(raw).strip()
        if not obj or obj.lower() in {"c", "the object", "object"}:
            continue
        if obj.lower() in _SKIP_OBJ:
            continue
        if obj.lower() in {"table", "saw", "machine", "ground", "wall", "floor", "area"}:
            continue
        return " ".join(obj.split()[:max_words])
    text = event.get("text") or event.get("action") or ""
    skip = _SKIP_OBJ | {"with", "from", "into", "onto", "the", "and", "table", "saw", "machine", "ground"}
    toks = [w for w in re.findall(r"[a-zA-Z]{3,}", bare(text)) if w.lower() not in skip]
    for w in toks:
        return w.lower()
    return None


_TRAIL = {"the", "a", "an", "with", "from", "to", "into", "onto", "on", "of", "and", "his", "her", "at", "for", "over", "under"}


def clip_words(text: str, n: int) -> str:
    w = (text or "").split()
    if len(w) > n:
        w = w[:n]
    while len(w) > 3 and w[-1].lower().rstrip(".,;:") in _TRAIL:
        w.pop()
    return " ".join(w)


def similar_distractors(answer: str, pool: list[str], r, k: int = 3) -> list[str] | None:
    n = max(3, len(answer.split()))
    lo = max(2, math.ceil(n / 1.6))
    hi = max(n, math.floor(n * 1.6))
    ans_l = answer.strip().lower()
    ranked = []
    rest = []
    for p in pool:
        if not p or p.strip().lower() == ans_l:
            continue
        m = len(p.split())
        if m < 2:
            continue
        rest.append(p)
        if lo <= m <= hi:
            ranked.append(p)
    picked = distractors(answer, ranked, r, k=k)
    if picked:
        return picked
    rest.sort(key=lambda p: abs(len(p.split()) - n))
    return distractors(answer, rest[: max(k + 3, 8)], r, k=k)


def _verb_family(event: dict) -> str:
    tokens = bare(event.get("text") or event.get("action") or "").split()
    if not tokens:
        return "other"
    lead = tokens[0].lower()
    if lead.startswith(("cut", "trim", "slice")):
        return "cut"
    if lead.startswith(("pick", "take", "lift", "grab", "remove")):
        return "pick"
    if lead.startswith(("drop", "put", "place", "set", "insert", "align", "position")):
        return "place"
    if lead.startswith(("hold", "press", "guide", "push", "pull", "dip", "reach")):
        return "hold"
    if lead.startswith(("pour", "add", "fill")):
        return "place"
    if lead.startswith(("open", "close", "wear")):
        return "access"
    return "other"


def d_question(event: dict, r) -> str:
    obj = short_obj(event)
    family = _verb_family(event)
    spatial = (event.get("spatial") or "").strip()
    stems: list[str] = []
    if family == "pick":
        stems.append("What is in C's hands right now?")
        if obj:
            stems.append(f"How is C picking up the {obj}?")
    elif family == "cut":
        stems.append("What is C cutting, and with what?")
        if obj:
            stems.append(f"What is happening to the {obj} on the saw?")
    elif family == "place":
        if obj:
            stems.append(f"Where does the {obj} go?")
            stems.append(f"What is C doing with the {obj}?")
        else:
            stems.append("Where is C putting this down?")
    elif family == "hold":
        if obj:
            stems.append(f"How is C holding the {obj}?")
        else:
            stems.append("What is C doing with both hands?")
    elif family == "access":
        if obj:
            stems.append(f"What is C doing with the {obj}?")
    if obj and f"What is C doing with the {obj}?" not in stems:
        stems.append(f"What is C doing with the {obj}?")
    if spatial:
        stems.append("Looking at this part of the workspace, which action is underway?")
    if not stems:
        stems.append("Which of these matches what C's hands are doing?")
    return stems[r.randrange(len(stems))]


def p_question(current: dict, nxt: dict, r) -> str:
    now = clip_words(bare(current.get("text") or current.get("action") or ""), 8)
    obj = short_obj(nxt) or short_obj(current)
    family = _verb_family(current)
    stems: list[str] = []
    if now:
        stems.append(f"After C {now}, what comes next?")
    if family == "pick" and obj:
        stems.append(f"C has the {obj}. What is the next step?")
    elif family == "cut" and obj:
        stems.append(f"Once this cut on the {obj} finishes, what does C do?")
    elif family == "place" and obj:
        stems.append(f"After setting the {obj} down, what follows?")
    elif obj:
        stems.append(f"C is still working with the {obj}. What happens next?")
    if not stems:
        stems.append("What is C's next move from here?")
    return stems[r.randrange(len(stems))]


def _purpose_from_event(event: dict) -> str | None:
    action = bare(event.get("text") or event.get("action") or "")
    obj = short_obj(event)
    after = clip_words((event.get("state_after") or "").strip(), 5)
    family = _verb_family(event)
    if obj:
        if family == "cut":
            return f"to cut the {obj} to size"
        if family == "pick":
            return f"to get the {obj} ready to use"
        if family == "place":
            return f"to get ready for the next step"
        if family == "hold":
            return f"to keep the {obj} steady"
        if family == "access":
            return f"to use or put away the {obj}"
        return f"to keep going with the {obj}"
    if after and not after.lower().startswith("c wants"):
        return f"to have {after}"
    if action:
        return f"to follow through on {clip_words(action, 5)}"
    return None


def e_question(event: dict) -> str:
    act = clip_words(bare(event.get("text") or event.get("action") or ""), 10)
    obj = short_obj(event)
    family = _verb_family(event)
    if family == "cut" and obj:
        return f"C is cutting the {obj}. What is that in service of?"
    if family == "pick" and obj:
        return f"Why pick up the {obj} at this point?"
    if family == "place" and obj:
        return f"Why put the {obj} there?"
    if act:
        return f"C {act}. What is C trying to get done?"
    return "What is C trying to get done with this action?"


def e_answers(event: dict, other_events: list[dict]) -> tuple[str, list[str]] | None:
    gt = _purpose_from_event(event)
    if not gt:
        return None
    alts = []
    for ev in other_events:
        if ev is event:
            continue
        if (ev.get("action") or ev.get("text")) == (event.get("action") or event.get("text")):
            continue
        p = _purpose_from_event(ev)
        if p and p.lower() != gt.lower() and p not in alts:
            alts.append(p)
        if len(alts) >= 3:
            break
    fallback = [
        "to pack the tools and stop",
        "to walk away from the workstation",
        "to check the area for damage",
    ]
    for f in fallback:
        if f.lower() != gt.lower() and f not in alts:
            alts.append(f)
    alts = alts[:2]
    if len(alts) < 2:
        return None
    return gt, alts


def c_question(event: dict) -> tuple[str, str, list[str]] | None:
    """Return (question, gt_replan, distractors)."""
    obj = short_obj(event) or "tool"
    family = _verb_family(event)
    before = (event.get("state_before") or "").strip()
    tokens = bare(event.get("text") or event.get("action") or "").split()
    lead = tokens[0].lower() if tokens else ""
    if lead.startswith(("pour", "add", "fill")):
        q = f"If the {obj} spilled or ran out, what would C do?"
        gt = f"C gets more {obj} and continues"
        alts = [
            f"C keeps going as if the {obj} is fine",
            "C walks away from this step",
            "C waits without changing the plan",
        ]
    elif family == "cut":
        q = f"If the saw jammed on the {obj}, what would C do?"
        gt = f"C stops and checks the saw blade"
        alts = [
            f"C keeps forcing the {obj} through",
            "C walks off and leaves the cut",
            f"C stacks the {obj} and just waits",
        ]
    elif family == "pick":
        q = f"If the {obj} were stuck and would not lift, what would C do?"
        gt = f"C tries a smaller {obj} instead"
        alts = [
            f"C keeps yanking on the same {obj}",
            "C walks away from this step",
            "C waits without changing the plan",
        ]
    elif family == "place":
        q = f"If the {obj} would not sit in place, what would C do?"
        gt = f"C adjusts or swaps the {obj}"
        alts = [
            f"C forces the {obj} in anyway",
            "C drops this step and walks off",
            "C waits without changing the plan",
        ]
    elif before:
        q = f"Suppose {clip_words(before, 7)} were not the case. What would C do?"
        gt = f"C looks for another {obj} instead"
        alts = [
            f"C continues as if the {obj} is fine",
            "C leaves this workstation entirely",
            "C waits without changing the plan",
        ]
    else:
        q = f"If this {obj} were unusable, what would C do instead?"
        gt = f"C looks for another {obj} instead"
        alts = [
            f"C keeps using the same {obj}",
            "C leaves this workstation entirely",
            "C waits without changing the plan",
        ]
    alts = [a for a in alts if a.lower() != gt.lower()][:3]
    if len(alts) < 3:
        return None
    return q, gt, alts
