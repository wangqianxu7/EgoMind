"""Automatic quality checks before a question enters review."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from egomind.schema import TASK_TYPES, BenchmarkItem

_WORD = re.compile(r"[A-Za-z0-9']+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text or "")


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_words(a.lower())), set(_words(b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _in_range(t: float, duration: float) -> bool:
    return -1e-6 <= t <= duration + 1e-6


def _intervals_ok(rows: list[list[float]] | None, duration: float) -> bool:
    for row in rows or []:
        if len(row) < 2 or row[1] < row[0]:
            return False
        if not (_in_range(row[0], duration) and _in_range(row[1], duration)):
            return False
    return True


def schema_check(item: dict[str, Any]) -> tuple[bool, str]:
    try:
        payload = dict(item)
        payload.setdefault("item_id", item.get("qid") or item.get("item_id"))
        payload.setdefault("query_time", item.get("ask_time", 0.0))
        payload.setdefault("earliest_answerable_time", item.get("earliest_answerable", payload["query_time"]))
        BenchmarkItem.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        return False, f"schema:{exc}"
    return True, "ok"


def uniqueness_check(item: dict[str, Any]) -> tuple[bool, str]:
    choices = [c.strip().lower() for c in item.get("choices") or []]
    if len(choices) != len(set(choices)):
        return False, "duplicate_choices"
    acceptable = item.get("acceptable_answers") or []
    if item.get("ambiguous") and not acceptable:
        return False, "ambiguous_without_acceptables"
    if not item.get("ambiguous") and len(set(choices)) < 2:
        return False, "not_unique"
    return True, "ok"


def length_style_check(item: dict[str, Any], ratio: float = 1.6) -> tuple[bool, str]:
    lengths = [len(_words(c)) for c in item.get("choices") or []]
    if not lengths or min(lengths) <= 0:
        return False, "empty_choice"
    if max(lengths) > ratio * max(1, min(lengths)):
        return False, "length_mismatch"
    return True, "ok"


def future_leakage_check(item: dict[str, Any]) -> tuple[bool, str]:
    if item.get("task_type") != "predictive":
        return True, "ok"
    target = item.get("target_interval")
    query = float(item.get("query_time", item.get("ask_time", 0.0)))
    if target:
        if query >= float(target[0]) - 1e-6:
            return False, "query_after_target"
    tgt = item.get("target_time")
    if tgt is not None and query >= float(tgt) - 1e-6:
        return False, "query_after_target_time"
    return True, "ok"


def single_frame_check(item: dict[str, Any]) -> tuple[bool, str]:
    """Descriptive items should be licensed by a short local window."""
    if item.get("task_type") != "descriptive":
        return True, "ok"
    ev = item.get("evidence_intervals") or []
    if not ev:
        return False, "no_local_evidence"
    span = max(b - a for a, b in ev)
    if span > 20.0:
        return False, "evidence_too_wide"
    return True, "ok"


def time_range_check(item: dict[str, Any], duration: float | None = None) -> tuple[bool, str]:
    dur = float(duration if duration is not None else item.get("duration") or 0.0)
    if dur <= 0:
        return False, "missing_duration"
    q = float(item.get("query_time", item.get("ask_time", -1)))
    e = float(item.get("earliest_answerable_time", item.get("earliest_answerable", -1)))
    if q > e + 1e-6:
        return False, "query_after_ready"
    if not (_in_range(q, dur) and _in_range(e, dur)):
        return False, "time_out_of_range"
    if not _intervals_ok(item.get("evidence_intervals"), dur):
        return False, "bad_evidence"
    if not _intervals_ok(item.get("valid_response_intervals") or item.get("relevant_intervals"), dur):
        return False, "bad_valid_window"
    if item.get("target_interval") and not _intervals_ok([item["target_interval"]], dur):
        return False, "bad_target"
    return True, "ok"


def near_dup_check(items: list[dict[str, Any]], thresh: float = 0.9) -> set[int]:
    drop: set[int] = set()
    for i in range(len(items)):
        if i in drop:
            continue
        for j in range(i + 1, len(items)):
            if items[i].get("cuid") != items[j].get("cuid"):
                continue
            if _jaccard(items[i].get("question", ""), items[j].get("question", "")) < 0.85:
                continue
            if items[i].get("task_type") != items[j].get("task_type"):
                continue
            if _jaccard(items[i].get("answer", ""), items[j].get("answer", "")) >= thresh:
                drop.add(j)
    return drop


def text_only_blind_check(item: dict[str, Any]) -> tuple[bool, str]:
    """Flag items already known to be answerable without the video."""
    if item.get("task_type") == "descriptive":
        return True, "ok"
    if item.get("blind_answerable"):
        return False, "blind_answerable"
    question = (item.get("question") or "").lower()
    answer = (item.get("answer") or "").lower()
    if answer and answer in question and len(answer.split()) >= 3:
        return False, "answer_leaked_in_question"
    return True, "ok"


def run_item_checks(item: dict[str, Any], duration: float | None = None) -> dict[str, Any]:
    checks = {
        "schema": schema_check(item),
        "unique": uniqueness_check(item),
        "length": length_style_check(item),
        "time": time_range_check(item, duration),
        "single_frame": single_frame_check(item),
        "future_leak": future_leakage_check(item),
        "text_blind": text_only_blind_check(item),
    }
    ok = all(v[0] for v in checks.values())
    return {
        "auto_ok": ok,
        "checks": {k: {"ok": v[0], "reason": v[1]} for k, v in checks.items()},
    }


def sample_mix(
    items: list[dict[str, Any]],
    mix: dict[str, float],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Down-sample toward the target D/E/P/C mix without dropping a type entirely."""
    by: dict[str, list[dict]] = {t: [] for t in TASK_TYPES}
    for it in items:
        by.setdefault(it["task_type"], []).append(it)
    n = len(items)
    if n == 0:
        return []
    targets = {t: max(1, int(round(n * mix.get(t, 0.0)))) for t in TASK_TYPES if by.get(t)}
    # If a type has fewer than target, keep all.
    kept = []
    for t, bucket in by.items():
        k = min(len(bucket), targets.get(t, len(bucket)))
        kept.extend(bucket[:k])
    return kept


def mix_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(i.get("task_type") for i in items))
