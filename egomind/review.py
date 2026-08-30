"""Append-only human review store."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from egomind.io import append_jsonl, read_jsonl
from egomind.schema import ReviewRecord

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "human_review.jsonl"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_review(
    record: dict[str, Any],
    path: Path | str | None = None,
) -> dict[str, Any]:
    rec = dict(record)
    rec.setdefault("review_id", uuid.uuid4().hex)
    rec.setdefault("updated_at", now_iso())
    rec.setdefault("reviewer", "anonymous")
    validated = ReviewRecord.model_validate(rec).model_dump()
    append_jsonl(path or DEFAULT_PATH, validated)
    return validated


def latest_reviews(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """qid -> latest review record."""
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path or DEFAULT_PATH):
        qid = row.get("qid")
        if qid:
            out[qid] = row
    return out


def reviews_for_cuid(cuid: str, path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    return {qid: rec for qid, rec in latest_reviews(path).items() if rec.get("cuid") == cuid}


def apply_edits(question: dict[str, Any], edits: dict[str, Any] | None) -> dict[str, Any]:
    if not edits:
        return dict(question)
    merged = dict(question)
    for key in (
        "question",
        "choices",
        "answer_index",
        "query_time",
        "ask_time",
        "earliest_answerable_time",
        "earliest_answerable",
        "evidence_intervals",
        "valid_response_intervals",
        "target_interval",
        "intent",
        "intervention",
        "acceptable_answers",
        "subtype",
    ):
        if key in edits and edits[key] is not None:
            merged[key] = edits[key]
    if "answer_index" in merged and merged.get("choices"):
        idx = int(merged["answer_index"])
        choices = list(merged["choices"])
        if 0 <= idx < len(choices):
            merged["answer"] = choices[idx]
    if "query_time" in merged:
        merged["ask_time"] = merged["query_time"]
    if "earliest_answerable_time" in merged:
        merged["earliest_answerable"] = merged["earliest_answerable_time"]
    return merged


def is_packable(review: dict[str, Any] | None, *, auto_ok: bool) -> bool:
    if not auto_ok or not review:
        return False
    if review.get("verdict") != "keep":
        return False
    if review.get("schema_ok") is False:
        return False
    return True
