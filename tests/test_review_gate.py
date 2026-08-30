#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.review import apply_edits, is_packable, latest_reviews
from egomind.io import append_jsonl


def test_is_packable_requires_keep_and_auto() -> None:
    assert not is_packable(None, auto_ok=True)
    assert not is_packable({"verdict": "drop"}, auto_ok=True)
    assert not is_packable({"verdict": "revise"}, auto_ok=True)
    assert not is_packable({"verdict": "keep"}, auto_ok=False)
    assert not is_packable({"verdict": "keep", "schema_ok": False}, auto_ok=True)
    assert is_packable({"verdict": "keep"}, auto_ok=True)


def test_apply_edits_updates_aliases() -> None:
    q = {
        "question": "old",
        "choices": ["a", "b"],
        "answer_index": 0,
        "answer": "a",
        "query_time": 10.0,
        "ask_time": 10.0,
    }
    merged = apply_edits(q, {"question": "new", "query_time": 12.0, "answer_index": 1, "choices": ["a", "b"]})
    assert merged["question"] == "new"
    assert merged["ask_time"] == 12.0
    assert merged["answer"] == "b"


def test_latest_review_wins(tmp_path: Path | None = None) -> None:
    path = (tmp_path or ROOT / "data") / "test_reviews.jsonl"
    if path.exists():
        path.unlink()
    append_jsonl(path, {"review_id": "1", "cuid": "c", "qid": "q1", "verdict": "drop", "updated_at": "1"})
    append_jsonl(path, {"review_id": "2", "cuid": "c", "qid": "q1", "verdict": "keep", "updated_at": "2"})
    latest = latest_reviews(path)
    assert latest["q1"]["verdict"] == "keep"
    path.unlink(missing_ok=True)


if __name__ == "__main__":
    test_is_packable_requires_keep_and_auto()
    test_apply_edits_updates_aliases()
    test_latest_review_wins()
    print("test_review_gate OK")
