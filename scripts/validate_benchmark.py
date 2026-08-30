#!/usr/bin/env python3
"""Validate a packed EgoMind benchmark against the 0.2 contract."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl
from egomind.qc import mix_counts, run_item_checks
from egomind.review import is_packable, latest_reviews
from egomind.schema import BenchmarkItem


def validate_item(item: dict) -> list[str]:
    errors = []
    try:
        BenchmarkItem.model_validate(
            {
                **item,
                "item_id": item.get("item_id") or item.get("qid"),
                "query_time": item.get("query_time", item.get("ask_time")),
                "earliest_answerable_time": item.get(
                    "earliest_answerable_time", item.get("earliest_answerable")
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"schema: {exc}")
    qc = run_item_checks(item, item.get("duration"))
    if not qc["auto_ok"]:
        failed = [k for k, v in qc["checks"].items() if not v["ok"]]
        errors.append(f"qc:{','.join(failed)}")
    q = float(item.get("query_time", item.get("ask_time", 0)))
    e = float(item.get("earliest_answerable_time", item.get("earliest_answerable", 0)))
    if q > e + 1e-6:
        errors.append("query_after_ready")
    if item.get("task_type") == "predictive" and item.get("target_interval"):
        if q >= float(item["target_interval"][0]) - 1e-6:
            errors.append("predictive_leak")
    if item.get("task_type") == "counterfactual" and not item.get("intervention"):
        errors.append("missing_intervention")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", default=str(ROOT / "data" / "streaming_benchmark.jsonl"))
    parser.add_argument("--reviews", default=str(ROOT / "data" / "human_review.jsonl"))
    parser.add_argument("--require-review", action="store_true")
    args = parser.parse_args()
    items = read_jsonl(args.bench)
    if not items:
        raise SystemExit(f"empty or missing {args.bench}")
    reviews = latest_reviews(args.reviews)
    n_err = 0
    for item in items:
        errs = validate_item(item)
        qid = item.get("qid") or item.get("item_id")
        if args.require_review and not is_packable(reviews.get(qid), auto_ok=True):
            errs.append("review_gate")
        if errs:
            n_err += 1
            print(f"{qid}: {errs}")
    print("by_type", mix_counts(items))
    print(f"{len(items) - n_err}/{len(items)} items valid")
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
