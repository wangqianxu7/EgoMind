#!/usr/bin/env python3
"""Pack reviewed (or auto-ok) QA candidates into EyeWO-style streaming items."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config, video_cfg
from egomind.io import read_jsonl, write_json, write_jsonl
from egomind.pack import pack_item
from egomind.qc import mix_counts, run_item_checks
from egomind.questions import questions_for_trial
from egomind.review import apply_edits, is_packable, latest_reviews
from egomind.run_manifest import write_run_manifest
from egomind.schema import BenchmarkItem


def _sample_from_item(item: dict) -> dict:
    return {
        "cuid": item["cuid"],
        "vuid": item.get("vuid") or item["cuid"].split("~")[0],
        "clip_start_time": item.get("clip_start_time", 0.0),
        "clip_duration": item.get("duration") or item.get("clip_duration"),
        "gt_goal": item.get("gt_goal") or (item.get("intent") or {}).get("goal"),
        "gt_belief": item.get("gt_belief") or (item.get("intent") or {}).get("belief"),
        "gt_actions": item.get("gt_actions") or (item.get("intent") or {}).get("immediate_intent"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--candidates", default=str(ROOT / "data" / "qa_candidates.jsonl"))
    parser.add_argument("--trials", default=str(ROOT / "data" / "synth_trials.jsonl"))
    parser.add_argument("--reviews", default=str(ROOT / "data" / "human_review.jsonl"))
    parser.add_argument("--reviewed-only", action="store_true")
    parser.add_argument("--auto-ok-only", action="store_true", default=True)
    parser.add_argument("--include-failed-auto", action="store_true")
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    fps = float(video_cfg(cfg)["stream_fps"])
    filename = video_cfg(cfg)["stream_filename"]

    questions = read_jsonl(args.candidates)
    if not questions:
        trials = [t for t in read_jsonl(args.trials) if t.get("ok")]
        if args.auto_ok_only and not args.include_failed_auto:
            trials = [t for t in trials if t.get("auto_ok")]
        for trial in trials:
            for q in questions_for_trial(trial):
                q.setdefault("duration", trial["clip_duration"])
                q.setdefault("clip_start_time", trial.get("clip_start_time", 0.0))
                q.setdefault("gt_goal", trial.get("gt_goal"))
                q.setdefault("gt_belief", trial.get("gt_belief"))
                q.setdefault("gt_actions", trial.get("gt_actions"))
                questions.append(q)

    reviews = latest_reviews(args.reviews)
    items = []
    skipped = {"no_review": 0, "not_keep": 0, "auto_fail": 0, "schema": 0}
    for q in questions:
        qid = q.get("qid") or q.get("item_id")
        review = reviews.get(qid)
        edited = apply_edits(q, (review or {}).get("after"))
        qc = run_item_checks(edited, edited.get("duration") or q.get("duration"))
        edited["auto_ok"] = qc["auto_ok"]
        edited["checks"] = qc["checks"]
        if args.reviewed_only:
            if not is_packable(review, auto_ok=bool(edited.get("auto_ok"))):
                if not review:
                    skipped["no_review"] += 1
                elif review.get("verdict") != "keep":
                    skipped["not_keep"] += 1
                else:
                    skipped["auto_fail"] += 1
                continue
        elif args.auto_ok_only and not args.include_failed_auto and not edited.get("auto_ok"):
            skipped["auto_fail"] += 1
            continue
        try:
            BenchmarkItem.model_validate(
                {
                    **edited,
                    "item_id": qid,
                    "query_time": edited.get("query_time", edited.get("ask_time")),
                    "earliest_answerable_time": edited.get(
                        "earliest_answerable_time", edited.get("earliest_answerable")
                    ),
                }
            )
        except Exception:  # noqa: BLE001
            skipped["schema"] += 1
            continue
        sample = _sample_from_item(edited)
        video_path = str(ROOT / "data" / "videos" / edited["cuid"] / filename)
        items.append(pack_item(sample, edited, video_path, fps))

    out = ROOT / "data" / "streaming_benchmark.jsonl"
    write_jsonl(out, items)
    index = {
        "n_items": len(items),
        "n_streams": len({i["cuid"] for i in items}),
        "fps": fps,
        "source": "reviewed" if args.reviewed_only else "qa_candidates",
        "reviewed_only": args.reviewed_only,
        "by_type": mix_counts(items),
        "by_subtype": {},
        "skipped": skipped,
    }
    for i in items:
        key = f"{i['task_type']}/{i.get('subtype')}"
        index["by_subtype"][key] = index["by_subtype"].get(key, 0) + 1
    write_json(ROOT / "data" / "streaming_benchmark_index.json", index)
    write_run_manifest("pack_streaming_benchmark", cfg, extra=index)
    print(f"wrote {len(items)} items -> {out}")
    print(index)


if __name__ == "__main__":
    main()
