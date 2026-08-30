#!/usr/bin/env python3
"""Generate D/E/P/C QA candidates from clips, scenes, and optional EgoToM trials."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egomind.config import load_data_config, qa_cfg
from egomind.io import read_jsonl, write_jsonl
from egomind.qc import mix_counts, near_dup_check, run_item_checks, sample_mix
from egomind.questions import questions_for_clip
from egomind.run_manifest import git_commit, write_run_manifest
from egomind.schema import SCHEMA_VERSION


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "data.yaml"))
    parser.add_argument("--clips", default=str(ROOT / "data" / "source_clips.jsonl"))
    parser.add_argument("--scenes", default=str(ROOT / "data" / "scene_candidates.jsonl"))
    parser.add_argument("--trials", default=str(ROOT / "data" / "synth_trials.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data" / "qa_candidates.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-mix", action="store_true")
    args = parser.parse_args()
    cfg = load_data_config(args.config)
    qcfg = qa_cfg(cfg)
    clips = read_jsonl(args.clips)
    if args.limit > 0:
        clips = clips[: args.limit]
    trials = {r["cuid"]: r for r in read_jsonl(args.trials) if r.get("ok")}
    scenes_by: dict[str, list] = {}
    for sc in read_jsonl(args.scenes):
        scenes_by.setdefault(sc["cuid"], []).append(sc)

    items = []
    commit = git_commit()
    for clip in clips:
        qs = questions_for_clip(clip, trials.get(clip["cuid"]), scenes_by.get(clip["cuid"]))
        for q in qs:
            q["schema_version"] = SCHEMA_VERSION
            q.setdefault(
                "provenance",
                {
                    "source": q.get("source"),
                    "prompt_version": SCHEMA_VERSION,
                    "git_commit": commit,
                },
            )
            qc = run_item_checks(q, float(clip["clip_duration"]))
            q["auto_ok"] = qc["auto_ok"]
            q["checks"] = qc["checks"]
            items.append(q)

    drop = near_dup_check(items)
    items = [it for i, it in enumerate(items) if i not in drop]
    auto = [it for it in items if it.get("auto_ok")]
    if not args.no_mix:
        auto = sample_mix(auto, qcfg["mix"], seed=int(cfg.get("seed") or 42))
    write_jsonl(args.out, auto)
    stats = {
        "n_clips": len(clips),
        "n_raw": len(items) + len(drop),
        "n_near_dup_dropped": len(drop),
        "n_auto_ok": sum(1 for it in items if it.get("auto_ok")),
        "n_written": len(auto),
        "by_type": mix_counts(auto),
        "output": args.out,
    }
    write_run_manifest("generate_qa_candidates", cfg, extra=stats)
    print(f"wrote {len(auto)} QA candidates -> {args.out}")
    print(stats["by_type"])


if __name__ == "__main__":
    main()
