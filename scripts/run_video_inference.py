#!/usr/bin/env python3
"""Qwen2.5-VL-7B inference: prefix-polling WAIT/COMMIT + query-moment D/E/P/C."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.config import load_model_config
from egomind.frames import sample_frames
from egomind.io import append_jsonl, existing_keys, read_jsonl
from egomind.parse import choice_index, extract_json, format_choices, letter_for
from egomind.vlm import Qwen25VL

STREAMING_SYS = (ROOT / "prompts" / "streaming_goal.txt").read_text(encoding="utf-8").strip()
GROUPED_SYS = (ROOT / "prompts" / "grouped_qa.txt").read_text(encoding="utf-8").strip()
FI_SYS = (ROOT / "prompts" / "forward_inverse.txt").read_text(encoding="utf-8").strip()


def build_jobs(limit: int | None, prefixes_filter: set[str] | None, tasks: set[str]) -> list[dict]:
    samples = {s["cuid"]: s for s in read_jsonl(ROOT / "data" / "selected_samples.jsonl")}
    qas = {r["cuid"]: r for r in read_jsonl(ROOT / "data" / "grouped_qa_draft.jsonl")}
    manifests = read_jsonl(ROOT / "data" / "prefix_manifest.jsonl")
    if limit:
        manifests = manifests[:limit]
    jobs = []
    for man in manifests:
        cuid = man["cuid"]
        sample = samples[cuid]
        qa = qas[cuid]
        if "streaming_goal" in tasks:
            for spec in man["prefixes"]:
                if prefixes_filter and spec["name"] not in prefixes_filter:
                    continue
                jobs.append(
                    {
                        "cache_key": f"{cuid}|streaming_goal|{spec['name']}",
                        "task": "streaming_goal",
                        "cuid": cuid,
                        "video_path": spec["path"],
                        "rel_end": spec["rel_end"],
                        "prefix_name": spec["name"],
                        "system": STREAMING_SYS,
                        "user": (
                            f"{sample['goal_question']}\n{format_choices(sample['goal_choices'])}\n\n"
                            "Respond with one compact JSON object on a single line. Do not add extra text."
                        ),
                        "n_choices": len(sample["goal_choices"]),
                        "gold_index": sample["goal_answer_index"],
                    }
                )
        if "grouped_qa" in tasks:
            items = [
                ("descriptive", qa["descriptive"], man["context_standard"]),
                ("explanatory_goal", qa["explanatory_goal"], man["context_standard"]),
                ("explanatory_belief", qa["explanatory_belief"], man["context_standard"]),
                ("predictive_standard", qa["predictive"], man["context_standard"]),
                ("predictive_strict", qa["predictive"], man["context_strict"]),
                ("counterfactual", qa["counterfactual"], man["context_standard"]),
            ]
            for name, block, video in items:
                jobs.append(
                    {
                        "cache_key": f"{cuid}|grouped_qa|{name}",
                        "task": "grouped_qa",
                        "subtask": name,
                        "cuid": cuid,
                        "video_path": video,
                        "system": GROUPED_SYS,
                        "user": f"{block['question']}\n{format_choices(block['choices'])}\n\nRespond with one compact JSON object on a single line. Do not add extra text.",
                        "n_choices": len(block["choices"]),
                        "gold_index": block["answer_index"],
                    }
                )
        if "forward_inverse" in tasks:
            jobs.append(
                {
                    "cache_key": f"{cuid}|forward_inverse|standard",
                    "task": "forward_inverse",
                    "cuid": cuid,
                    "video_path": man["context_standard"],
                    "system": FI_SYS,
                    "user": (
                        f"Goal options:\n{format_choices(qa['explanatory_goal']['choices'])}\n\n"
                        f"Belief options:\n{format_choices(qa['explanatory_belief']['choices'])}\n\n"
                        f"Action options:\n{format_choices(qa['predictive']['choices'])}\n\n"
                        f"Intervened belief: {qa['counterfactual']['intervened_belief']}\n\n"
                        "Respond with one compact JSON object on a single line. Do not add extra text."
                    ),
                    "n_choices": None,
                    "gold_index": None,
                    "qa": {
                        "goal": qa["explanatory_goal"],
                        "belief": qa["explanatory_belief"],
                        "action": qa["predictive"],
                        "counterfactual": qa["counterfactual"],
                    },
                }
            )
    return jobs


def tokens_for_job(job: dict, mcfg: dict) -> int:
    vm = mcfg["video_model"]
    if job.get("task") == "forward_inverse":
        return int(vm.get("max_new_tokens_forward_inverse", 256))
    return int(vm["max_new_tokens"])


def acquire_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w")
    try:
        import fcntl

        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise SystemExit(f"another inference process holds {path}: {exc}") from exc
    fh.write(str(Path("/proc/self").resolve()) + "\n")
    fh.flush()
    return fh


def run_job(model: Qwen25VL, job: dict, max_frames: int, max_new_tokens: int) -> dict:
    t0 = time.time()
    frames = sample_frames(job["video_path"], max_frames=max_frames)
    raw = model.generate(
        frames, job["user"], system=job["system"], max_new_tokens=max_new_tokens
    )
    parsed = extract_json(raw)
    idx = choice_index(parsed, job["n_choices"]) if job.get("n_choices") else None
    decision = None
    if parsed:
        decision = parsed.get("decision")
        if isinstance(decision, str):
            decision = decision.strip().upper()
    rec = {
        "cache_key": job["cache_key"],
        "task": job["task"],
        "subtask": job.get("subtask"),
        "cuid": job["cuid"],
        "prefix_name": job.get("prefix_name"),
        "rel_end": job.get("rel_end"),
        "video_path": job["video_path"],
        "n_frames": len(frames),
        "raw": raw,
        "parsed": parsed,
        "decision": decision,
        "pred_index": idx,
        "pred_letter": letter_for(idx) if idx is not None else None,
        "gold_index": job.get("gold_index"),
        "correct": (idx == job["gold_index"]) if job.get("gold_index") is not None and idx is not None else None,
        "parse_ok": parsed is not None,
        "latency_sec": round(time.time() - t0, 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "Qwen2.5-VL-7B-Instruct",
    }
    if decision == "WAIT":
        rec["pred_index"] = None
        rec["pred_letter"] = None
        rec["correct"] = False if job.get("gold_index") is not None else None
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--prefixes", default=None, help="comma-separated prefix names")
    parser.add_argument(
        "--tasks",
        default="streaming_goal,grouped_qa,forward_inverse",
    )
    parser.add_argument("--out", default=str(ROOT / "results" / "predictions" / "qwen25vl7b.jsonl"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    lock = acquire_lock(ROOT / "results" / "predictions" / ".inference.lock")
    mcfg = load_model_config()
    prefixes_filter = set(args.prefixes.split(",")) if args.prefixes else None
    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    jobs = build_jobs(args.limit, prefixes_filter, tasks)
    out = Path(args.out)
    done = existing_keys(out, require_parse_ok=True)
    pending = [j for j in jobs if j["cache_key"] not in done]
    print(f"jobs={len(jobs)} pending={len(pending)} cached={len(jobs) - len(pending)}")
    if not pending:
        lock.close()
        return

    model = Qwen25VL(
        model_path=mcfg["video_model"]["path"],
        max_new_tokens=int(mcfg["video_model"]["max_new_tokens"]),
        temperature=float(mcfg["video_model"]["temperature"]),
        device=args.device,
    )
    max_frames = int(mcfg["video_model"]["max_frames"])
    ok = fail = 0
    for i, job in enumerate(pending, 1):
        ntok = tokens_for_job(job, mcfg)
        try:
            rec = run_job(model, job, max_frames=max_frames, max_new_tokens=ntok)
            rec["error"] = None
            ok += 1
        except Exception as exc:  # noqa: BLE001
            rec = {
                "cache_key": job["cache_key"],
                "task": job["task"],
                "cuid": job["cuid"],
                "error": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": "Qwen2.5-VL-7B-Instruct",
            }
            fail += 1
        append_jsonl(out, rec)
        status = "ERR" if rec.get("error") else ("OK" if rec.get("parse_ok") else "PARSE")
        print(
            f"[{i}/{len(pending)}] {status} {job['cache_key']} "
            f"pred={rec.get('pred_letter')} gold={rec.get('gold_index')} "
            f"dec={rec.get('decision')} t={rec.get('latency_sec')}",
            flush=True,
        )
    print(f"done ok={ok} fail={fail} -> {out}")
    lock.close()


if __name__ == "__main__":
    main()
