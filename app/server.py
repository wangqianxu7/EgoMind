#!/usr/bin/env python3
"""Review UI for the EyeWO-style streaming benchmark."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path("/root/egomind")
sys.path.insert(0, str(ROOT))

from egomind.io import read_jsonl, write_json  # noqa: E402

APP_DIR = ROOT / "app"
STATIC_DIR = APP_DIR / "static"
VIDEO_DIR = ROOT / "data" / "videos"
HUMAN_PATH = ROOT / "data" / "human_annotations.json"
PRED_PATH = ROOT / "results" / "predictions" / "qwen25vl7b.jsonl"
BENCH_PATH = ROOT / "data" / "streaming_benchmark.jsonl"

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TYPE_ORDER = [
    "descriptive",
    "explanatory",
    "predictive",
    "counterfactual",
]

app = FastAPI(title="EgoMind Streaming Benchmark")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def media_url(cuid: str, filename: str) -> str:
    return f"/media?cuid={quote(cuid)}&file={quote(filename)}"


def choice_letter(idx) -> str | None:
    if idx is None:
        return None
    try:
        i = int(idx)
    except (TypeError, ValueError):
        return None
    if 0 <= i < len(LETTERS):
        return LETTERS[i]
    return None


def _index() -> dict:
    samples = {s["cuid"]: s for s in read_jsonl(ROOT / "data" / "selected_samples.jsonl")}
    items: dict[str, list] = {}
    if BENCH_PATH.exists():
        for row in read_jsonl(BENCH_PATH):
            items.setdefault(row["cuid"], []).append(row)
    preds: dict[str, dict] = {}
    if PRED_PATH.exists():
        for row in read_jsonl(PRED_PATH):
            if row.get("cache_key"):
                preds[row["cache_key"]] = row
    human = _load_json(HUMAN_PATH, {})
    return {"samples": samples, "items": items, "preds": preds, "human": human}


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/samples")
def list_samples():
    db = _index()
    rows = []
    for i, (cuid, s) in enumerate(db["samples"].items(), 1):
        qs = db["items"].get(cuid, [])
        stream = VIDEO_DIR / cuid / "stream_2fps.mp4"
        rows.append(
            {
                "index": i,
                "cuid": cuid,
                "vuid": s["vuid"],
                "short": s["vuid"][:8],
                "gt_goal": s["gt_goal"],
                "in_paper_subset": s.get("in_paper_subset", False),
                "clip_duration": s["clip_duration"],
                "n_questions": len(qs),
                "has_stream": stream.exists(),
            }
        )
    return {"samples": rows}


@app.get("/api/sample")
def get_sample(cuid: str):
    db = _index()
    if cuid not in db["samples"]:
        raise HTTPException(404, "unknown cuid")
    s = db["samples"][cuid]
    human = db["human"].get(cuid, {})
    questions = []
    for item in db["items"].get(cuid, []):
        pred = db["preds"].get(f"{cuid}|streaming_goal|{item['subtype']}", {})
        questions.append(
            {
                "qid": item["item_id"],
                "task_type": item["task_type"],
                "subtype": item["subtype"],
                "cognitive_model": item["cognitive_model"],
                "research_question": item["research_question"],
                "ask_time": item["ask_time"],
                "earliest_answerable": item["earliest_answerable"],
                "relevant_intervals": item["relevant_intervals"],
                "question": item["question"],
                "choices": item["choices"],
                "gold_index": item["answer_index"],
                "gold_letter": choice_letter(item["answer_index"]),
                "draft": item.get("draft", False),
                "source": item.get("source"),
                "model": {
                    "decision": pred.get("decision"),
                    "pred_letter": pred.get("pred_letter"),
                    "correct": pred.get("correct"),
                },
            }
        )
    questions.sort(key=lambda q: (TYPE_ORDER.index(q["task_type"]) if q["task_type"] in TYPE_ORDER else 9, q["ask_time"]))
    stream_name = "stream_2fps.mp4"
    has_stream = (VIDEO_DIR / cuid / stream_name).exists()
    video = media_url(cuid, stream_name if has_stream else "context_standard.mp4")
    return {
        "cuid": cuid,
        "vuid": s["vuid"],
        "short": s["vuid"][:8],
        "in_paper_subset": s.get("in_paper_subset", False),
        "gt_goal": s["gt_goal"],
        "gt_belief": s["gt_belief"],
        "gt_actions": s["gt_actions"],
        "query_time": s["query_time"],
        "clip_start_time": s["clip_start_time"],
        "duration": s["clip_duration"],
        "protocol": "eyewo_full_clip" if has_stream else "legacy_last30sec",
        "video": video,
        "has_stream": has_stream,
        "questions": questions,
        "human_notes": human.get("notes", ""),
        "human_saved_at": human.get("saved_at"),
    }


class AnnotateIn(BaseModel):
    cuid: str
    notes: str = ""
    prefix_labels: list[dict] = Field(default_factory=list)


@app.post("/api/annotate")
def save_annotate(body: AnnotateIn):
    db = _index()
    if body.cuid not in db["samples"]:
        raise HTTPException(404, "unknown cuid")
    human = _load_json(HUMAN_PATH, {})
    rec = human.get(body.cuid, {})
    rec.update(
        {
            "cuid": body.cuid,
            "notes": body.notes,
            "prefix_labels": body.prefix_labels,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    human[body.cuid] = rec
    write_json(HUMAN_PATH, human)
    return {"ok": True, "saved_at": rec["saved_at"]}


@app.get("/media")
def media(cuid: str, file: str):
    if "/" in file or "\\" in file or file.startswith("."):
        raise HTTPException(400, "bad file")
    path = VIDEO_DIR / cuid / file
    if not path.exists():
        raise HTTPException(404, "video not found")
    return FileResponse(path, media_type="video/mp4")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
