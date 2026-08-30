"""Review UI for the EgoMind construction pipeline."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from egomind.config import load_data_config
from egomind.io import append_jsonl, read_jsonl
from egomind.qc import run_item_checks
from egomind.questions import questions_for_clip, select_events
from egomind.review import append_review, apply_edits, latest_reviews, now_iso
from egomind.video import crop_segment, video_cfg

APP_DIR = ROOT / "app"
STATIC_DIR = APP_DIR / "static"
VIDEO_DIR = ROOT / "data" / "videos"
CLIPS_PATH = Path(os.environ.get("EGOMIND_CLIPS", ROOT / "data" / "source_clips.jsonl"))
TRIALS_PATH = Path(os.environ.get("EGOMIND_TRIALS", ROOT / "data" / "synth_trials.jsonl"))
QA_PATH = Path(os.environ.get("EGOMIND_QA", ROOT / "data" / "qa_candidates.jsonl"))
SCENES_PATH = Path(os.environ.get("EGOMIND_SCENES", ROOT / "data" / "scene_candidates.jsonl"))
BENCH_PATH = ROOT / "data" / "streaming_benchmark.jsonl"
REVIEW_PATH = ROOT / "data" / "human_review.jsonl"
LEGACY_REVIEW = ROOT / "data" / "human_review.json"

app = FastAPI(title="EgoMind Review")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_lock = threading.Lock()
_clips: list[dict[str, Any]] = []
_by_id: dict[str, dict[str, Any]] = {}
_jobs: dict[str, dict[str, Any]] = {}
_qcache: dict[str, tuple[str, list]] = {}


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _trials() -> dict[str, dict]:
    return {r["cuid"]: r for r in read_jsonl(TRIALS_PATH) if r.get("cuid")}


def _scenes() -> dict[str, list]:
    out: dict[str, list] = {}
    for row in read_jsonl(SCENES_PATH):
        out.setdefault(row["cuid"], []).append(row)
    return out


def _qa_by_cuid() -> dict[str, list]:
    out: dict[str, list] = {}
    for row in read_jsonl(QA_PATH):
        out.setdefault(row["cuid"], []).append(row)
    return out


def _legacy_items(cuid: str) -> dict[str, Any]:
    blob = _load_json(LEGACY_REVIEW, {})
    rec = blob.get(cuid) or {}
    items = rec.get("items") if isinstance(rec, dict) else {}
    return items if isinstance(items, dict) else {}


def _reviews_for(cuid: str) -> dict[str, dict]:
    items = {qid: rec for qid, rec in latest_reviews(REVIEW_PATH).items() if rec.get("cuid") == cuid}
    if items:
        return items
    return _legacy_items(cuid)


def _stream_path(cuid: str) -> Path:
    cfg = video_cfg(load_data_config())
    return VIDEO_DIR / cuid / cfg["stream_filename"]


def _clip_questions(cuid: str, trial: dict | None, scenes: list | None = None) -> list[dict]:
    stored = _qa_by_cuid().get(cuid)
    if stored:
        return [dict(q) for q in stored]
    raw = _by_id[cuid]
    sig = ""
    if trial and trial.get("ok"):
        sig = f"{trial.get('transition_rel_sec')}|{trial.get('gt_goal')}"
    if scenes:
        sig += f"|{len(scenes)}"
    cached = _qcache.get(cuid)
    if cached and cached[0] == sig:
        return cached[1]
    qs = questions_for_clip(raw, trial if trial and trial.get("ok") else None, scenes)
    _qcache[cuid] = (sig, qs)
    return qs


def _q_stats(cuid: str, trial: dict | None, items: dict, scenes: list | None = None) -> tuple[int, int]:
    qs = _clip_questions(cuid, trial, scenes)
    done = sum(1 for q in qs if (items.get(q.get("qid") or q.get("item_id")) or {}).get("verdict"))
    return len(qs), done


def _light(clip: dict) -> dict:
    return {
        "cuid": clip["cuid"],
        "vuid": clip["vuid"],
        "stream_mode": clip.get("stream_mode", "full_video"),
        "pass_name": clip["pass_name"],
        "summary_index": clip["summary_index"],
        "clip_start_time": clip["clip_start_time"],
        "clip_end_time": clip["clip_end_time"],
        "clip_duration": round(float(clip["clip_duration"]), 2),
        "n_narrations": clip["n_narrations"],
        "camera_ratio": round(float(clip["camera_ratio"]), 3),
        "summary_text": clip.get("summary_text") or "",
        "has_video": bool(clip.get("has_video") and clip.get("source_video")),
        "n_uncertain": clip.get("n_uncertain", 0),
    }


def load_clips() -> None:
    global _clips, _by_id
    rows = read_jsonl(CLIPS_PATH)
    _clips = [_light(r) for r in rows]
    _by_id = {r["cuid"]: r for r in rows}


@app.on_event("startup")
def startup() -> None:
    load_clips()


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/meta")
def meta():
    trials = _trials()
    reviews = latest_reviews(REVIEW_PATH)
    encoded = sum(1 for c in _clips if _stream_path(c["cuid"]).exists())
    n_q_reviewed = sum(1 for rec in reviews.values() if rec.get("verdict"))
    return {
        "n_clips": len(_clips),
        "n_synth": sum(1 for c in _clips if c["cuid"] in trials and trials[c["cuid"]].get("ok")),
        "n_qa": sum(len(v) for v in _qa_by_cuid().values()),
        "n_scenes": sum(len(v) for v in _scenes().values()),
        "n_reviewed": n_q_reviewed,
        "n_encoded": encoded,
    }


@app.get("/api/clips")
def list_clips(q: str = "", filter: str = "all", offset: int = 0, limit: int = 40):
    qn = q.strip().lower()
    trials = _trials()
    scenes = _scenes()
    rows = []
    for c in _clips:
        if qn and qn not in c["cuid"].lower() and qn not in c["summary_text"].lower():
            continue
        cuid = c["cuid"]
        trial = trials.get(cuid)
        items = _reviews_for(cuid)
        rec = {
            **c,
            "synthesized": bool(trial and trial.get("ok")),
            "auto_ok": bool(trial and trial.get("auto_ok")),
            "encoded": _stream_path(cuid).exists(),
            "gt_goal": (trial or {}).get("gt_goal"),
            "n_scenes": len(scenes.get(cuid) or []),
        }
        if filter == "unreviewed":
            n_q, n_done = _q_stats(cuid, trial, items, scenes.get(cuid))
            rec["n_q"] = n_q
            rec["n_q_reviewed"] = n_done
            if n_q == 0 or n_done >= n_q:
                continue
        if filter == "synthesized" and not rec["synthesized"]:
            continue
        if filter == "encoded" and not rec["encoded"]:
            continue
        rows.append(rec)
    page = rows[offset : offset + limit]
    for rec in page:
        if "n_q" not in rec:
            items = _reviews_for(rec["cuid"])
            rec["n_q"], rec["n_q_reviewed"] = _q_stats(
                rec["cuid"], trials.get(rec["cuid"]), items, scenes.get(rec["cuid"])
            )
    return {"total": len(rows), "items": page}


@app.get("/api/clip/{cuid}")
def clip_detail(cuid: str):
    cuid = unquote(cuid)
    raw = _by_id.get(cuid)
    if not raw:
        raise HTTPException(404, "unknown clip")
    trial = _trials().get(cuid)
    scenes = _scenes().get(cuid) or []
    records = raw.get("narration_records") or []
    events = select_events(records, float(raw["clip_duration"]))
    questions = [dict(q) for q in _clip_questions(cuid, trial, scenes)]
    items = _reviews_for(cuid)
    for q in questions:
        qid = q.get("qid") or q.get("item_id")
        rev = items.get(qid) or {}
        q["review"] = rev
        if rev.get("after"):
            q.update(apply_edits(q, rev["after"]))
            q["review"] = rev
    job = _jobs.get(cuid, {})
    return {
        "clip": {
            **_light(raw),
            "source_video": raw.get("source_video"),
            "narrations": raw.get("narration_records") or [],
            "uncertain_intervals": raw.get("uncertain_intervals") or [],
        },
        "trial": trial,
        "events": events,
        "scenes": scenes,
        "questions": questions,
        "review": {"items": items},
        "encoded": _stream_path(cuid).exists(),
        "job": job,
    }


def _encode_job(cuid: str) -> None:
    raw = _by_id[cuid]
    cfg = load_data_config()
    vcfg = video_cfg(cfg)
    dst = _stream_path(cuid)
    with _lock:
        _jobs[cuid] = {"kind": "encode", "status": "running", "error": None}
    try:
        crop_segment(
            cfg["paths"]["ffmpeg"],
            Path(raw["source_video"]),
            dst,
            start=float(raw["clip_start_time"]),
            duration=float(raw["clip_duration"]) - float(vcfg["end_epsilon_sec"]),
            height=int(vcfg["height"]),
            crf=int(vcfg["crf"]),
            preset=str(vcfg["preset"]),
            fps=float(vcfg["stream_fps"]),
        )
        with _lock:
            _jobs[cuid] = {"kind": "encode", "status": "done", "error": None}
    except Exception as exc:  # noqa: BLE001
        with _lock:
            _jobs[cuid] = {"kind": "encode", "status": "error", "error": str(exc)[-500:]}


@app.post("/api/clip/{cuid}/encode")
def encode_clip(cuid: str):
    cuid = unquote(cuid)
    raw = _by_id.get(cuid)
    if not raw:
        raise HTTPException(404, "unknown clip")
    if not raw.get("source_video") or not Path(raw["source_video"]).exists():
        raise HTTPException(400, "source video missing")
    if _stream_path(cuid).exists():
        return {"status": "done"}
    with _lock:
        cur = _jobs.get(cuid)
        if cur and cur.get("status") == "running":
            return {"status": "running"}
    threading.Thread(target=_encode_job, args=(cuid,), daemon=True).start()
    return {"status": "running"}


def _synth_job(cuid: str) -> None:
    with _lock:
        _jobs[cuid] = {"kind": "synth", "status": "running", "error": None}
    try:
        from synthesize_egotom_qa import synthesize_one
        from egomind.llm_client import pick_client

        client = pick_client()
        rec = synthesize_one(client, _by_id[cuid])
        append_jsonl(TRIALS_PATH, rec)
        _qcache.pop(cuid, None)
        with _lock:
            _jobs[cuid] = {
                "kind": "synth",
                "status": "done" if rec.get("ok") else "error",
                "error": None if rec.get("ok") else rec.get("stage"),
            }
    except Exception as exc:  # noqa: BLE001
        with _lock:
            _jobs[cuid] = {"kind": "synth", "status": "error", "error": str(exc)[-500:]}


@app.post("/api/clip/{cuid}/synthesize")
def synthesize_clip(cuid: str):
    cuid = unquote(cuid)
    if cuid not in _by_id:
        raise HTTPException(404, "unknown clip")
    trial = _trials().get(cuid)
    if trial and trial.get("ok"):
        return {"status": "done"}
    with _lock:
        cur = _jobs.get(cuid)
        if cur and cur.get("status") == "running":
            return {"status": "running"}
    threading.Thread(target=_synth_job, args=(cuid,), daemon=True).start()
    return {"status": "running"}


class ReviewIn(BaseModel):
    qid: str
    verdict: str = Field(pattern="^(keep|drop|revise|ambiguous)$")
    notes: str = ""
    reviewer: str = "anonymous"
    edits: dict[str, Any] | None = None


@app.post("/api/clip/{cuid}/review")
def save_review(cuid: str, body: ReviewIn):
    cuid = unquote(cuid)
    if cuid not in _by_id:
        raise HTTPException(404, "unknown clip")
    known = {q.get("qid") or q.get("item_id") for q in _clip_questions(cuid, _trials().get(cuid), _scenes().get(cuid))}
    if body.qid not in known:
        raise HTTPException(400, "unknown question")
    original = next(q for q in _clip_questions(cuid, _trials().get(cuid), _scenes().get(cuid)) if (q.get("qid") or q.get("item_id")) == body.qid)
    after = apply_edits(original, body.edits) if body.edits else None
    schema_ok = None
    if after is not None:
        qc = run_item_checks(after, float(_by_id[cuid]["clip_duration"]))
        schema_ok = qc["auto_ok"]
        after["auto_ok"] = qc["auto_ok"]
        after["checks"] = qc["checks"]
    rec = append_review(
        {
            "cuid": cuid,
            "qid": body.qid,
            "verdict": body.verdict,
            "reviewer": body.reviewer or "anonymous",
            "notes": body.notes,
            "before": {
                "question": original.get("question"),
                "choices": original.get("choices"),
                "answer_index": original.get("answer_index"),
                "query_time": original.get("query_time", original.get("ask_time")),
                "earliest_answerable_time": original.get(
                    "earliest_answerable_time", original.get("earliest_answerable")
                ),
                "evidence_intervals": original.get("evidence_intervals"),
                "valid_response_intervals": original.get("valid_response_intervals"),
                "target_interval": original.get("target_interval"),
            },
            "after": after,
            "updated_at": now_iso(),
            "schema_ok": schema_ok,
        },
        REVIEW_PATH,
    )
    return {"ok": True, "review": rec}


@app.get("/media/raw/{cuid}")
def media_raw(cuid: str):
    cuid = unquote(cuid)
    raw = _by_id.get(cuid)
    if not raw:
        raise HTTPException(404, "unknown clip")
    src = Path(raw.get("source_video") or "")
    if not src.exists():
        raise HTTPException(404, "source video missing")
    return FileResponse(src, media_type="video/mp4")


@app.get("/media/{cuid}")
def media(cuid: str):
    cuid = unquote(cuid)
    if cuid not in _by_id:
        raise HTTPException(404, "unknown clip")
    path = _stream_path(cuid)
    if not path.exists():
        raise HTTPException(404, "stream not encoded yet")
    return FileResponse(path, media_type="video/mp4")
