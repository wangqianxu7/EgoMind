# EgoMind

Streaming benchmark for first-person intent reasoning on Ego4D.

```text
select_source_clips.py
  -> mine_scene_candidates.py --vlm
  -> generate_qa_candidates.py
  -> review UI
  -> pack_streaming_benchmark.py --reviewed-only
```

```bash
export PYTHONPATH=.
# one-GPU Qwen3-VL labeler (port 8090)
bash scripts/serve_qwen3vl.sh
export EGOMIND_VLM_BASE_URL=http://127.0.0.1:8090/v1

python scripts/select_source_clips.py
python scripts/mine_scene_candidates.py --vlm --limit 50
# optional: --window-mode sliding  (8s slides; default is EyeWO narration windows)
python scripts/generate_qa_candidates.py --limit 50
python scripts/build_streams.py --clips data/source_clips.jsonl --limit 50
python -m uvicorn app.server:app --host 0.0.0.0 --port 7860
# after human review
python scripts/pack_streaming_benchmark.py --reviewed-only
python scripts/validate_benchmark.py --require-review
```

Labeler: `/mnt/data_oss/models/Qwen3-VL-32B-Instruct` on a single GPU (`GPU=0` by default; set `GPU=1` if device 0 is busy). Config lives in `configs/data.yaml` under `vlm:`.

Review UI: `http://127.0.0.1:7860`.
