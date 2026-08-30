# EgoMind

Streaming benchmark for first-person intent reasoning on Ego4D.

Current construction path (Route B / EyeWO-style):

1. Select **whole** local Ego4D mp4s with duration **5–20 min** and EgoToM-style narration density (per pass).
2. Synthesize Goal / Belief / Action with EgoToM Stage 1–2 on the **full-stream** narrations.
3. Pack event-triggered D / E / P / C as EyeWO streams (2 FPS from t=0, `ask_time`, relevant intervals, WAIT/COMMIT).

```bash
export PYTHONPATH=.
python tests/test_egotom_synth.py
python tests/test_full_video_streams.py
python scripts/select_source_clips.py          # default --mode full_video
# needs QWEN122B_API_KEY and QWEN122B_BASE_URL
python scripts/synthesize_egotom_qa.py --limit 16
python scripts/pack_streaming_benchmark.py
python scripts/build_streams.py --limit 16
python -m uvicorn app.server:app --host 0.0.0.0 --port 7860
```

Legacy `#summary` 5 min windows: `python scripts/select_source_clips.py --mode summary`

Review UI: open `http://127.0.0.1:7860` after port-forwarding 7860.

Edit `configs/data.yaml` for local Ego4D paths and `[min,max]` stream duration.
