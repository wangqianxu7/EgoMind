# EgoMind status

Current path (2026-08-27, Route B):

1. `scripts/select_source_clips.py` → `data/source_clips.jsonl`  
   **Default:** full Ego4D mp4 in **5–20 min**, one stream per `(vuid, narration_pass)` (`~full` cuid).  
   Legacy: `--mode summary` for EgoToM `#summary` windows.
2. `scripts/synthesize_egotom_qa.py` → `data/synth_trials.jsonl`
3. `scripts/pack_streaming_benchmark.py` → event-triggered D/E/P/C
4. `scripts/build_streams.py` → 2 FPS encode from stream start (usually t=0)
5. Review UI on port 7860: per-question review + timeline

Config: `configs/data.yaml` → `stream.min_duration_sec` / `max_duration_sec`.
