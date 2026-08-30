# EgoMind status

Current path (2026-08-30):

1. `select_source_clips.py` → 5–20 min full Ego4D streams. Uncertain narrations become local spans.
2. `serve_qwen3vl.sh` → Qwen3-VL-32B-Instruct on **one GPU**, port 8090.
3. `mine_scene_candidates.py --vlm` → EyeWO-style short narration windows, 2 FPS / ≤8 frames, event/intent timeline + Scene Router.
4. `generate_qa_candidates.py` → D/E/P/C with split time fields and QC.
5. Review UI (editable QA/times) → append-only `human_review.jsonl`.
6. `pack_streaming_benchmark.py --reviewed-only` + `validate_benchmark.py`.

Removed: EgoToM `#summary` 5 min windows, CVPR template leftovers, remote 122B as the default labeler.
