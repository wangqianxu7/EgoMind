# EgoMind

Streaming video benchmark on Ego4D.

- **Pipeline (how the stream is built / scored):** Eyes Wide Open / ESTP — 2 FPS full clips, `ask_time`, relevant intervals, WAIT/COMMIT.
- **QA synthesis (how labels are made):** EgoToM paper §3, not the released CSV. `#summary` 5-min clips → GPT-style narration analysis → ToM-template distractors → automatic filters. Generator model here: Qwen3.5-122B.
- **Question types:** EgoTaskQA Descriptive / Explanatory / Predictive / Counterfactual.

## Commands

```bash
export PYTHONPATH=.
python tests/test_egotom_synth.py
python scripts/select_source_clips.py
# synthesis needs QWEN122B_API_KEY and QWEN122B_BASE_URL
python scripts/synthesize_egotom_qa.py --limit 16
python scripts/pack_streaming_benchmark.py
```

Edit `configs/data.yaml` for local Ego4D / ffmpeg paths.
Do not start the :7860 review UI unless asked.
