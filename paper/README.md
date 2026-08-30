# EgoMind paper

CVPR-style draft in `main.tex`. Compile from this directory:

```bash
latexmk -pdf main.tex
```

The paper describes the current Route B pipeline: 5–20 min Ego4D streams, VLM scene discovery, independent D/E/P/C timing, and WAIT/COMMIT on valid-response intervals.
