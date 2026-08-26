#!/usr/bin/env python3
"""Keep the last valid record per cache_key; drop parse failures so they can be rerun."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/egomind")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        default=str(ROOT / "results" / "predictions" / "qwen25vl7b.jsonl"),
    )
    parser.add_argument("--keep-parse-fail", action="store_true")
    args = parser.parse_args()
    path = Path(args.path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.bak_{stamp}{path.suffix}")
    shutil.copy2(path, backup)

    last: dict[str, dict] = {}
    n_raw = n_bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_raw += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            if not isinstance(row, dict) or not row.get("cache_key"):
                n_bad += 1
                continue
            last[row["cache_key"]] = row

    kept = []
    n_parse_drop = 0
    for key in sorted(last):
        row = last[key]
        if not args.keep_parse_fail and not row.get("parse_ok"):
            n_parse_drop += 1
            continue
        kept.append(row)

    with open(path, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"backup: {backup}")
    print(f"raw_lines={n_raw} json_bad={n_bad} unique={len(last)}")
    print(f"dropped_parse_fail={n_parse_drop} kept={len(kept)} -> {path}")


if __name__ == "__main__":
    main()
