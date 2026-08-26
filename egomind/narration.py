from __future__ import annotations

import re
from dataclasses import dataclass

NARRATION_RE = re.compile(
    r"^\s*(\d+)m:(\d+)s\s*\|\s*(.*\S)\s*$"
)


@dataclass
class Narration:
    t_sec: float
    text: str
    raw: str


def parse_narrations(block: str) -> list[Narration]:
    items: list[Narration] = []
    for line in str(block or "").splitlines():
        m = NARRATION_RE.match(line)
        if not m:
            continue
        minutes, seconds, text = m.groups()
        items.append(
            Narration(
                t_sec=int(minutes) * 60 + int(seconds),
                text=text.strip(),
                raw=line.strip(),
            )
        )
    return items


def narrations_in_window(
    items: list[Narration],
    t_start: float,
    t_end: float,
) -> list[Narration]:
    return [n for n in items if t_start - 1e-6 <= n.t_sec <= t_end + 1e-6]


def tokenize(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "are", "was",
        "were", "will", "most", "likely", "onto", "into", "then", "them",
        "they", "his", "her", "its", "can", "not", "but", "all", "any",
        "does", "did", "has", "have", "been", "being", "than", "then",
        "what", "when", "where", "who", "how", "why",
    }
    return {
        t
        for t in re.findall(r"[A-Za-z0-9']+", text.lower())
        if len(t) > 2 and t not in stop
    }
