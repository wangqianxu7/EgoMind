from __future__ import annotations

from typing import Any, Sequence


def choice_list(row: dict[str, Any], prefix: str) -> list[str]:
    letters = "abcd"
    choices = []
    for letter in letters:
        key = f"{prefix}_choice_{letter}"
        if key in row and str(row[key]).strip() and str(row[key]).strip().lower() != "nan":
            choices.append(str(row[key]).strip())
    return choices


def unique_answer_index(gt: str, choices: Sequence[str]) -> int | None:
    gt_n = str(gt).strip()
    matches = [i for i, c in enumerate(choices) if str(c).strip() == gt_n]
    if len(matches) != 1:
        return None
    return matches[0]


def mcq_block(
    question: str,
    choices: Sequence[str],
    answer_index: int,
    **extra: Any,
) -> dict[str, Any]:
    block = {
        "question": question,
        "choices": list(choices),
        "answer_index": answer_index,
        "answer": choices[answer_index],
    }
    block.update(extra)
    return block
