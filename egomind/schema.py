from __future__ import annotations

from typing import Any, Sequence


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
