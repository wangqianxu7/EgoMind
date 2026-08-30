#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pydantic import ValidationError

from egomind.schema import SCHEMA_VERSION, BenchmarkItem


def _base(**kwargs):
    rec = {
        "schema_version": SCHEMA_VERSION,
        "item_id": "demo|explanatory|goal|140",
        "cuid": "demo~pass~full",
        "vuid": "demo",
        "task_type": "explanatory",
        "subtype": "goal",
        "question": "What is C's goal?",
        "choices": ["prepare food", "repair a lamp", "wrap a gift"],
        "answer_index": 0,
        "query_time": 120.0,
        "earliest_answerable_time": 126.0,
        "evidence_intervals": [[80.0, 92.0], [118.0, 126.0]],
        "valid_response_intervals": [[126.0, 132.0]],
        "duration": 300.0,
    }
    rec.update(kwargs)
    return rec


def test_valid_item() -> None:
    item = BenchmarkItem.model_validate(_base())
    assert item.answer == "prepare food"
    assert item.schema_version == SCHEMA_VERSION
    assert item.query_time <= item.earliest_answerable_time


def test_query_after_ready_rejected() -> None:
    try:
        BenchmarkItem.model_validate(_base(query_time=130.0, earliest_answerable_time=126.0))
    except ValidationError:
        return
    raise AssertionError("expected query_time > ready to fail")


def test_predictive_must_precede_target() -> None:
    try:
        BenchmarkItem.model_validate(
            _base(
                task_type="predictive",
                subtype="atomic",
                query_time=140.0,
                earliest_answerable_time=140.0,
                target_interval=[138.0, 145.0],
            )
        )
    except ValidationError:
        return
    raise AssertionError("expected future leakage to fail")


def test_counterfactual_needs_intervention() -> None:
    try:
        BenchmarkItem.model_validate(_base(task_type="counterfactual", subtype="belief_do"))
    except ValidationError:
        return
    raise AssertionError("expected missing intervention to fail")
    BenchmarkItem.model_validate(
        _base(
            task_type="counterfactual",
            subtype="belief_do",
            intervention={
                "original_state": "milk is in the fridge",
                "intervention": "milk is missing",
                "updated_intent": "find a substitute",
                "replanned_action": "C looks for a substitute",
            },
        )
    )


if __name__ == "__main__":
    test_valid_item()
    test_query_after_ready_rejected()
    test_predictive_must_precede_target()
    test_counterfactual_needs_intervention()
    print("test_benchmark_schema OK")
