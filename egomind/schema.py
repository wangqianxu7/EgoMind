"""Pydantic data contract for EgoMind 0.2."""

from __future__ import annotations

from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "egomind-0.2"
TASK_TYPES = ("descriptive", "explanatory", "predictive", "counterfactual")
VERDICTS = ("keep", "revise", "drop", "ambiguous")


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


class Interval(BaseModel):
    model_config = ConfigDict(extra="ignore")

    start: float
    end: float

    @model_validator(mode="after")
    def _ordered(self) -> Interval:
        if self.end < self.start:
            raise ValueError(f"interval end {self.end} < start {self.start}")
        return self

    def as_list(self) -> list[float]:
        return [round(self.start, 3), round(self.end, 3)]


def as_interval_lists(rows: Sequence[Sequence[float]] | None) -> list[list[float]]:
    out = []
    for row in rows or []:
        if len(row) < 2:
            continue
        out.append(Interval(start=float(row[0]), end=float(row[1])).as_list())
    return out


class Intent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    goal: str | None = None
    subgoal: str | None = None
    immediate_intent: str | None = None
    belief: str | None = None
    source: Literal["observed", "derived", "generated"] = "generated"
    evidence_intervals: list[list[float]] = Field(default_factory=list)


class Intervention(BaseModel):
    model_config = ConfigDict(extra="ignore")

    original_state: str
    intervention: str
    updated_intent: str
    replanned_action: str
    judge_ok: bool | None = None
    judge_reason: str | None = None


class Provenance(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scene_model: str | None = None
    generator_model: str | None = None
    judge_model: str | None = None
    prompt_version: str = "egomind-0.2"
    source: str = "unknown"
    git_commit: str | None = None


class BenchmarkItem(BaseModel):
    """Canonical QA / benchmark record."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = SCHEMA_VERSION
    item_id: str
    cuid: str
    vuid: str
    task_type: Literal["descriptive", "explanatory", "predictive", "counterfactual"]
    subtype: str
    question: str
    choices: list[str]
    answer_index: int
    answer: str | None = None
    acceptable_answers: list[str] = Field(default_factory=list)
    query_time: float
    earliest_answerable_time: float
    evidence_intervals: list[list[float]] = Field(default_factory=list)
    valid_response_intervals: list[list[float]] = Field(default_factory=list)
    target_interval: list[float] | None = None
    intent: Intent | None = None
    intervention: Intervention | None = None
    provenance: Provenance = Field(default_factory=Provenance)
    duration: float | None = None
    auto_ok: bool = False
    draft: bool = True
    prediction_scale: str | None = None
    ambiguous: bool = False
    checks: dict[str, Any] = Field(default_factory=dict)

    @field_validator("choices")
    @classmethod
    def _choices(cls, v: list[str]) -> list[str]:
        if len(v) < 2:
            raise ValueError("need at least two choices")
        return v

    @model_validator(mode="after")
    def _times_and_answer(self) -> BenchmarkItem:
        if not (0 <= self.answer_index < len(self.choices)):
            raise ValueError("answer_index out of range")
        if self.answer is None:
            self.answer = self.choices[self.answer_index]
        if self.query_time - 1e-6 > self.earliest_answerable_time:
            raise ValueError("query_time must be <= earliest_answerable_time")
        if self.task_type == "predictive" and self.target_interval:
            if self.query_time >= float(self.target_interval[0]) - 1e-6:
                raise ValueError("predictive query_time must precede target_interval.start")
        if self.task_type == "counterfactual" and self.intervention is None:
            raise ValueError("counterfactual items need an intervention block")
        return self


class SceneEvent(BaseModel):
    model_config = ConfigDict(extra="allow")

    event_id: str
    start: float
    end: float
    actor: str = "C"
    action: str
    objects: list[str] = Field(default_factory=list)
    state_before: str | None = None
    state_after: str | None = None
    spatial: str | None = None
    visibility: float = 0.5
    uncertain: bool = False
    source: str = "narration"


class SceneCandidate(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str = SCHEMA_VERSION
    scene_id: str
    cuid: str
    vuid: str
    start: float
    end: float
    events: list[SceneEvent] = Field(default_factory=list)
    intent: Intent | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    selected_types: list[str] = Field(default_factory=list)
    reason: str = ""
    reject_reason: str | None = None
    uncertain: bool = False
    evidence_intervals: list[list[float]] = Field(default_factory=list)


class ReviewRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    review_id: str
    cuid: str
    qid: str
    verdict: Literal["keep", "revise", "drop", "ambiguous"]
    reviewer: str = "anonymous"
    notes: str = ""
    before: dict[str, Any] = Field(default_factory=dict)
    after: dict[str, Any] | None = None
    updated_at: str
    schema_ok: bool | None = None
