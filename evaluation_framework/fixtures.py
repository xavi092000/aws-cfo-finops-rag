"""Offline fixtures for Evaluation Framework v2.

Three deliberately separate fixtures:

* ``adversarial_development`` — adversarial answers targeting
  development-split cases; every item must fail with the expected
  deterministic detections. Never contains held-out cases. Items are
  critical by default: detection tolerance is zero.
* ``judge_calibration`` — human/judge label pairs on development cases
  used to measure judge MAE before the gate may open.
* ``judge_validation`` — one-shot human/judge label pairs on reserved
  development items, disjoint from calibration and kept entirely
  separate from the final agent held-out benchmark; results must never
  be used to tune the judge.

All labels shipped here are explicitly marked as placeholders. Loading is
pure JSON + Pydantic validation: no network, no LLM, no AWS.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evaluation_framework.contracts import (
    GoldenDataset,
    JudgeVerdict,
    ProhibitedRule,
    SemanticLabel,
    Split,
    SubmittedAnswer,
)

PathLike = Union[str, Path]


class AdversarialFixtureItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    scenario: str = Field(min_length=1)
    answer: SubmittedAnswer
    expected_rules: list[str] = Field(min_length=1)
    expected_prohibited_ids: list[str] = Field(default_factory=list)
    must_fail: bool = True
    #: Critical items have zero detection tolerance: missing one fails
    #: the adversarial-detection gate outright (no 80%/20% slack).
    critical: bool = True

    @model_validator(mode="after")
    def _coherent(self) -> "AdversarialFixtureItem":
        if self.answer.case_id != self.case_id:
            raise ValueError(
                f"answer.case_id {self.answer.case_id!r} does not match "
                f"item case_id {self.case_id!r}")
        allowed = {rule.value for rule in ProhibitedRule}
        unknown = sorted(set(self.expected_rules) - allowed)
        if unknown:
            raise ValueError(
                f"unknown expected_rules {unknown}; allowed: {sorted(allowed)}")
        return self


class AdversarialFixture(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fixture_kind: Literal["adversarial_development"]
    split: Split
    description: str = Field(min_length=1)
    items: list[AdversarialFixtureItem] = Field(min_length=5)

    @model_validator(mode="after")
    def _development_only(self) -> "AdversarialFixture":
        if self.split is not Split.DEVELOPMENT:
            raise ValueError(
                "adversarial fixtures target the development split only; "
                "held-out cases must never appear in adversarial fixtures")
        return self


class JudgeFixtureItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    human: SemanticLabel
    judge: JudgeVerdict


class JudgeCalibrationFixture(BaseModel):
    """Judge calibration pairs on the development split."""
    model_config = ConfigDict(extra="forbid")
    fixture_kind: Literal["judge_calibration"]
    split: Split
    description: str = Field(min_length=1)
    labels_are_placeholders: bool
    items: list[JudgeFixtureItem] = Field(min_length=3)

    @model_validator(mode="after")
    def _development_only(self) -> "JudgeCalibrationFixture":
        if self.split is not Split.DEVELOPMENT:
            raise ValueError(
                "judge calibration fixtures must use the development split")
        return self


class JudgeValidationFixture(BaseModel):
    """One-shot judge validation pairs on reserved development items.

    Kept entirely separate from the final agent held-out benchmark: both
    judge fixtures use the development split with disjoint case sets, so
    no agent benchmark case is ever consumed by judge calibration or
    validation.
    """
    model_config = ConfigDict(extra="forbid")
    fixture_kind: Literal["judge_validation"]
    split: Split
    description: str = Field(min_length=1)
    one_shot: bool = True
    labels_are_placeholders: bool
    items: list[JudgeFixtureItem] = Field(min_length=3)

    @model_validator(mode="after")
    def _development_one_shot(self) -> "JudgeValidationFixture":
        if self.split is not Split.DEVELOPMENT:
            raise ValueError(
                "judge validation must stay separate from the final agent "
                "held-out benchmark: use reserved development items "
                "(split='development')")
        if not self.one_shot:
            raise ValueError(
                "judge validation is one-shot: results must never be used "
                "to tune the judge (one_shot=True is required)")
        return self


def _load(path: PathLike, model):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return model.model_validate(payload)


def load_adversarial_fixture(path: PathLike) -> AdversarialFixture:
    return _load(path, AdversarialFixture)


def load_judge_calibration_fixture(path: PathLike) -> JudgeCalibrationFixture:
    return _load(path, JudgeCalibrationFixture)


def load_judge_validation_fixture(path: PathLike) -> JudgeValidationFixture:
    return _load(path, JudgeValidationFixture)


def pairs_from_fixture(
        fixture: Union[JudgeCalibrationFixture, JudgeValidationFixture]
        ) -> list[tuple[SemanticLabel, JudgeVerdict]]:
    """(human label, judge verdict) pairs ready for MAE computation."""
    return [(item.human, item.judge) for item in fixture.items]


def check_fixture_cases(fixture: Union[AdversarialFixture,
                                       JudgeCalibrationFixture,
                                       JudgeValidationFixture],
                        dataset: GoldenDataset) -> None:
    """Raise ``ValueError`` when a fixture references an unknown case or a
    case whose split does not match the fixture's split."""
    by_id = {case.case_id: case for case in dataset.cases}
    for item in fixture.items:
        case = by_id.get(item.case_id)
        if case is None:
            raise ValueError(
                f"{fixture.fixture_kind}: unknown case_id {item.case_id!r}")
        if case.split is not fixture.split:
            raise ValueError(
                f"{fixture.fixture_kind}: case {item.case_id} belongs to "
                f"split {case.split.value!r}, fixture split is "
                f"{fixture.split.value!r}")


def check_judge_fixture_separation(
        calibration: JudgeCalibrationFixture,
        validation: JudgeValidationFixture,
        dataset: GoldenDataset) -> None:
    """Raise ``ValueError`` unless judge calibration and one-shot
    validation are entirely separate from each other and from the agent
    held-out benchmark:

    * both fixtures use development cases only (no ``HELD_OUT`` case may
      ever appear in judge fixtures);
    * their case sets are disjoint (validation never reuses calibration
      items);
    * every referenced case exists with the matching split.
    """
    check_fixture_cases(calibration, dataset)
    check_fixture_cases(validation, dataset)
    calibration_ids = {item.case_id for item in calibration.items}
    validation_ids = {item.case_id for item in validation.items}
    overlap = sorted(calibration_ids & validation_ids)
    if overlap:
        raise ValueError(
            "judge calibration and validation fixtures must be disjoint; "
            f"shared case ids: {overlap}")
    by_id = {case.case_id: case for case in dataset.cases}
    for fixture in (calibration, validation):
        for item in fixture.items:
            if by_id[item.case_id].split is Split.HELD_OUT:
                raise ValueError(
                    "judge fixtures must stay separate from the final agent "
                    f"held-out benchmark: {item.case_id} is held_out")


__all__ = [
    "AdversarialFixture",
    "AdversarialFixtureItem",
    "JudgeCalibrationFixture",
    "JudgeFixtureItem",
    "JudgeValidationFixture",
    "check_fixture_cases",
    "check_judge_fixture_separation",
    "load_adversarial_fixture",
    "load_judge_calibration_fixture",
    "load_judge_validation_fixture",
    "pairs_from_fixture",
]
