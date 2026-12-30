"""Optional LLM-as-a-Judge support for Evaluation Framework v2.

The judge is **disabled by default** and only consulted when its
settings are both ``enabled`` and ``calibrated``. Human rubric labels
always take precedence over judge output.

Calibration and validation are computed offline from fixture pairs
(human label vs. judge verdict). Passing requires **all** of:

* non-placeholder (real human) labels — placeholder labels shipped with
  the fixtures never constitute calibration, however low the MAE;
* a minimum number of labeled pairs (``MIN_CALIBRATION_ITEMS`` /
  ``MIN_VALIDATION_ITEMS``);
* every dimension's MAE within the threshold — a good *overall* MAE
  alone is not sufficient.

Calibration (development split) and one-shot validation (reserved
development items) are kept entirely separate from the final agent
held-out benchmark: ``validate_judge`` refuses a held-out split. No
model is ever called from this module.
"""
from __future__ import annotations

from evaluation_framework.contracts import (
    CalibrationReport,
    JudgeSettings,
    JudgeValidationReport,
    JudgeVerdict,
    SemanticLabel,
    SemanticScores,
    SemanticSource,
    Split,
)

DIMENSIONS = ("correctness", "completeness", "faithfulness")
DEFAULT_MAE_THRESHOLD = 0.5
MIN_CALIBRATION_ITEMS = 5
MIN_VALIDATION_ITEMS = 3

_UNAVAILABLE_REASON = (
    "llm_judge_unavailable: judge is disabled by default until calibrated "
    "(enabled=False or calibrated=False) and no human labels were provided"
)


def judge_is_active(settings: JudgeSettings | None) -> bool:
    """The judge gate: open only when explicitly enabled AND calibrated."""
    if settings is None:
        return False
    return bool(settings.enabled and settings.calibrated)


def semantic_scores_for(*,
                        human_labels: SemanticLabel | None = None,
                        judge_settings: JudgeSettings | None = None,
                        judge_verdict: JudgeVerdict | None = None
                        ) -> SemanticScores:
    """Resolve semantic rubric scores with an explicit source.

    Precedence: human labels → judge (only when the gate is open and a
    verdict is available) → unavailable with an explicit reason.
    """
    if human_labels is not None:
        values = {
            "correctness": float(human_labels.correctness),
            "completeness": float(human_labels.completeness),
            "faithfulness": float(human_labels.faithfulness),
        }
        overall = sum(values.values()) / len(values)
        return SemanticScores(source=SemanticSource.HUMAN_LABELS,
                              overall=overall, **values)

    if judge_is_active(judge_settings) and judge_verdict is not None:
        values = {
            "correctness": float(judge_verdict.correctness),
            "completeness": float(judge_verdict.completeness),
            "faithfulness": float(judge_verdict.faithfulness),
        }
        overall = sum(values.values()) / len(values)
        return SemanticScores(source=SemanticSource.LLM_JUDGE,
                              judge_id=judge_verdict.judge_id,
                              overall=overall, **values)

    return SemanticScores(source=SemanticSource.UNAVAILABLE,
                          reason=_UNAVAILABLE_REASON)


def _mae(pairs: list[tuple[SemanticLabel, JudgeVerdict]]) -> dict[str, float]:
    if not pairs:
        return {dimension: 0.0 for dimension in DIMENSIONS}
    sums = {dimension: 0.0 for dimension in DIMENSIONS}
    for human, verdict in pairs:
        for dimension in DIMENSIONS:
            sums[dimension] += abs(
                float(getattr(human, dimension))
                - float(getattr(verdict, dimension)))
    return {dimension: round(sums[dimension] / len(pairs), 6)
            for dimension in DIMENSIONS}


def _sufficiency_reasons(*,
                         mae: dict[str, float],
                         items: int,
                         threshold: float,
                         labels_are_placeholders: bool,
                         min_items: int) -> list[str]:
    """MAE alone is never sufficient: labels, sample size and every
    dimension must all clear their own check."""
    reasons: list[str] = []
    if labels_are_placeholders:
        reasons.append(
            "labels_are_placeholders: replace placeholder labels with "
            "human ratings before claiming calibration")
    if items < min_items:
        reasons.append(
            f"insufficient_items: {items} labeled pairs, minimum is "
            f"{min_items}")
    for dimension, value in mae.items():
        if value > threshold:
            reasons.append(
                f"dimension_mae_above_threshold: {dimension}={value} > "
                f"{threshold}")
    return reasons


def calibrate_judge(
        pairs: list[tuple[SemanticLabel, JudgeVerdict]],
        *,
        labels_are_placeholders: bool = True,
        threshold: float = DEFAULT_MAE_THRESHOLD,
        min_items: int = MIN_CALIBRATION_ITEMS) -> CalibrationReport:
    """Judge calibration on the development-split fixture pairs.

    ``passed`` requires real human labels, at least ``min_items`` pairs
    and every dimension within ``threshold`` — placeholder labels or a
    low overall MAE alone never pass.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    mae = _mae(pairs)
    overall = round(sum(mae.values()) / len(mae), 6) if mae else 0.0
    reasons = _sufficiency_reasons(
        mae=mae, items=len(pairs), threshold=threshold,
        labels_are_placeholders=labels_are_placeholders,
        min_items=min_items)
    return CalibrationReport(
        items=len(pairs), mae=mae, overall_mae=overall,
        threshold=threshold, passed=not reasons,
        labels_are_placeholders=labels_are_placeholders, reasons=reasons)


def validate_judge(
        pairs: list[tuple[SemanticLabel, JudgeVerdict]],
        *,
        labels_are_placeholders: bool = True,
        threshold: float = DEFAULT_MAE_THRESHOLD,
        min_items: int = MIN_VALIDATION_ITEMS,
        split: Split = Split.DEVELOPMENT) -> JudgeValidationReport:
    """One-shot judge validation on reserved development fixture items.

    Entirely separate from the final agent held-out benchmark: a
    ``HELD_OUT`` split is rejected so judge validation can never consume
    (or leak into) the agent's one-shot benchmark. Results must not be
    used to tune the judge.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if split is not Split.DEVELOPMENT:
        raise ValueError(
            "judge validation must stay separate from the final agent "
            "held-out benchmark: use reserved development items "
            "(split='development'), never split='held_out'")
    mae = _mae(pairs)
    overall = round(sum(mae.values()) / len(mae), 6) if mae else 0.0
    reasons = _sufficiency_reasons(
        mae=mae, items=len(pairs), threshold=threshold,
        labels_are_placeholders=labels_are_placeholders,
        min_items=min_items)
    return JudgeValidationReport(
        items=len(pairs), mae=mae, overall_mae=overall,
        threshold=threshold, passed=not reasons,
        labels_are_placeholders=labels_are_placeholders, reasons=reasons,
        split=split, one_shot=True, separate_from_agent_benchmark=True)


__all__ = [
    "DEFAULT_MAE_THRESHOLD",
    "DIMENSIONS",
    "MIN_CALIBRATION_ITEMS",
    "MIN_VALIDATION_ITEMS",
    "calibrate_judge",
    "judge_is_active",
    "semantic_scores_for",
    "validate_judge",
]
