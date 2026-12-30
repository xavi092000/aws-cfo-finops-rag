"""Optuna-ready experiment interface for Evaluation Framework v2.

``run_experiment`` accepts a Pydantic-validated ``ExperimentConfig`` and
``ParameterConfiguration`` plus raw retrieval stage outputs, and returns
a structured ``ExperimentResult`` (objective value, per-stage metrics,
latency, flat metadata).

Design constraints (enforced here, tested in
``operator_tests/test_experiment_interface.py``):

* **No Optuna dependency** — no import, no install, no trial objects.
  The interface is shaped so an Optuna study can call it as an
  objective function later, without this package ever importing Optuna.
* **Retrieval-only** — ``generative_enabled=True`` raises
  ``ExperimentError``; no generative LLM is ever invoked.
* **Development split only** — held-out cases are rejected at runner
  level too (``do not tune on held-out``).
* **Offline** — no network, no AWS, no paid API calls.
"""
from __future__ import annotations

import time
from typing import Iterable

from evaluation_framework.contracts import (
    FRAMEWORK_VERSION,
    ExperimentConfig,
    ExperimentResult,
    GoldenDataset,
    ObjectiveMetric,
    ParameterConfiguration,
    RetrievalResult,
    Split,
    StageTelemetry,
)
from evaluation_framework.retrieval import (
    compute_retrieval_metrics,
    relevance_from_case,
)

_OBJECTIVE_FIELDS: dict[ObjectiveMetric, str] = {
    ObjectiveMetric.RECALL_AT_K: "recall_at_k",
    ObjectiveMetric.PRECISION_AT_K: "precision_at_k",
    ObjectiveMetric.MRR: "mrr",
    ObjectiveMetric.NDCG_AT_K: "ndcg_at_k",
}


class ExperimentError(Exception):
    """An experiment cannot run: invalid input or a policy violation
    (generative mode, held-out tuning, unknown case)."""


def _round(value: float) -> float:
    return round(float(value), 9)


def _mean(values: list[float]) -> float:
    return _round(sum(values) / len(values))


def run_experiment(config: ExperimentConfig,
                   parameters: ParameterConfiguration,
                   stage_results: Iterable[RetrievalResult | dict],
                   *,
                   dataset: GoldenDataset,
                   telemetry: Iterable[StageTelemetry | dict] | None = None
                   ) -> ExperimentResult:
    """Run one retrieval-only experiment and return a structured result.

    Raises ``ExperimentError`` for inputs the contract layer cannot
    express (generative mode, held-out or unknown cases). An objective
    that cannot be computed from the supplied results is reported as
    ``status="failed"`` with an ``objective_unavailable`` error rather
    than being silently omitted.

    ``telemetry`` accepts stage-level retrieval telemetry (wall-time,
    candidate counts, parameter snapshots) for later analysis and future
    Optuna studies. Telemetry is validated under the same split policy
    as stage results (development only) and is recorded verbatim — it
    never influences the objective.
    """
    started = time.perf_counter()

    if parameters.generative_enabled:
        raise ExperimentError(
            "generative experiments are not supported by the offline "
            "framework: set generative_enabled=False (retrieval-only "
            "experiments only)")

    cases = {case.case_id: case for case in dataset.cases}
    wanted_stages = set(config.stages)

    validated_telemetry: list[StageTelemetry] = []
    for raw in telemetry or []:
        entry = (raw if isinstance(raw, StageTelemetry)
                 else StageTelemetry.model_validate(raw))
        case = cases.get(entry.case_id)
        if case is None:
            raise ExperimentError(
                f"unknown case_id {entry.case_id!r} in stage telemetry")
        if case.split is not Split.DEVELOPMENT:
            raise ExperimentError(
                f"held_out case {entry.case_id} must not appear in "
                "experiments (do not tune on held-out)")
        validated_telemetry.append(entry)

    stage_metrics = []
    covered_cases: set[str] = set()
    for raw in stage_results:
        result = (raw if isinstance(raw, RetrievalResult)
                  else RetrievalResult.model_validate(raw))
        if result.stage not in wanted_stages:
            continue
        case = cases.get(result.case_id)
        if case is None:
            raise ExperimentError(
                f"unknown case_id {result.case_id!r} in stage results")
        if case.split is not Split.DEVELOPMENT:
            raise ExperimentError(
                f"held_out case {result.case_id} must not appear in "
                "experiments (do not tune on held-out)")
        relevant, judgments = relevance_from_case(case)
        stage_metrics.append(compute_retrieval_metrics(
            result, relevant, k=config.k, judgments=judgments))
        covered_cases.add(result.case_id)

    objective_field = _OBJECTIVE_FIELDS[config.objective]
    objective_values = [
        getattr(metrics, objective_field).value
        for metrics in stage_metrics
        if getattr(metrics, objective_field).status == "computed"]

    latency_ms = (time.perf_counter() - started) * 1000.0
    metadata: dict[str, str | int | float | bool] = {
        "experiment_id": config.experiment_id,
        "split": config.split.value,
        "stages": ",".join(stage.value for stage in config.stages),
        "parameters_config_id": parameters.config_id,
        "generative_enabled": parameters.generative_enabled,
        "optuna_used": False,
        "framework_version": FRAMEWORK_VERSION,
        "stage_results": len(stage_metrics),
        "cases_covered": len(covered_cases),
        "objective_metric": config.objective.value,
        "stage_telemetry": len(validated_telemetry),
    }
    if config.notes:
        metadata["notes"] = config.notes

    if not objective_values:
        return ExperimentResult(
            experiment_id=config.experiment_id,
            status="failed",
            objective_metric=config.objective,
            objective_value=None,
            metrics={},
            stage_metrics=stage_metrics,
            stage_telemetry=validated_telemetry,
            parameters=parameters,
            latency_ms=latency_ms,
            metadata=metadata,
            error=(f"objective_unavailable: no computed values for "
                   f"objective '{config.objective.value}' over stages "
                   f"{sorted(s.value for s in wanted_stages)} (missing "
                   "relevance judgments or no matching stage results)"),
        )

    metrics_summary: dict[str, float] = {
        objective_field: _mean(objective_values)}
    for metric, field in _OBJECTIVE_FIELDS.items():
        if field == objective_field:
            continue
        values = [getattr(entry, field).value
                  for entry in stage_metrics
                  if getattr(entry, field).status == "computed"]
        if values:
            metrics_summary[field] = _mean(values)

    return ExperimentResult(
        experiment_id=config.experiment_id,
        status="completed",
        objective_metric=config.objective,
        objective_value=_mean(objective_values),
        metrics=metrics_summary,
        stage_metrics=stage_metrics,
        stage_telemetry=validated_telemetry,
        parameters=parameters,
        latency_ms=latency_ms,
        metadata=metadata,
    )


__all__ = ["ExperimentError", "run_experiment"]
