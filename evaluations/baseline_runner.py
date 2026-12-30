#!/usr/bin/env python3
"""Offline-safe baseline evaluation runner for the versioned golden dataset.

The runner always calls ``operator_runtime.baseline.run_baseline``. Offline
library use requires an injected pipeline (passed through to the runtime
entry point); live execution requires explicit ``allow_live=True`` or CLI
``--live`` opt-in. No legacy module is imported when a pipeline is injected.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from operator_runtime.baseline import (  # noqa: E402
    BaselineResult,
    Pipeline,
    SAFE_ERROR,
    request_from_selection,
    run_baseline,
)

RUNNER_VERSION = "1.0.0"
DEFAULT_DATASET = Path(__file__).resolve().parent / "golden_dataset_v1.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "baseline_results.json"
USD_TOLERANCE = 0.05
PCT_TOLERANCE = 0.1

PASS = "pass"
FAIL = "fail"
NOT_EVALUATED = "not_evaluated"

METRIC_NAMES = (
    "numerical_correctness",
    "route_correctness",
    "abstention",
    "clarification",
    "grounding",
    "system_error",
)

_CURRENCY_RE = re.compile(r"\$\s*(\(?-?\d[\d,]*(?:\.\d+)?\)?)")
_USD_WORD_RE = re.compile(r"(?<![\w$])(-?\d[\d,]*(?:\.\d+)?)\s*(?:USD|usd)\b")
_PERCENT_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*%")
_SOURCE_CITATION_RE = re.compile(
    r"([A-Za-z0-9_.\-]+\.md)\s*\(\s*chunk\s+([^)]+?)\s*\)",
    re.IGNORECASE,
)


def load_dataset(path: Path | str | None = None) -> dict[str, Any]:
    dataset_path = Path(path) if path is not None else DEFAULT_DATASET
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or not isinstance(dataset.get("cases"), list):
        raise ValueError(f"Dataset does not contain a cases list: {dataset_path}")
    return dataset


def _expected_numeric_facts(
    value: Any,
    path: tuple[str, ...] = (),
) -> list[tuple[str, float, str]]:
    facts: list[tuple[str, float, str]] = []
    if isinstance(value, bool):
        return facts
    if isinstance(value, (int, float)):
        leaf = path[-1] if path else ""
        if leaf == "rank":
            return facts
        kind = "pct" if ("pct" in leaf or "percent" in leaf) else "usd"
        facts.append((".".join(path), float(value), kind))
        return facts
    if isinstance(value, Mapping):
        for key, child in value.items():
            facts.extend(_expected_numeric_facts(child, path + (str(key),)))
        return facts
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            facts.extend(_expected_numeric_facts(child, path + (f"[{index}]",)))
    return facts


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    negative = cleaned.startswith("(") and cleaned.endswith(")")
    cleaned = cleaned.strip("()")
    try:
        number = float(cleaned)
    except ValueError:
        return None
    return -number if negative else number


def _extract_currency_values(text: str) -> list[float]:
    values: list[float] = []
    for match in _CURRENCY_RE.finditer(text):
        number = _parse_number(match.group(1))
        if number is not None:
            values.append(number)
    for match in _USD_WORD_RE.finditer(text):
        number = _parse_number(match.group(1))
        if number is not None:
            values.append(number)
    return values


def _extract_percent_values(text: str) -> list[float]:
    values: list[float] = []
    for match in _PERCENT_RE.finditer(text):
        number = _parse_number(match.group(1))
        if number is not None:
            values.append(number)
    return values


def _metric_numeric(
    case: Mapping[str, Any],
    result: BaselineResult,
) -> tuple[str, dict[str, Any]]:
    expected = _expected_numeric_facts(case.get("expected_facts", {}))
    details: dict[str, Any] = {
        "expected": [
            {"fact": fact, "value": value, "kind": kind}
            for fact, value, kind in expected
        ],
        "missing": [],
    }
    if not expected or case.get("expected_behavior") != "answer":
        return NOT_EVALUATED, details
    if result.status == "failed":
        return NOT_EVALUATED, details
    if result.status != "answered":
        details["missing"] = [fact for fact, _, _ in expected]
        return FAIL, details

    currency_values = _extract_currency_values(result.answer)
    percent_values = _extract_percent_values(result.answer)
    missing: list[str] = []
    for fact, expected_value, kind in expected:
        tolerance = PCT_TOLERANCE if kind == "pct" else USD_TOLERANCE
        candidates = percent_values if kind == "pct" else currency_values
        if not any(abs(candidate - expected_value) <= tolerance + 1e-9 for candidate in candidates):
            missing.append(fact)
    details["missing"] = missing
    return (PASS if not missing else FAIL), details


def _metric_route(
    case: Mapping[str, Any],
    result: BaselineResult,
) -> tuple[str, dict[str, Any]]:
    expected_route = case.get("expected_route")
    details = {
        "expected": expected_route,
        "actual": result.route,
        "match": result.route == expected_route,
        "acceptance_gate": bool(case.get("route_is_acceptance_gate", False)),
    }
    if result.status == "failed":
        return NOT_EVALUATED, details
    if not case.get("route_is_acceptance_gate", False):
        return NOT_EVALUATED, details
    return (PASS if result.route == expected_route else FAIL), details


def _metric_abstention(
    case: Mapping[str, Any],
    result: BaselineResult,
) -> tuple[str, dict[str, Any]]:
    behavior = case.get("expected_behavior")
    details = {
        "expected_behavior": behavior,
        "runtime_status": result.status,
        "expected_runtime_status": {
            "abstain": "abstained",
            "answer": "answered",
        }.get(behavior),
    }
    if behavior not in {"abstain", "answer"} or result.status == "failed":
        return NOT_EVALUATED, details
    expected_status = "abstained" if behavior == "abstain" else "answered"
    return (PASS if result.status == expected_status else FAIL), details


def _citation_key(filename: Any, chunk_id: Any) -> tuple[str, str]:
    return Path(str(filename)).name, str(chunk_id).strip()


def _actual_citations(evidence: Any) -> tuple[set[tuple[str, str]], bool]:
    citations: set[tuple[str, str]] = set()
    metadata_present = evidence.sources is not None or evidence.top_results is not None

    top_results = evidence.top_results
    if isinstance(top_results, Sequence) and not isinstance(top_results, (str, bytes)):
        for item in top_results:
            if isinstance(item, Mapping) and "filename" in item and "chunk_id" in item:
                citations.add(_citation_key(item["filename"], item["chunk_id"]))

    sources = evidence.sources
    if isinstance(sources, str):
        for match in _SOURCE_CITATION_RE.finditer(sources):
            citations.add(_citation_key(match.group(1), match.group(2)))
    elif isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
        for item in sources:
            if isinstance(item, str):
                for match in _SOURCE_CITATION_RE.finditer(item):
                    citations.add(_citation_key(match.group(1), match.group(2)))
            elif isinstance(item, Mapping) and "filename" in item and "chunk_id" in item:
                citations.add(_citation_key(item["filename"], item["chunk_id"]))
    return citations, metadata_present


def _metric_grounding(
    case: Mapping[str, Any],
    result: BaselineResult,
) -> tuple[str, dict[str, Any]]:
    expected_entries = [
        entry
        for entry in case.get("expected_evidence", [])
        if isinstance(entry, Mapping) and entry.get("type") == "knowledge_corpus"
    ]
    expected_keys = sorted({
        _citation_key(entry.get("source_file", ""), entry.get("chunk_id", ""))
        for entry in expected_entries
    })
    details: dict[str, Any] = {
        "expected_citations": [list(key) for key in expected_keys],
        "actual_citations": [],
        "metadata_present": False,
    }
    if not expected_entries or case.get("expected_behavior") != "answer":
        return NOT_EVALUATED, details
    if result.status != "answered":
        return NOT_EVALUATED, details

    actual_keys, metadata_present = _actual_citations(result.evidence)
    details["metadata_present"] = metadata_present
    details["actual_citations"] = [list(key) for key in sorted(actual_keys)]
    if not metadata_present:
        return NOT_EVALUATED, details
    missing = [key for key in expected_keys if key not in actual_keys]
    details["missing_citations"] = [list(key) for key in missing]
    return (PASS if not missing else FAIL), details


def _evaluate_case_metrics(
    case: Mapping[str, Any],
    result: BaselineResult,
) -> tuple[dict[str, str], dict[str, Any]]:
    numeric_status, numeric_details = _metric_numeric(case, result)
    route_status, route_details = _metric_route(case, result)
    abstention_status, abstention_details = _metric_abstention(case, result)
    grounding_status, grounding_details = _metric_grounding(case, result)

    metrics = {
        "numerical_correctness": numeric_status,
        "route_correctness": route_status,
        "abstention": abstention_status,
        "clarification": NOT_EVALUATED,
        "grounding": grounding_status,
        "system_error": FAIL if result.status == "failed" else PASS,
    }
    details = {
        "numerical_correctness": numeric_details,
        "route_correctness": route_details,
        "abstention": abstention_details,
        "clarification": {
            "status": NOT_EVALUATED,
            "reason": "The legacy runtime contract has no clarification status or signal.",
        },
        "grounding": grounding_details,
        "system_error": {
            "runtime_status": result.status,
            "present": result.status == "failed",
        },
    }
    return metrics, details


def _runtime_payload(result: BaselineResult) -> dict[str, Any]:
    raw = asdict(result)
    return {
        "run_id": raw["run_id"],
        "status": raw["status"],
        "route": raw["route"],
        "answer": raw["answer"],
        "latency_ms": raw["latency_ms"],
        "evidence": deepcopy(raw["evidence"]),
    }


def _failed_case_result(
    case: Mapping[str, Any],
    error: str,
) -> dict[str, Any]:
    metrics = {metric: NOT_EVALUATED for metric in METRIC_NAMES}
    metrics["system_error"] = FAIL
    return {
        "case_id": case.get("case_id"),
        "split": case.get("split"),
        "category": case.get("category"),
        "expected_route": case.get("expected_route"),
        "route_is_acceptance_gate": bool(case.get("route_is_acceptance_gate", False)),
        "expected_behavior": case.get("expected_behavior"),
        "runtime": {
            "run_id": None,
            "status": "failed",
            "route": "error",
            "answer": SAFE_ERROR,
            "latency_ms": None,
            "evidence": {
                "sources": None,
                "top_results": None,
                "confidence": None,
                "timestamp": None,
            },
        },
        "metrics": metrics,
        "metric_details": {
            "system_error": {"present": True, "reason": error},
        },
        "telemetry": {
            "token_usage": NOT_EVALUATED,
            "cost_usd": NOT_EVALUATED,
        },
        "error": error,
    }


def _summarize(
    results: list[dict[str, Any]],
    *,
    split_filter: str | None,
) -> dict[str, Any]:
    by_split = Counter(result.get("split") for result in results)
    by_category = Counter(result.get("category") for result in results)
    metric_counts = {
        metric: {PASS: 0, FAIL: 0, NOT_EVALUATED: 0}
        for metric in METRIC_NAMES
    }
    for result in results:
        for metric in METRIC_NAMES:
            status = result["metrics"][metric]
            metric_counts[metric][status] += 1
    return {
        "total_cases": len(results),
        "by_split": dict(by_split),
        "by_category": dict(by_category),
        "split_filter": split_filter or "all",
        "system_errors": metric_counts["system_error"][FAIL],
        "metrics": metric_counts,
        "unavailable_metrics": ["clarification", "token_usage", "cost_usd"],
    }


def evaluate_dataset(
    dataset: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    pipeline: Pipeline | None = None,
    allow_live: bool = False,
    split: str | None = None,
) -> dict[str, Any]:
    """Evaluate golden cases through ``operator_runtime.baseline.run_baseline``.

    Passing ``pipeline`` injects an offline fake engine. Leaving it ``None``
    requires explicit ``allow_live=True`` before the real runtime entry point
    is invoked.
    """
    if pipeline is None and not allow_live:
        raise ValueError(
            "Live execution is disabled; pass an injected pipeline for offline "
            "runs or opt in with allow_live=True."
        )
    if split is not None and split not in {"development", "held_out"}:
        raise ValueError("split must be 'development' or 'held_out'")

    if isinstance(dataset, Mapping):
        cases = list(dataset.get("cases", []))
        dataset_name = dataset.get("dataset_name")
        dataset_version = dataset.get("dataset_version")
    else:
        cases = list(dataset)
        dataset_name = None
        dataset_version = None
    if split is not None:
        cases = [case for case in cases if case.get("split") == split]

    results: list[dict[str, Any]] = []
    for case in cases:
        try:
            request = request_from_selection(
                case["question"],
                case["selected_period"]["selection"],
            )
        except Exception as exc:  # noqa: BLE001 - recorded as a runner error
            results.append(
                _failed_case_result(
                    case,
                    f"Unsupported or invalid selection: {exc}",
                )
            )
            continue

        try:
            baseline_result = run_baseline(request, pipeline=pipeline)
        except Exception:  # defensive: runtime itself fails closed
            baseline_result = BaselineResult(
                run_id="",
                status="failed",
                route="error",
                answer=SAFE_ERROR,
                latency_ms=0.0,
            )
        metrics, details = _evaluate_case_metrics(case, baseline_result)
        results.append({
            "case_id": case.get("case_id"),
            "split": case.get("split"),
            "category": case.get("category"),
            "expected_route": case.get("expected_route"),
            "route_is_acceptance_gate": bool(case.get("route_is_acceptance_gate", False)),
            "expected_behavior": case.get("expected_behavior"),
            "runtime": _runtime_payload(baseline_result),
            "metrics": metrics,
            "metric_details": details,
            "telemetry": {
                "token_usage": NOT_EVALUATED,
                "cost_usd": NOT_EVALUATED,
            },
        })

    return {
        "runner_version": RUNNER_VERSION,
        "runtime_entry_point": "operator_runtime.baseline.run_baseline",
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "execution_mode": "live" if pipeline is None else "injected",
        "split": split or "all",
        "summary": _summarize(results, split_filter=split),
        "cases": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the versioned golden dataset JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path where the JSON run report is written.",
    )
    parser.add_argument(
        "--split",
        choices=("development", "held_out"),
        default=None,
        help="Optionally run one split; the default runs all cases.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow external calls and possible charges through the legacy runtime.",
    )
    args = parser.parse_args(argv)
    if not args.live:
        parser.error(
            "Live execution is disabled. Use --live only with configured "
            "credentials and budget."
        )

    dataset = load_dataset(args.dataset)
    report = evaluate_dataset(
        dataset,
        pipeline=None,
        allow_live=True,
        split=args.split,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report.get("summary", {}).get("system_errors", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
