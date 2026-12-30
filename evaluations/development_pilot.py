#!/usr/bin/env python3
"""Minimal live development pilot using ``run_baseline`` and Evaluation Framework v2.

The pilot selects only the approved development cases ``DEV-A01`` and
``DEV-R01`` from Golden Dataset v1.1.0. It preserves verbatim runtime
answers, routing, evidence metadata, errors and latency for human semantic
evaluation, and records a structured v2 evaluation report with explicit
unavailable metrics instead of fabricated scores.

Live execution (``pipeline=None``) requires explicit opt-in via
``allow_live=True`` or the CLI ``--live`` flag. Offline tests inject a
pipeline and never touch paid APIs, AWS or the legacy pipeline.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation_framework.contracts import (  # noqa: E402
    FRAMEWORK_VERSION,
    GoldenDataset,
    SubmittedAnswer,
)
from evaluation_framework.evaluation import (  # noqa: E402
    answer_from_baseline_result,
    build_report,
)
from evaluation_framework.extraction import extract_claims  # noqa: E402
from evaluation_framework.fixtures import (  # noqa: E402
    check_fixture_cases,
    check_judge_fixture_separation,
    load_adversarial_fixture,
    load_judge_calibration_fixture,
    load_judge_validation_fixture,
)
from evaluation_framework.validation import (  # noqa: E402
    load_dataset,
    validate_dataset_integrity,
)
from operator_runtime.baseline import (  # noqa: E402
    BaselineResult,
    Pipeline,
    SAFE_ERROR,
    request_from_selection,
    run_baseline,
)

PILOT_VERSION = "1.0.0"
PILOT_CASE_IDS = ("DEV-A01", "DEV-R01")
DEFAULT_DATASET = Path(__file__).resolve().parent / "golden_dataset_v1_1.json"
DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_OUTPUT_ROOT = (
    Path(__file__).resolve().parent.parent / "outputs" / "evaluation_pilot"
)
RUNTIME_ENTRY_POINT = "operator_runtime.baseline.run_baseline"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _default_output_dir(generated_at: str) -> Path:
    stamp = datetime.fromisoformat(generated_at).astimezone(
        timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_OUTPUT_ROOT / f"dev-a01-r01-{stamp}"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def verify_fixture_scope(
    dataset: GoldenDataset,
    fixtures_dir: Path | str = DEFAULT_FIXTURES_DIR,
) -> dict[str, Any]:
    """Verify adversarial and judge fixtures never use the held-out split.

    Raises ``ValueError`` when any fixture references a held-out case,
    an unknown case, a case with the wrong split, or when judge
    calibration and validation fixtures overlap. Returns an explicit
    evidence record for the pilot summary.
    """
    fixtures_dir = Path(fixtures_dir)
    adversarial = load_adversarial_fixture(
        fixtures_dir / "adversarial_development.json")
    calibration = load_judge_calibration_fixture(
        fixtures_dir / "judge_calibration.json")
    validation = load_judge_validation_fixture(
        fixtures_dir / "judge_validation.json")

    check_fixture_cases(adversarial, dataset)
    check_judge_fixture_separation(calibration, validation, dataset)

    cases_by_id = {case.case_id: case for case in dataset.cases}
    referenced = (
        [item.case_id for item in adversarial.items]
        + [item.case_id for item in calibration.items]
        + [item.case_id for item in validation.items]
    )
    held_out = sorted({
        case_id for case_id in referenced
        if cases_by_id[case_id].split.value == "held_out"
    })
    if held_out:
        raise ValueError(
            "Fixtures must not use the final held-out benchmark; "
            f"referenced held-out cases: {held_out}"
        )

    return {
        "passed": True,
        "fixtures_dir": str(fixtures_dir),
        "held_out_case_ids_referenced": held_out,
        "judge_calibration_validation_disjoint": True,
        "fixtures": {
            "adversarial_development": {
                "split": adversarial.split.value,
                "items": len(adversarial.items),
                "case_ids": sorted(
                    {item.case_id for item in adversarial.items}),
                "all_critical": all(item.critical
                                    for item in adversarial.items),
            },
            "judge_calibration": {
                "split": calibration.split.value,
                "items": len(calibration.items),
                "case_ids": sorted(
                    {item.case_id for item in calibration.items}),
                "labels_are_placeholders":
                    calibration.labels_are_placeholders,
            },
            "judge_validation": {
                "split": validation.split.value,
                "items": len(validation.items),
                "case_ids": sorted(
                    {item.case_id for item in validation.items}),
                "one_shot": validation.one_shot,
                "labels_are_placeholders":
                    validation.labels_are_placeholders,
            },
        },
    }


def _select_pilot_cases(dataset: GoldenDataset) -> list:
    by_id = {case.case_id: case for case in dataset.cases}
    selected = []
    for case_id in PILOT_CASE_IDS:
        case = by_id.get(case_id)
        if case is None:
            raise ValueError(f"Pilot case not found in dataset: {case_id}")
        if case.split.value != "development":
            raise ValueError(
                f"Pilot case {case_id} must belong to the development split")
        selected.append(case)
    return selected


def _unavailable_metrics() -> list[str]:
    return [
        "semantic_scores: unavailable - LLM-as-a-Judge is disabled by default "
        "until calibrated and no human semantic labels have been entered yet",
        "human_semantic_evaluation: pending - verbatim raw answers are "
        "preserved in human_semantic_evaluation.json for manual "
        "correctness/completeness/faithfulness ratings",
        "retrieval_metrics: unavailable - run_baseline exposes evidence "
        "metadata only, not ranked stage outputs (BM25, semantic, hybrid, "
        "reranking)",
        "emitted_citations: unavailable - evidence metadata is preserved "
        "verbatim but is not converted into emitted citations; retrieved "
        "metadata stays separate from citations",
        "token_usage: unavailable - not exposed by BaselineResult",
        "cost_usd: unavailable - not exposed by BaselineResult",
    ]


def _evidence_dict(result: BaselineResult) -> dict[str, Any]:
    return {
        "sources": result.evidence.sources,
        "top_results": result.evidence.top_results,
        "confidence": result.evidence.confidence,
        "timestamp": result.evidence.timestamp,
    }


def _human_evaluation_template(
    selected: list,
    captures: list[dict[str, Any]],
    *,
    dataset_path: Path,
    dataset: GoldenDataset,
    generated_at: str,
) -> dict[str, Any]:
    items = []
    for case, capture in zip(selected, captures):
        items.append({
            "case_id": case.case_id,
            "split": case.split.value,
            "question": case.question,
            "raw_answer": capture["answer"],
            "runtime_status": capture["status"],
            "route": capture["route"],
            "expected_route": case.expected_route.value,
            "expected_behavior": case.expected_behavior.value,
            "latency_ms": capture["latency_ms"],
            "error": capture["error"],
            "evidence_metadata": capture["evidence"],
            "reference_answer": case.reference_answer,
            "acceptance_criteria": list(case.acceptance_criteria),
            "human": {
                "correctness": None,
                "completeness": None,
                "faithfulness": None,
                "rater": None,
                "notes": None,
            },
        })
    return {
        "pilot_version": PILOT_VERSION,
        "framework_version": FRAMEWORK_VERSION,
        "dataset_version": dataset.dataset_version,
        "dataset_file": str(dataset_path),
        "generated_at": generated_at,
        "status": "awaiting_human_labels",
        "instructions": (
            "Rate each case from 1 (poor) to 5 (excellent) on correctness, "
            "completeness and faithfulness using the reference answer and "
            "acceptance criteria. Record the rater name/id and optional "
            "notes. Do not edit raw_answer; it is preserved verbatim."
        ),
        "rubric": {
            "correctness": (
                "1-5: are the stated facts, values, scope, period, routing "
                "and policy claims factually correct?"
            ),
            "completeness": (
                "1-5: does the answer cover every element requested by the "
                "question and acceptance criteria?"
            ),
            "faithfulness": (
                "1-5: is every claim supported by the answer's evidence "
                "without fabricated or unsupported assertions?"
            ),
        },
        "items": items,
    }


def run_development_pilot(
    *,
    output_dir: Path | str,
    dataset_path: Path | str = DEFAULT_DATASET,
    fixtures_dir: Path | str = DEFAULT_FIXTURES_DIR,
    pipeline: Pipeline | None = None,
    allow_live: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Run the two-case development pilot and write its raw and v2 artifacts.

    ``pipeline=None`` invokes the real legacy pipeline through
    ``run_baseline`` and therefore requires explicit ``allow_live=True``.
    Passing ``pipeline`` injects an offline fake engine for tests.
    """
    if pipeline is None and not allow_live:
        raise ValueError(
            "Live execution is disabled; pass an injected pipeline for "
            "offline runs or opt in with allow_live=True / --live."
        )

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Refusing to overwrite existing pilot output directory: "
            f"{output_dir}"
        )

    dataset_path = Path(dataset_path)
    dataset = load_dataset(dataset_path)
    if dataset.dataset_version != "1.1.0":
        raise ValueError(
            "The development pilot requires Golden Dataset v1.1.0, got "
            f"{dataset.dataset_version}"
        )
    integrity = validate_dataset_integrity(dataset_path)
    if not integrity["all_passed"]:
        raise ValueError(
            "Golden Dataset integrity check failed; refusing to run pilot: "
            f"{integrity}"
        )
    fixture_scope = verify_fixture_scope(dataset, fixtures_dir)
    selected = _select_pilot_cases(dataset)

    generated_at = generated_at or _utc_now_iso()
    execution_mode = "injected" if pipeline is not None else "live"

    captures: list[dict[str, Any]] = []
    answers: dict[str, SubmittedAnswer] = {}
    claim_counts: dict[str, int] = {}

    for case in selected:
        selection = case.selected_period.selection.model_dump(mode="json")
        request = request_from_selection(case.question, selection)

        runtime_exception_type: str | None = None
        try:
            result = run_baseline(request, pipeline=pipeline)
        except Exception as exc:  # defensive: run_baseline normally fails closed
            runtime_exception_type = type(exc).__name__
            result = BaselineResult(
                run_id="",
                status="failed",
                route="error",
                answer=SAFE_ERROR,
                latency_ms=0.0,
            )

        claims = extract_claims(result.answer, case_id=case.case_id)
        claim_dumps = [claim.model_dump(mode="json") for claim in claims]
        adapted = answer_from_baseline_result(result)
        answer = SubmittedAnswer.model_validate({
            **adapted.model_dump(mode="json"),
            "case_id": case.case_id,
            "claims": claim_dumps,
        })
        answers[case.case_id] = answer
        claim_counts[case.case_id] = len(claims)

        captures.append({
            "case_id": case.case_id,
            "split": case.split.value,
            "category": case.category.value,
            "question": case.question,
            "selected_period_label": case.selected_period.label,
            "selection": selection,
            "expected_route": case.expected_route.value,
            "expected_behavior": case.expected_behavior.value,
            "run_id": result.run_id,
            "status": result.status,
            "route": result.route,
            "answer": result.answer,
            "latency_ms": result.latency_ms,
            "evidence": _evidence_dict(result),
            "error": result.answer if result.status == "failed" else None,
            "runtime_exception_type": runtime_exception_type,
            "extracted_claims": claim_dumps,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_artifact = {
        "pilot_version": PILOT_VERSION,
        "framework_version": FRAMEWORK_VERSION,
        "dataset_file": str(dataset_path),
        "dataset_version": dataset.dataset_version,
        "dataset_file_sha256": integrity["file_sha256"],
        "dataset_held_out_canonical_sha256":
            integrity["held_out_canonical_sha256"],
        "split": "development",
        "selected_case_ids": list(PILOT_CASE_IDS),
        "execution_mode": execution_mode,
        "live_opt_in": bool(allow_live),
        "runtime_entry_point": RUNTIME_ENTRY_POINT,
        "generated_at": generated_at,
        "fixture_scope_verification": fixture_scope,
        "cases": captures,
    }
    # Write raw captures before evaluation so verbatim answers survive any
    # later report-assembly error.
    _write_json(output_dir / "raw_answers.json", raw_artifact)

    report = build_report(
        dataset,
        answers,
        dataset_file=str(dataset_path),
        generated_at=generated_at,
    )
    report_payload = report.model_dump(mode="json")
    evaluation_by_id = {
        evaluation.case_id: evaluation
        for evaluation in report.case_evaluations
    }

    unavailable = _unavailable_metrics()
    summary_cases = []
    for capture in captures:
        evaluation = evaluation_by_id[capture["case_id"]]
        summary_cases.append({
            "case_id": capture["case_id"],
            "runtime_status": capture["status"],
            "route": capture["route"],
            "expected_route": capture["expected_route"],
            "expected_behavior": capture["expected_behavior"],
            "latency_ms": capture["latency_ms"],
            "error": capture["error"],
            "extracted_claim_count": claim_counts[capture["case_id"]],
            "evaluation_status": evaluation.status.value,
            "required_facts_correct": evaluation.required_facts_correct,
            "required_facts_total": evaluation.required_facts_total,
        })

    summary = {
        "pilot_version": PILOT_VERSION,
        "framework_version": report.framework_version,
        "dataset_version": dataset.dataset_version,
        "dataset_file": str(dataset_path),
        "split": "development",
        "selected_case_ids": list(PILOT_CASE_IDS),
        "execution_mode": execution_mode,
        "live_opt_in": bool(allow_live),
        "runtime_entry_point": RUNTIME_ENTRY_POINT,
        "generated_at": generated_at,
        "fixture_scope_verification": fixture_scope,
        "cases": summary_cases,
        "unavailable_metrics": unavailable,
        "artifacts": {
            "raw_answers": "raw_answers.json",
            "evaluation_report": "evaluation_report.json",
            "human_semantic_evaluation":
                "human_semantic_evaluation.json",
            "pilot_summary": "pilot_summary.json",
        },
    }

    _write_json(output_dir / "evaluation_report.json", report_payload)
    _write_json(
        output_dir / "human_semantic_evaluation.json",
        _human_evaluation_template(
            selected,
            captures,
            dataset_path=dataset_path,
            dataset=dataset,
            generated_at=generated_at,
        ),
    )
    _write_json(output_dir / "pilot_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Explicitly opt in to live execution through the legacy "
            "pipeline; may trigger external/paid API calls."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for pilot artifacts (default: "
            "outputs/evaluation_pilot/dev-a01-r01-<UTC timestamp>)."
        ),
    )
    args = parser.parse_args(argv)
    if not args.live:
        parser.error(
            "Live execution is disabled. Use --live only with configured "
            "credentials and an approved call budget."
        )

    generated_at = _utc_now_iso()
    output_dir = args.output_dir or _default_output_dir(generated_at)
    summary = run_development_pilot(
        output_dir=output_dir,
        allow_live=True,
        generated_at=generated_at,
    )
    print(json.dumps({
        "pilot_version": summary["pilot_version"],
        "framework_version": summary["framework_version"],
        "execution_mode": summary["execution_mode"],
        "selected_case_ids": summary["selected_case_ids"],
        "output_dir": str(output_dir),
        "cases": summary["cases"],
        "unavailable_metrics": summary["unavailable_metrics"],
    }, ensure_ascii=False))
    return 1 if any(
        case["runtime_status"] == "failed" for case in summary["cases"]
    ) else 0


if __name__ == "__main__":
    raise SystemExit(main())
