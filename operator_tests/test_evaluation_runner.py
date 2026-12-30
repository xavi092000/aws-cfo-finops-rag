import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from evaluations.baseline_runner import evaluate_dataset, load_dataset, main
from operator_runtime.baseline import BaselineResult, SAFE_ERROR, run_baseline


def sample_case(
    *,
    case_id="T-01",
    split="development",
    category="analytical",
    question="What was total product actual cost?",
    selection=None,
    expected_route="analytical",
    gate=True,
    expected_behavior="answer",
    expected_facts=None,
    expected_evidence=None,
):
    return {
        "case_id": case_id,
        "split": split,
        "category": category,
        "question": question,
        "selected_period": {
            "label": "Test period",
            "date_range": {"start": "2025-01-01", "end": "2025-01-05"},
            "selection": selection or {"mode": "weeks", "weeks": [1], "number_of_weeks": 1},
            "period_relevance": "required",
        },
        "expected_route": expected_route,
        "route_is_acceptance_gate": gate,
        "expected_behavior": expected_behavior,
        "expected_facts": expected_facts if expected_facts is not None else {},
        "reference_answer": "Reference",
        "acceptance_criteria": ["Criterion"],
        "expected_evidence": expected_evidence if expected_evidence is not None else [],
    }


def sample_dataset(cases):
    return {
        "dataset_name": "test-dataset",
        "dataset_version": "test",
        "cases": cases,
    }


def payload(route="analytical", answer="test", fallback=False, **extra):
    raw = {"route": route, "answer": answer, "fallback": fallback}
    raw.update(extra)
    return raw


class EvaluationRunnerContractTests(unittest.TestCase):
    def test_library_requires_explicit_live_opt_in_or_injected_pipeline(self):
        dataset = sample_dataset([sample_case()])
        with patch("operator_runtime.baseline.import_module") as importer:
            with self.assertRaises(ValueError):
                evaluate_dataset(dataset)
            importer.assert_not_called()

    def test_injected_pipeline_runs_offline_without_importing_legacy(self):
        dataset = sample_dataset([sample_case()])
        engine = Mock(return_value=payload())
        with patch("operator_runtime.baseline.import_module") as importer:
            report = evaluate_dataset(dataset, pipeline=engine)
            importer.assert_not_called()
        self.assertEqual(report["execution_mode"], "injected")
        self.assertEqual(report["summary"]["total_cases"], 1)
        engine.assert_called_once()
        self.assertEqual(report["cases"][0]["runtime"]["status"], "answered")

    def test_runner_calls_actual_runtime_entry_point(self):
        dataset = sample_dataset([sample_case()])
        engine = Mock(return_value=payload())
        with patch("evaluations.baseline_runner.run_baseline", wraps=run_baseline) as spy:
            evaluate_dataset(dataset, pipeline=engine)
        spy.assert_called_once()
        self.assertEqual(spy.call_args.kwargs["pipeline"], engine)

    def test_allow_live_passes_no_injected_pipeline_to_runtime(self):
        dataset = sample_dataset([sample_case()])
        result = BaselineResult("run-1", "answered", "analytical", "answer", 1.0)
        with patch("evaluations.baseline_runner.run_baseline", return_value=result) as run:
            report = evaluate_dataset(dataset, pipeline=None, allow_live=True)
        run.assert_called_once()
        self.assertIsNone(run.call_args.kwargs["pipeline"])
        self.assertEqual(report["execution_mode"], "live")

    def test_all_twenty_golden_cases_build_and_execute(self):
        dataset = load_dataset()
        by_question = {case["question"]: case for case in dataset["cases"]}
        seen_modes = set()

        def fake_pipeline(selection, question, *, enable_audio=False, auto_open_audio=False):
            self.assertFalse(enable_audio)
            self.assertFalse(auto_open_audio)
            seen_modes.add(selection["mode"])
            case = by_question[question]
            return payload(
                route=case["expected_route"],
                answer=case["reference_answer"],
                fallback=case["expected_behavior"] == "abstain",
                sources="Selected-period product, division, and day-level spend datasets",
                top_results=[],
                confidence={"label": "Data-driven"},
                timestamp="2025-03-24 10:00:00",
            )

        report = evaluate_dataset(dataset, pipeline=fake_pipeline)
        self.assertEqual(len(report["cases"]), 20)
        self.assertEqual(report["summary"]["system_errors"], 0)
        self.assertEqual(seen_modes, {"days", "weeks", "months"})
        self.assertTrue(all(
            case["runtime"]["status"] in {"answered", "abstained"}
            for case in report["cases"]
        ))
        self.assertEqual(report["summary"]["by_split"], {"development": 10, "held_out": 10})
        self.assertEqual(
            report["summary"]["by_category"],
            {
                "analytical": 8,
                "knowledge_rag": 4,
                "hybrid": 4,
                "unsupported_or_ambiguous": 4,
            },
        )


class EvaluationMetricsTests(unittest.TestCase):
    def test_numerical_correctness_pass_and_fail_are_distinct(self):
        case = sample_case(
            expected_facts={
                "total_product_actual_cost_usd": 1257.75,
                "allocated_budget_usd": 1163.66,
                "variance_vs_budget_usd": 94.09,
            }
        )
        good = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(
                answer="Actual: $1,257.75; budget: $1,163.66; variance: $94.09"
            )),
        )["cases"][0]
        self.assertEqual(good["metrics"]["numerical_correctness"], "pass")

        bad = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(answer="Actual: $1,000.00; variance: $1.23")),
        )["cases"][0]
        self.assertEqual(bad["metrics"]["numerical_correctness"], "fail")

    def test_percentages_use_percentage_point_tolerance(self):
        case = sample_case(expected_facts={"increase_pct": 11.4})
        result = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(answer="The increase was 11.45%.")),
        )["cases"][0]
        self.assertEqual(result["metrics"]["numerical_correctness"], "pass")

    def test_route_correctness_respects_acceptance_gate(self):
        case = sample_case(expected_route="analytical", gate=True)
        wrong_route = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(route="general")),
        )["cases"][0]
        self.assertEqual(wrong_route["metrics"]["route_correctness"], "fail")

        non_gate = sample_case(
            case_id="T-U01",
            category="unsupported_or_ambiguous",
            expected_route="analytical",
            gate=False,
            expected_behavior="abstain",
        )
        result = evaluate_dataset(
            sample_dataset([non_gate]),
            pipeline=Mock(return_value=payload(route="hybrid", fallback=True)),
        )["cases"][0]
        self.assertEqual(result["metrics"]["route_correctness"], "not_evaluated")

    def test_abstention_is_distinct_from_answer_and_system_error(self):
        case = sample_case(
            case_id="T-U01",
            category="unsupported_or_ambiguous",
            expected_route="analytical",
            gate=False,
            expected_behavior="abstain",
        )
        passed = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(
                route="analytical",
                answer="Insufficient data",
                fallback=True,
            )),
        )["cases"][0]
        self.assertEqual(passed["metrics"]["abstention"], "pass")
        self.assertEqual(passed["metrics"]["system_error"], "pass")

        failed = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(route="analytical", answer="A number", fallback=False)),
        )["cases"][0]
        self.assertEqual(failed["metrics"]["abstention"], "fail")

        false_abstention = evaluate_dataset(
            sample_dataset([sample_case(expected_behavior="answer")]),
            pipeline=Mock(return_value=payload(
                route="analytical",
                answer="I don't have enough information.",
                fallback=True,
            )),
        )["cases"][0]
        self.assertEqual(false_abstention["metrics"]["abstention"], "fail")

        errored = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(side_effect=RuntimeError("boom")),
        )["cases"][0]
        self.assertEqual(errored["runtime"]["answer"], SAFE_ERROR)
        self.assertEqual(errored["runtime"]["status"], "failed")
        self.assertEqual(errored["metrics"]["system_error"], "fail")
        self.assertEqual(errored["metrics"]["abstention"], "not_evaluated")
        self.assertEqual(errored["metrics"]["route_correctness"], "not_evaluated")
        self.assertEqual(errored["metrics"]["numerical_correctness"], "not_evaluated")

    def test_clarification_is_marked_not_evaluated_runtime_gap(self):
        case = sample_case(
            case_id="T-U02",
            category="unsupported_or_ambiguous",
            expected_route="hybrid",
            gate=False,
            expected_behavior="clarify",
        )
        report = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(route="hybrid", answer="It depends.")),
        )
        result = report["cases"][0]
        self.assertEqual(result["metrics"]["clarification"], "not_evaluated")
        self.assertIn("clarification", report["summary"]["unavailable_metrics"])

    def test_grounding_checks_expected_corpus_citations(self):
        evidence = [
            {
                "type": "knowledge_corpus",
                "source_file": "data/general_questions/06_aws_cost_allocation_policy.md",
                "section": "Allocation hierarchy",
                "lines": [7, 12],
                "chunk_id": 1,
                "required_phrases": ["Direct assignment using mandatory tags"],
            }
        ]
        case = sample_case(
            case_id="T-R01",
            category="knowledge_rag",
            expected_route="general",
            expected_behavior="answer",
            expected_evidence=evidence,
        )
        grounded_payload = payload(
            route="general",
            answer="Direct assignment using mandatory tags.",
            sources="06_aws_cost_allocation_policy.md (chunk 1)",
            top_results=[{
                "filename": "06_aws_cost_allocation_policy.md",
                "chunk_id": "1",
                "text": "Direct assignment using mandatory tags",
            }],
        )
        passed = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=grounded_payload),
        )["cases"][0]
        self.assertEqual(passed["metrics"]["grounding"], "pass")

        wrong = payload(
            route="general",
            answer="Direct assignment using mandatory tags.",
            sources="25_finops_monthly_business_review.md (chunk 2)",
            top_results=[{
                "filename": "25_finops_monthly_business_review.md",
                "chunk_id": "2",
                "text": "scorecard",
            }],
        )
        failed = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=wrong),
        )["cases"][0]
        self.assertEqual(failed["metrics"]["grounding"], "fail")

        no_metadata = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(
                route="general",
                answer="Direct assignment using mandatory tags.",
            )),
        )["cases"][0]
        self.assertEqual(no_metadata["metrics"]["grounding"], "not_evaluated")

    def test_grounding_parses_legacy_sources_string_without_top_results(self):
        evidence = [
            {
                "type": "knowledge_corpus",
                "source_file": "data/general_questions/15_showback_chargeback_policy.md",
                "lines": [13, 15],
                "chunk_id": 1,
            }
        ]
        case = sample_case(
            case_id="T-R02",
            category="knowledge_rag",
            expected_route="general",
            expected_evidence=evidence,
        )
        result = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(
                route="general",
                answer="Policy",
                sources="15_showback_chargeback_policy.md (chunk 1); another.md (chunk 2)",
            )),
        )["cases"][0]
        self.assertEqual(result["metrics"]["grounding"], "pass")

    def test_grounding_not_evaluated_for_abstain_and_non_answer_cases(self):
        case = sample_case(
            case_id="T-U01",
            category="unsupported_or_ambiguous",
            expected_behavior="abstain",
            gate=False,
            expected_evidence=[{
                "type": "knowledge_corpus",
                "source_file": "data/general_questions/24_finops_agent_response_policy.md",
                "lines": [6, 11],
                "chunk_id": 1,
            }],
        )
        result = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(
                route="analytical",
                answer="No data",
                fallback=True,
                sources="No sufficiently reliable retrieved sources",
                top_results=[],
            )),
        )["cases"][0]
        self.assertEqual(result["metrics"]["grounding"], "not_evaluated")

    def test_evidence_metadata_is_included_in_runner_output(self):
        case = sample_case()
        result = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload(
                sources="Selected-period product, division, and day-level spend datasets",
                top_results=[],
                confidence={"label": "Data-driven"},
                timestamp="2025-03-24 10:00:00",
            )),
        )["cases"][0]
        self.assertEqual(
            result["runtime"]["evidence"],
            {
                "sources": "Selected-period product, division, and day-level spend datasets",
                "top_results": [],
                "confidence": {"label": "Data-driven"},
                "timestamp": "2025-03-24 10:00:00",
            },
        )
        self.assertEqual(result["telemetry"], {
            "token_usage": "not_evaluated",
            "cost_usd": "not_evaluated",
        })

    def test_unavailable_token_and_cost_telemetry_are_not_estimated(self):
        report = evaluate_dataset(
            sample_dataset([sample_case()]),
            pipeline=Mock(return_value=payload()),
        )
        self.assertIn("token_usage", report["summary"]["unavailable_metrics"])
        self.assertIn("cost_usd", report["summary"]["unavailable_metrics"])

    def test_system_error_is_counted_separately_in_summary(self):
        report = evaluate_dataset(
            sample_dataset([sample_case()]),
            pipeline=Mock(return_value={"route": "unknown", "answer": "x", "fallback": False}),
        )
        summary = report["summary"]
        self.assertEqual(summary["system_errors"], 1)
        self.assertEqual(summary["metrics"]["system_error"]["fail"], 1)
        self.assertEqual(summary["metrics"]["system_error"]["pass"], 0)
        self.assertEqual(summary["metrics"]["route_correctness"]["not_evaluated"], 1)

    def test_unsupported_selection_is_reported_as_system_error(self):
        case = sample_case(selection={"mode": "quarters", "quarter": 1})
        report = evaluate_dataset(
            sample_dataset([case]),
            pipeline=Mock(return_value=payload()),
        )
        result = report["cases"][0]
        self.assertEqual(result["runtime"]["status"], "failed")
        self.assertEqual(result["metrics"]["system_error"], "fail")
        self.assertIn("unsupported", result["error"].lower())


class EvaluationRunnerCliTests(unittest.TestCase):
    def test_cli_refuses_without_explicit_live_opt_in(self):
        with patch("operator_runtime.baseline.import_module") as importer:
            with self.assertRaises(SystemExit) as raised:
                main([])
            importer.assert_not_called()
        self.assertEqual(raised.exception.code, 2)

    def test_cli_live_writes_report_and_sets_live_mode(self):
        dataset = load_dataset()
        fake_report = {
            "execution_mode": "live",
            "summary": {"total_cases": 20},
            "cases": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results.json"
            with patch("evaluations.baseline_runner.evaluate_dataset", return_value=fake_report) as evaluate:
                code = main(["--live", "--output", str(output)])
            self.assertEqual(code, 0)
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.kwargs["allow_live"], True)
            self.assertIsNone(evaluate.call_args.kwargs["pipeline"])
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["execution_mode"], "live")


if __name__ == "__main__":
    unittest.main()
