"""Essential integration tests for the minimal live development pilot.

All tests are offline. They inject a fake pipeline into the real
``operator_runtime.baseline.run_baseline`` entry point; no live call,
paid API, AWS operation or legacy pipeline import occurs.
"""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from evaluations import development_pilot as pilot
from evaluation_framework.validation import load_dataset

FIXED_GENERATED_AT = "2026-12-22T12:00:00+00:00"

A01_ANSWER = (
    "For Weeks 3-4, total product actual cost was $16,514.51. Bedrock was "
    "the AWS service with the highest actual cost at $13,704.61, "
    "representing 82.99% of total product actual cost."
)
R01_ANSWER = (
    "According to the company's AWS Cost Allocation Policy, the allocation "
    "hierarchy is: (1) Direct assignment using mandatory tags; "
    "(2) Account-based assignment if tagging is missing; "
    "(3) Shared-cost allocation using approved allocation rules; "
    "(4) Unallocated bucket only as a temporary exception. Temporary "
    "unallocated costs are permitted only when the resource is newly "
    "deployed, tagging enforcement failed, or upstream metadata is missing, "
    "and all temporary unallocated cost must be remediated within the next "
    "reporting cycle."
)

A01_EVIDENCE = {
    "sources": "Selected-period product, division, and day-level spend datasets",
    "top_results": [],
    "confidence": {
        "label": "Data-driven",
        "reason": "Analytical answer from selected-period data",
    },
    "timestamp": "2025-03-24 10:00:00",
}
R01_EVIDENCE = {
    "sources": [
        "06_aws_cost_allocation_policy.md (chunk 1)",
        "06_aws_cost_allocation_policy.md (chunk 3)",
    ],
    "top_results": [
        {
            "index": 8,
            "filename": "06_aws_cost_allocation_policy.md",
            "chunk_id": "1",
            "text": "Allocation hierarchy",
        }
    ],
    "confidence": {
        "label": "Grounded",
        "reason": "Policy evidence retrieved",
    },
    "timestamp": "2025-03-24 10:00:01",
}


class FakePipeline:
    def __init__(self, *, fail=False, analytical_answer=A01_ANSWER,
                 general_answer=R01_ANSWER):
        self.fail = fail
        self.analytical_answer = analytical_answer
        self.general_answer = general_answer
        self.calls = []

    def __call__(self, selection, question, *, enable_audio,
                 auto_open_audio):
        self.calls.append({
            "selection": selection,
            "question": question,
            "enable_audio": enable_audio,
            "auto_open_audio": auto_open_audio,
        })
        if self.fail:
            raise RuntimeError("simulated pipeline failure")
        if "AWS Cost Allocation Policy" in question:
            return {
                "route": "general",
                "answer": self.general_answer,
                "fallback": False,
                **R01_EVIDENCE,
            }
        return {
            "route": "analytical",
            "answer": self.analytical_answer,
            "fallback": False,
            **A01_EVIDENCE,
        }


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class LiveOptInTests(unittest.TestCase):
    def test_live_execution_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "output"
            with self.assertRaises(ValueError) as caught:
                pilot.run_development_pilot(
                    output_dir=output_dir,
                    allow_live=False,
                    generated_at=FIXED_GENERATED_AT,
                )
            self.assertIn("allow_live=True", str(caught.exception))
            self.assertFalse(output_dir.exists())

    def test_cli_requires_live_flag(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                self.assertRaises(SystemExit) as caught:
            pilot.main([])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--live", stderr.getvalue())


class DevelopmentPilotIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.dataset = load_dataset(pilot.DEFAULT_DATASET)
        self.by_id = {case.case_id: case for case in self.dataset.cases}

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, pipeline):
        return pilot.run_development_pilot(
            output_dir=self.tmp / "pilot",
            pipeline=pipeline,
            generated_at=FIXED_GENERATED_AT,
        )

    def test_selects_only_dev_a01_and_dev_r01_through_run_baseline(self):
        pipeline = FakePipeline()
        summary = self._run(pipeline)

        self.assertEqual(pilot.PILOT_CASE_IDS, ("DEV-A01", "DEV-R01"))
        self.assertEqual(
            [call["question"] for call in pipeline.calls],
            [self.by_id["DEV-A01"].question,
             self.by_id["DEV-R01"].question],
        )
        for call in pipeline.calls:
            self.assertEqual(
                call["selection"],
                {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2},
            )
            self.assertIs(call["enable_audio"], False)
            self.assertIs(call["auto_open_audio"], False)

        self.assertEqual(summary["selected_case_ids"],
                         ["DEV-A01", "DEV-R01"])
        self.assertEqual(
            summary["runtime_entry_point"],
            "operator_runtime.baseline.run_baseline",
        )
        self.assertTrue(summary["fixture_scope_verification"]["passed"])

        raw = load_json(self.tmp / "pilot" / "raw_answers.json")
        self.assertEqual(len(raw["cases"]), 2)
        self.assertEqual(
            raw["selected_case_ids"], ["DEV-A01", "DEV-R01"])
        self.assertEqual(
            [case["case_id"] for case in raw["cases"]],
            ["DEV-A01", "DEV-R01"],
        )
        self.assertEqual({case["split"] for case in raw["cases"]},
                         {"development"})

        a01, r01 = raw["cases"]
        self.assertEqual(a01["answer"], A01_ANSWER)
        self.assertEqual(a01["route"], "analytical")
        self.assertEqual(a01["status"], "answered")
        self.assertEqual(a01["evidence"], A01_EVIDENCE)
        self.assertIsNone(a01["error"])
        self.assertTrue(a01["run_id"])
        self.assertGreaterEqual(a01["latency_ms"], 0)

        self.assertEqual(r01["answer"], R01_ANSWER)
        self.assertEqual(r01["route"], "general")
        self.assertEqual(r01["status"], "answered")
        self.assertEqual(r01["evidence"], R01_EVIDENCE)
        self.assertIsNone(r01["error"])
        self.assertTrue(r01["run_id"])
        self.assertGreaterEqual(r01["latency_ms"], 0)

        report = load_json(self.tmp / "pilot" / "evaluation_report.json")
        evaluated_ids = [
            evaluation["case_id"]
            for evaluation in report["case_evaluations"]
            if evaluation["status"] != "not_evaluated"
        ]
        self.assertEqual(evaluated_ids, ["DEV-A01", "DEV-R01"])
        self.assertTrue(all(
            evaluation["status"] == "not_evaluated"
            for evaluation in report["case_evaluations"]
            if evaluation["split"] == "held_out"
        ))

    def test_captures_failed_runtime_error_status_and_latency(self):
        summary = self._run(FakePipeline(fail=True))
        raw = load_json(self.tmp / "pilot" / "raw_answers.json")
        report = load_json(self.tmp / "pilot" / "evaluation_report.json")

        for capture in raw["cases"]:
            self.assertEqual(capture["status"], "failed")
            self.assertEqual(capture["route"], "error")
            self.assertEqual(capture["answer"], pilot.SAFE_ERROR)
            self.assertEqual(capture["error"], pilot.SAFE_ERROR)
            self.assertGreaterEqual(capture["latency_ms"], 0)
        self.assertEqual([case["error"] for case in summary["cases"]],
                         [pilot.SAFE_ERROR, pilot.SAFE_ERROR])

        by_id = {ce["case_id"]: ce for ce in report["case_evaluations"]}
        for case_id in pilot.PILOT_CASE_IDS:
            evaluation = by_id[case_id]
            self.assertEqual(evaluation["status"], "fail")
            self.assertIn("system_error", evaluation["notes"])

    def test_preserves_raw_answers_for_human_semantic_evaluation(self):
        raw_answer = "  " + A01_ANSWER + "\n"
        self._run(FakePipeline(analytical_answer=raw_answer))

        raw = load_json(self.tmp / "pilot" / "raw_answers.json")
        self.assertEqual(raw["cases"][0]["answer"], raw_answer)
        claims = raw["cases"][0]["extracted_claims"]
        self.assertEqual(len(claims), 3)
        for claim in claims:
            for binding in ("fact_id", "entity_type", "entity_value",
                            "metric", "scope", "period", "rank", "sign"):
                self.assertIsNone(claim[binding])

        human = load_json(
            self.tmp / "pilot" / "human_semantic_evaluation.json")
        self.assertEqual(human["status"], "awaiting_human_labels")
        self.assertEqual([item["case_id"] for item in human["items"]],
                         ["DEV-A01", "DEV-R01"])
        for item, capture in zip(human["items"], raw["cases"]):
            case = self.by_id[item["case_id"]]
            self.assertEqual(item["raw_answer"], capture["answer"])
            self.assertEqual(item["question"], case.question)
            self.assertEqual(item["reference_answer"], case.reference_answer)
            self.assertEqual(item["acceptance_criteria"],
                             case.acceptance_criteria)
            self.assertEqual(item["human"], {
                "correctness": None,
                "completeness": None,
                "faithfulness": None,
                "rater": None,
                "notes": None,
            })

    def test_reports_unavailable_metrics_without_fabricating_scores(self):
        summary = self._run(FakePipeline())
        report = load_json(self.tmp / "pilot" / "evaluation_report.json")

        report_unavailable = " | ".join(report["unavailable_metrics"])
        self.assertIn("semantic_scores", report_unavailable)
        self.assertIn("retrieval_metrics", report_unavailable)

        unavailable = " | ".join(summary["unavailable_metrics"])
        for metric in ("semantic_scores", "human_semantic_evaluation",
                       "retrieval_metrics", "emitted_citations",
                       "token_usage", "cost_usd"):
            self.assertIn(metric, unavailable)

        by_id = {ce["case_id"]: ce for ce in report["case_evaluations"]}
        for case_id in pilot.PILOT_CASE_IDS:
            evaluation = by_id[case_id]
            self.assertEqual(evaluation["semantic"]["source"],
                             "unavailable")
            self.assertIsNone(evaluation["semantic"]["correctness"])
            self.assertEqual(evaluation["retrieval_metrics"], [])
            self.assertIsNone(evaluation["citation_evaluation"])
            self.assertNotEqual(evaluation["status"], "pass")

        a01_checks = {
            check["fact_id"]: check["status"]
            for check in by_id["DEV-A01"]["fact_checks"]
        }
        self.assertEqual(
            a01_checks["total_product_actual_cost"], "incomplete_binding")

        gates = {gate["id"]: gate["status"]
                 for gate in report["evaluator_gates"]["gates"]}
        self.assertEqual(gates["adversarial_detection"], "not_evaluated")


class FixtureScopeTests(unittest.TestCase):
    def test_fixture_scope_verifies_no_held_out_references(self):
        dataset = load_dataset(pilot.DEFAULT_DATASET)
        scope = pilot.verify_fixture_scope(dataset)

        self.assertTrue(scope["passed"])
        self.assertEqual(scope["held_out_case_ids_referenced"], [])
        self.assertEqual(
            scope["fixtures"]["adversarial_development"]["split"],
            "development")
        self.assertEqual(
            scope["fixtures"]["judge_calibration"]["split"],
            "development")
        self.assertEqual(
            scope["fixtures"]["judge_validation"]["split"],
            "development")
        self.assertTrue(
            scope["fixtures"]["judge_calibration"][
                "labels_are_placeholders"])
        self.assertTrue(
            scope["fixtures"]["judge_validation"][
                "labels_are_placeholders"])
        self.assertTrue(scope["judge_calibration_validation_disjoint"])

    def test_fixture_scope_rejects_held_out_benchmark_use(self):
        dataset = load_dataset(pilot.DEFAULT_DATASET)
        for filename in ("adversarial_development.json",
                         "judge_calibration.json"):
            with self.subTest(filename=filename), \
                    tempfile.TemporaryDirectory() as tmp:
                fixtures_dir = Path(tmp) / "fixtures"
                shutil.copytree(pilot.DEFAULT_FIXTURES_DIR, fixtures_dir)
                target = fixtures_dir / filename
                payload = load_json(target)
                payload["items"][0]["case_id"] = "HELD-A01"
                if filename == "adversarial_development.json":
                    payload["items"][0]["answer"]["case_id"] = "HELD-A01"
                target.write_text(json.dumps(payload, ensure_ascii=False),
                                  encoding="utf-8")
                with self.assertRaises(ValueError):
                    pilot.verify_fixture_scope(dataset, fixtures_dir)


if __name__ == "__main__":
    unittest.main()
