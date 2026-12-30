"""Backward-compatibility tests for Evaluation Framework v2.

Freezes the invariants that must never change:
* byte-level SHA-256 of both Golden Dataset files,
* canonical held-out case hash (via evaluations.calculate_ground_truth),
* dataset versions still parse under the v2 contracts,
* baseline runner vocabulary (PASS/FAIL/NOT_EVALUATED, METRIC_NAMES),
* the baseline adapter mapping (failed → system_error, error route → None),
* evaluation_framework never imports the legacy pipeline at module level.
"""
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

from evaluation_framework.contracts import (
    CaseStatus,
    ExpectedBehavior,
    ExpectedRoute,
    GoldenDataset,
)
from evaluation_framework.evaluation import answer_from_baseline_result
from evaluation_framework.validation import (
    HELD_OUT_CANONICAL_SHA256,
    V1_0_FILE_SHA256,
    V1_1_FILE_SHA256,
    canonical_cases_sha256,
    file_sha256,
    load_dataset,
    validate_dataset_integrity,
)
from evaluations.baseline_runner import (
    FAIL,
    METRIC_NAMES,
    NOT_EVALUATED,
    PASS,
)
from evaluations.calculate_ground_truth import (
    HELD_OUT_V1_0_CANONICAL_SHA256,
    canonical_cases_sha256 as legacy_canonical_cases_sha256,
)
from operator_runtime.baseline import BaselineResult

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1.json"
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class FrozenDatasetHashTests(unittest.TestCase):
    def test_v1_0_file_hash_unchanged(self):
        self.assertEqual(file_sha256(V1_PATH), V1_0_FILE_SHA256)
        self.assertEqual(
            V1_0_FILE_SHA256,
            "da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1")

    def test_v1_1_file_hash_unchanged(self):
        self.assertEqual(file_sha256(V1_1_PATH), V1_1_FILE_SHA256)
        self.assertEqual(
            V1_1_FILE_SHA256,
            "48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9")

    def test_held_out_canonical_hash_unchanged_in_both_versions(self):
        self.assertEqual(HELD_OUT_CANONICAL_SHA256,
                         HELD_OUT_V1_0_CANONICAL_SHA256)
        for path in (V1_PATH, V1_1_PATH):
            cases = [case for case in load_json(path)["cases"]
                     if case["split"] == "held_out"]
            digest = canonical_cases_sha256(cases)
            self.assertEqual(digest, HELD_OUT_V1_0_CANONICAL_SHA256,
                             f"{path.name} held-out hash drifted")
            # the framework helper must agree with the legacy implementation
            self.assertEqual(digest, legacy_canonical_cases_sha256(cases))

    def test_both_dataset_versions_still_parse(self):
        v1 = load_dataset(V1_PATH)
        v1_1 = load_dataset(V1_1_PATH)
        self.assertEqual(v1.dataset_version, "1.0.0")
        self.assertEqual(v1_1.dataset_version, "1.1.0")
        self.assertEqual(len(v1.cases), 20)
        self.assertEqual(len(v1_1.cases), 20)
        self.assertIs(v1.cases[0].split, v1_1.cases[0].split)

    def test_validate_dataset_integrity_reports_all_checks_passed(self):
        for path in (V1_PATH, V1_1_PATH):
            report = validate_dataset_integrity(path)
            self.assertTrue(report["schema_valid"], path.name)
            self.assertTrue(report["file_hash_matches"], path.name)
            self.assertTrue(report["held_out_hash_matches"], path.name)
            self.assertTrue(report["all_passed"], path.name)
            self.assertEqual(report["held_out_canonical_sha256"],
                             HELD_OUT_V1_0_CANONICAL_SHA256)

    def test_integrity_detects_tampered_file(self):
        import tempfile
        payload = load_json(V1_1_PATH)
        payload["status"] = "tampered"
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False,
                encoding="utf-8") as handle:
            json.dump(payload, handle)
            tampered = Path(handle.name)
        try:
            report = validate_dataset_integrity(
                tampered, expected_file_sha256=V1_1_FILE_SHA256)
            self.assertFalse(report["file_hash_matches"])
            self.assertFalse(report["all_passed"])
            # the held-out cases are untouched: their hash still matches
            self.assertTrue(report["held_out_hash_matches"])
        finally:
            tampered.unlink()


class LegacyRunnerVocabularyTests(unittest.TestCase):
    def test_baseline_metric_names_unchanged(self):
        self.assertEqual(METRIC_NAMES, (
            "numerical_correctness",
            "route_correctness",
            "abstention",
            "clarification",
            "grounding",
            "system_error",
        ))

    def test_case_status_vocabulary_matches_baseline_runner(self):
        self.assertEqual(CaseStatus.PASS.value, PASS)
        self.assertEqual(CaseStatus.FAIL.value, FAIL)
        self.assertEqual(CaseStatus.NOT_EVALUATED.value, NOT_EVALUATED)
        values = {status.value for status in CaseStatus}
        # Legacy vocabulary is a subset; v2 adds 'incomplete'.
        self.assertTrue({PASS, FAIL, NOT_EVALUATED} <= values)
        self.assertEqual(values - {PASS, FAIL, NOT_EVALUATED},
                         {"incomplete"})


class BaselineAdapterTests(unittest.TestCase):
    def test_failed_run_becomes_system_error(self):
        result = BaselineResult(
            run_id="run-1", status="failed", route="error",
            answer="SAFE_ERROR: pipeline failure", latency_ms=12.5)
        answer = answer_from_baseline_result(result)
        self.assertTrue(answer.system_error)
        self.assertIsNone(answer.route)
        self.assertIs(answer.behavior, ExpectedBehavior.ABSTAIN)
        self.assertEqual(answer.latency_ms, 12.5)

    def test_error_route_maps_to_none(self):
        result = BaselineResult(
            run_id="run-2", status="answered", route="error",
            answer="something went wrong", latency_ms=3.0)
        answer = answer_from_baseline_result(result)
        self.assertIsNone(answer.route)
        self.assertFalse(answer.system_error)
        self.assertIs(answer.behavior, ExpectedBehavior.ANSWER)

    def test_answered_run_keeps_route_and_behavior(self):
        result = BaselineResult(
            run_id="run-3", status="answered", route="hybrid",
            answer="$16,514.51 total", latency_ms=4.0)
        answer = answer_from_baseline_result(result)
        self.assertIs(answer.route, ExpectedRoute.HYBRID)
        self.assertIs(answer.behavior, ExpectedBehavior.ANSWER)
        self.assertEqual(answer.claims, [])

    def test_abstained_run_maps_to_abstain_behavior(self):
        result = BaselineResult(
            run_id="run-4", status="abstained", route="general",
            answer="I cannot answer that.", latency_ms=2.0)
        answer = answer_from_baseline_result(result)
        self.assertIs(answer.behavior, ExpectedBehavior.ABSTAIN)
        self.assertIs(answer.route, ExpectedRoute.GENERAL)

    def test_system_error_answer_evaluates_as_fail(self):
        result = BaselineResult(
            run_id="run-5", status="failed", route="error",
            answer="SAFE_ERROR", latency_ms=1.0)
        answer = answer_from_baseline_result(result).model_copy(
            update={"case_id": "DEV-A01"})
        dataset = load_dataset(V1_1_PATH)
        case = next(c for c in dataset.cases if c.case_id == "DEV-A01")
        from evaluation_framework.evaluation import evaluate_case
        evaluation = evaluate_case(case, answer)
        # Runtime/system errors are failures, never verdict-free gaps.
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("system_error", evaluation.notes)

    def test_adapter_rejects_non_baseline_results(self):
        with self.assertRaises(TypeError):
            answer_from_baseline_result({"run_id": "not-a-result"})


class LegacyImportIsolationTests(unittest.TestCase):
    def test_framework_does_not_import_legacy_pipeline_at_module_level(self):
        code = "\n".join([
            "import sys",
            "import evaluation_framework",
            "import evaluation_framework.contracts",
            "import evaluation_framework.evaluation",
            "import evaluation_framework.experiment",
            "import evaluation_framework.fixtures",
            "import evaluation_framework.judge",
            "import evaluation_framework.retrieval",
            "import evaluation_framework.scoring",
            "import evaluation_framework.validation",
            "legacy = sorted(",
            "    m for m in sys.modules",
            "    if m == 'operator_runtime' or m.startswith('operator_runtime.')",
            "    or m == 'evaluations' or m.startswith('evaluations.'))",
            "print('CLEAN' if not legacy else 'BAD:' + ','.join(legacy))",
        ])
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=120)
        self.assertIn("CLEAN", completed.stdout,
                      f"stderr={completed.stderr}")

    def test_baseline_adapter_import_is_lazy(self):
        source = (REPO_ROOT / "evaluation_framework" /
                  "evaluation.py").read_text(encoding="utf-8")
        module_level = source.split("def answer_from_baseline_result")[0]
        self.assertNotIn("operator_runtime", module_level)


if __name__ == "__main__":
    unittest.main()
