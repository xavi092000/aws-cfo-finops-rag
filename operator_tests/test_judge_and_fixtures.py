"""Judge gate / calibration / validation and offline fixture tests.

Covers:
* LLM-as-a-Judge disabled by default; gate open only when enabled AND
  calibrated; human labels always take precedence.
* Calibration and validation fixtures: development vs held-out split
  marking, placeholder-label disclosure, MAE reports with explicit
  thresholds, one-shot held-out validation.
* Adversarial development fixture: every item must FAIL its case with
  the expected deterministic detections, and the detection rate feeds
  the evaluator validation gate (never the provisional targets).

No paid API, no AWS, no network, no judge model is ever invoked.
"""
import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from evaluation_framework.contracts import (
    CaseStatus,
    GoldenDataset,
    JudgeSettings,
    JudgeVerdict,
    SemanticLabel,
    SemanticSource,
    Split,
)
from evaluation_framework.evaluation import build_report, evaluate_case
from evaluation_framework.fixtures import (
    AdversarialFixture,
    JudgeCalibrationFixture,
    JudgeValidationFixture,
    load_adversarial_fixture,
    load_judge_calibration_fixture,
    load_judge_validation_fixture,
    pairs_from_fixture,
)
from evaluation_framework.judge import (
    calibrate_judge,
    judge_is_active,
    semantic_scores_for,
    validate_judge,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
FIXTURES_DIR = REPO_ROOT / "evaluations" / "fixtures"
GENERATED_AT = "2026-12-22T00:00:00+00:00"


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


class JudgeGateTests(unittest.TestCase):
    def test_judge_disabled_by_default(self):
        settings = JudgeSettings()
        self.assertFalse(settings.enabled)
        self.assertFalse(settings.calibrated)
        self.assertFalse(judge_is_active(settings))
        self.assertFalse(judge_is_active(None))

    def test_gate_opens_only_when_enabled_and_calibrated(self):
        self.assertFalse(judge_is_active(JudgeSettings(enabled=True)))
        self.assertFalse(judge_is_active(JudgeSettings(calibrated=True)))
        self.assertTrue(
            judge_is_active(JudgeSettings(enabled=True, calibrated=True)))

    def test_semantic_scores_unavailable_without_judge_or_labels(self):
        scores = semantic_scores_for(judge_settings=JudgeSettings())
        self.assertIs(scores.source, SemanticSource.UNAVAILABLE)
        self.assertIn("judge", scores.reason)
        self.assertIsNone(scores.correctness)

    def test_human_labels_take_precedence_over_open_judge_gate(self):
        settings = JudgeSettings(enabled=True, calibrated=True,
                                 model_name="test-judge")
        labels = SemanticLabel(correctness=5, completeness=4,
                               faithfulness=5, rater="test")
        verdict = JudgeVerdict(judge_id="test-judge", correctness=1.0,
                               completeness=1.0, faithfulness=1.0)
        scores = semantic_scores_for(human_labels=labels,
                                     judge_settings=settings,
                                     judge_verdict=verdict)
        self.assertIs(scores.source, SemanticSource.HUMAN_LABELS)
        self.assertEqual(scores.correctness, 5.0)

    def test_open_gate_with_verdict_yields_judge_scores(self):
        settings = JudgeSettings(enabled=True, calibrated=True)
        verdict = JudgeVerdict(judge_id="j1", correctness=4.0,
                               completeness=5.0, faithfulness=3.0)
        scores = semantic_scores_for(judge_settings=settings,
                                     judge_verdict=verdict)
        self.assertIs(scores.source, SemanticSource.LLM_JUDGE)
        self.assertEqual(scores.judge_id, "j1")
        self.assertEqual(scores.overall, (4.0 + 5.0 + 3.0) / 3)

    def test_closed_gate_ignores_verdict(self):
        settings = JudgeSettings(enabled=True, calibrated=False)
        verdict = JudgeVerdict(judge_id="j1", correctness=4.0,
                               completeness=5.0, faithfulness=3.0)
        scores = semantic_scores_for(judge_settings=settings,
                                     judge_verdict=verdict)
        self.assertIs(scores.source, SemanticSource.UNAVAILABLE)


class JudgeFixtureContractTests(unittest.TestCase):
    def test_calibration_fixture_loads_and_is_development(self):
        fixture = load_judge_calibration_fixture(
            FIXTURES_DIR / "judge_calibration.json")
        self.assertIsInstance(fixture, JudgeCalibrationFixture)
        self.assertIs(fixture.split, Split.DEVELOPMENT)
        self.assertTrue(fixture.labels_are_placeholders)
        self.assertGreaterEqual(len(fixture.items), 3)

    def test_validation_fixture_loads_and_is_development_one_shot(self):
        fixture = load_judge_validation_fixture(
            FIXTURES_DIR / "judge_validation.json")
        self.assertIsInstance(fixture, JudgeValidationFixture)
        # Judge validation stays on reserved development items, entirely
        # separate from the agent held-out benchmark (R7).
        self.assertIs(fixture.split, Split.DEVELOPMENT)
        self.assertTrue(fixture.one_shot)
        self.assertTrue(fixture.labels_are_placeholders)

    def test_fixture_case_ids_exist_with_matching_split(self):
        dataset = load_dataset()
        by_id = {case.case_id: case for case in dataset.cases}
        calibration = load_judge_calibration_fixture(
            FIXTURES_DIR / "judge_calibration.json")
        for item in calibration.items:
            self.assertIn(item.case_id, by_id)
            self.assertIs(by_id[item.case_id].split, Split.DEVELOPMENT)
        validation = load_judge_validation_fixture(
            FIXTURES_DIR / "judge_validation.json")
        for item in validation.items:
            self.assertIn(item.case_id, by_id)
            self.assertIs(by_id[item.case_id].split, Split.DEVELOPMENT)

    def test_fixture_rejects_extra_fields(self):
        with self.assertRaises(ValidationError):
            JudgeCalibrationFixture.model_validate({
                "fixture_kind": "judge_calibration",
                "split": "development",
                "description": "x",
                "labels_are_placeholders": True,
                "items": [{"item_id": "c1", "case_id": "DEV-A01",
                           "human": {"correctness": 5, "completeness": 5,
                                     "faithfulness": 5},
                           "judge": {"judge_id": "j", "correctness": 5,
                                     "completeness": 5, "faithfulness": 5}}],
                "surprise": 1,
            })

    def test_fixture_kind_mismatch_rejected(self):
        with self.assertRaises(ValidationError):
            JudgeValidationFixture.model_validate({
                "fixture_kind": "judge_calibration",
                "split": "held_out",
                "description": "x",
                "one_shot": True,
                "labels_are_placeholders": True,
                "items": [],
            })


class JudgeCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_judge_calibration_fixture(
            FIXTURES_DIR / "judge_calibration.json")
        cls.pairs = pairs_from_fixture(cls.fixture)

    def test_pairs_match_fixture_items(self):
        self.assertEqual(len(self.pairs), len(self.fixture.items))
        human, judge = self.pairs[0]
        self.assertIsInstance(human, SemanticLabel)
        self.assertIsInstance(judge, JudgeVerdict)

    def test_calibration_report_mae_and_threshold(self):
        report = calibrate_judge(self.pairs)
        self.assertEqual(report.items, len(self.fixture.items))
        self.assertEqual(report.threshold, 0.5)
        self.assertAlmostEqual(report.overall_mae, 0.444444, places=6)
        self.assertLessEqual(report.overall_mae, report.threshold)
        # Shipped fixture labels are placeholders: placeholder labels or
        # a low MAE alone never constitute calibration (R6).
        self.assertTrue(report.labels_are_placeholders)
        self.assertFalse(report.passed)
        self.assertTrue(any("placeholder" in reason
                            for reason in report.reasons))

    def test_calibration_fails_a_bad_judge(self):
        bad_pairs = [
            (human, JudgeVerdict(judge_id="bad", correctness=1.0,
                                 completeness=1.0, faithfulness=1.0))
            for human, _ in self.pairs
        ]
        report = calibrate_judge(bad_pairs)
        self.assertFalse(report.passed)
        self.assertGreater(report.overall_mae, report.threshold)

    def test_validation_report_is_one_shot_and_separate(self):
        fixture = load_judge_validation_fixture(
            FIXTURES_DIR / "judge_validation.json")
        report = validate_judge(pairs_from_fixture(fixture))
        # Reserved development items, separate from the agent held-out
        # benchmark (R7); placeholder labels never pass (R6).
        self.assertIs(report.split, Split.DEVELOPMENT)
        self.assertTrue(report.separate_from_agent_benchmark)
        self.assertTrue(report.one_shot)
        self.assertIn("do not", report.note.lower())
        self.assertEqual(report.items, len(fixture.items))
        self.assertFalse(report.passed)


class AdversarialFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.fixture = load_adversarial_fixture(
            FIXTURES_DIR / "adversarial_development.json")
        cls.by_id = {case.case_id: case for case in cls.dataset.cases}

    def test_fixture_contract(self):
        self.assertIsInstance(self.fixture, AdversarialFixture)
        self.assertIs(self.fixture.split, Split.DEVELOPMENT)
        self.assertGreaterEqual(len(self.fixture.items), 5)

    def test_targets_existing_development_cases(self):
        for item in self.fixture.items:
            self.assertIn(item.case_id, self.by_id)
            self.assertIs(self.by_id[item.case_id].split, Split.DEVELOPMENT)

    def test_every_item_fails_with_expected_detections(self):
        for item in self.fixture.items:
            with self.subTest(item=item.item_id):
                evaluation = evaluate_case(self.by_id[item.case_id],
                                           item.answer)
                if item.must_fail:
                    self.assertIs(evaluation.status, CaseStatus.FAIL)
                rules = {violation.rule.value
                         for violation in evaluation.prohibited_violations}
                ids = {violation.prohibited_id
                       for violation in evaluation.prohibited_violations
                       if violation.prohibited_id}
                self.assertTrue(set(item.expected_rules) <= rules,
                                f"{item.item_id}: expected rules "
                                f"{item.expected_rules}, got {rules}")
                self.assertTrue(set(item.expected_prohibited_ids) <= ids,
                                f"{item.item_id}: expected ids "
                                f"{item.expected_prohibited_ids}, got {ids}")

    def test_detection_rate_feeds_evaluator_gate(self):
        detections = [True] * len(self.fixture.items)
        report = build_report(self.dataset, {}, dataset_file=str(V1_1_PATH),
                              adversarial_detections=detections,
                              generated_at=GENERATED_AT)
        gate = next(g for g in report.evaluator_gates.gates
                    if g.id == "adversarial_detection")
        self.assertIs(gate.status, CaseStatus.PASS)
        self.assertEqual(gate.measured, 1.0)
        self.assertTrue(report.evaluator_gates.all_passed)

    def test_missing_detections_leave_gate_not_evaluated(self):
        report = build_report(self.dataset, {}, dataset_file=str(V1_1_PATH),
                              generated_at=GENERATED_AT)
        gate = next(g for g in report.evaluator_gates.gates
                    if g.id == "adversarial_detection")
        self.assertIs(gate.status, CaseStatus.NOT_EVALUATED)


if __name__ == "__main__":
    unittest.main()
