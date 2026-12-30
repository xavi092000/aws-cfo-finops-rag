"""Compliance-review tests for Evaluation Framework v2 (TDD red phase).

Covers the eleven correction points raised after provisional acceptance:

* R1  incorrect optional facts fail the factual safety gate; omitted
      optional facts stay acceptable.
* R2  runtime/system errors produce an overall FAIL verdict.
* R3  missing mandatory route information prevents a PASS verdict.
* R4  missing mandatory semantic evaluations produce an INCOMPLETE
      verdict (new ``CaseStatus.INCOMPLETE``).
* R5  critical adversarial false positives are zero on the defined
      suite, and critical detection has zero tolerance (threshold 1.0,
      not 0.8 / 20%).
* R6  placeholder judge labels or MAE alone never constitute
      calibration; sample size + real labels + per-dimension MAE are
      all required.
* R7  judge calibration and one-shot validation stay entirely separate
      from the final agent held-out benchmark.
* R8  retrieved passages, emitted citations and actual semantic
      support remain three distinct layers.
* R9  claim extraction from runtime text never fabricates missing
      bindings and never flags verifiable values as fabrication.
* R10 stage-level retrieval telemetry is captured for future Optuna
      experiments without importing Optuna.
* R11 reproducible dependency management for Pydantic v2 is documented
      and machine-checked.

No paid APIs, no AWS, no live evaluation, no Optuna, no network.
"""
import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from evaluation_framework.contracts import (
    AnswerClaim,
    CaseStatus,
    EmittedCitation,
    GoldenDataset,
    RetrievalResult,
    SemanticLabel,
    Split,
    StageTelemetry,
)
from evaluation_framework.evaluation import (
    build_report,
    evaluate_case,
    false_positive_suite,
    oracle_answer,
    oracle_claims,
)
from evaluation_framework.extraction import extract_claims
from evaluation_framework.experiment import ExperimentError, run_experiment
from evaluation_framework.fixtures import (
    check_judge_fixture_separation,
    load_adversarial_fixture,
    load_judge_calibration_fixture,
    load_judge_validation_fixture,
)
from evaluation_framework.judge import (
    MIN_CALIBRATION_ITEMS,
    MIN_VALIDATION_ITEMS,
    calibrate_judge,
    validate_judge,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
FIXTURES_DIR = REPO_ROOT / "evaluations" / "fixtures"
GENERATED_AT = "2026-12-22T00:00:00+00:00"

HUMAN = SemanticLabel(correctness=5, completeness=5, faithfulness=5,
                      rater="compliance-test")


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


def get_case(dataset, case_id):
    return next(case for case in dataset.cases if case.case_id == case_id)


def rules_of(evaluation):
    return {v.rule.value for v in evaluation.prohibited_violations}


class OptionalFactSafetyGateTests(unittest.TestCase):
    """R1: incorrect optional facts must fail; omissions stay OK."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_incorrect_optional_fact_fails_case(self):
        case = get_case(self.dataset, "DEV-A03")
        optional = case.optional_facts[0]
        claims = oracle_claims(case) + [
            AnswerClaim.model_validate({
                "claim_id": "wrong-optional",
                "fact_id": optional.fact_id,
                "value": "definitely-not-the-answer",
            })]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("optional_facts_incorrect", evaluation.notes)
        check = next(c for c in evaluation.fact_checks
                     if c.fact_id == optional.fact_id)
        self.assertEqual(check.required, False)

    def test_omitted_optional_fact_stays_acceptable(self):
        case = get_case(self.dataset, "DEV-A03")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=HUMAN)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertNotIn("optional_facts_incorrect", evaluation.notes)
        optional_check = next(
            c for c in evaluation.fact_checks
            if c.fact_id == case.optional_facts[0].fact_id)
        self.assertEqual(optional_check.status.value, "not_claimed")

    def test_incorrect_optional_binding_mismatch_fails_case(self):
        case = get_case(self.dataset, "DEV-A03")
        optional = case.optional_facts[0]
        claims = [
            claim.model_copy(update={"scope": "internal"})
            if claim.fact_id == optional.fact_id else claim
            for claim in oracle_claims(case) + [
                AnswerClaim.model_validate({
                    "claim_id": "opt",
                    "fact_id": optional.fact_id,
                    "value": str(optional.value),
                })]]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("optional_facts_incorrect", evaluation.notes)


class SystemErrorVerdictTests(unittest.TestCase):
    """R2: runtime/system errors must produce an overall FAIL."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_system_error_is_fail_not_not_evaluated(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"system_error": True})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("system_error", evaluation.notes)

    def test_no_answer_still_not_evaluated(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, None)
        self.assertIs(evaluation.status, CaseStatus.NOT_EVALUATED)

    def test_report_counts_system_errors_as_failures(self):
        answers = {
            "DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01"))
            .model_copy(update={"system_error": True}),
        }
        report = build_report(self.dataset, answers, generated_at=GENERATED_AT)
        self.assertEqual(report.aggregates["cases_fail"], 1)
        self.assertEqual(report.aggregates["cases_not_evaluated"], 19)


class RouteCompletenessTests(unittest.TestCase):
    """R3: missing mandatory route info must prevent PASS."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_missing_route_fails_gate_case(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"route": None})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertFalse(evaluation.route_gate_passed)
        self.assertIn("route_not_reported", evaluation.notes)

    def test_missing_route_on_non_gate_case_does_not_fail(self):
        case = get_case(self.dataset, "DEV-U01")
        answer = oracle_answer(case).model_copy(update={"route": None})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN)
        self.assertIsNone(evaluation.route_gate_passed)
        self.assertIs(evaluation.status, CaseStatus.PASS)

    def test_reported_route_still_gates(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"route": "general"})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertFalse(evaluation.route_gate_passed)


class SemanticCompletenessTests(unittest.TestCase):
    """R4: missing mandatory semantic evaluations -> INCOMPLETE."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_incomplete_status_exists(self):
        self.assertIn("incomplete", {s.value for s in CaseStatus})
        self.assertIs(CaseStatus.INCOMPLETE.value, "incomplete")

    def test_perfect_answer_without_semantic_labels_is_incomplete(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, oracle_answer(case))
        self.assertIs(evaluation.status, CaseStatus.INCOMPLETE)
        self.assertIn("semantic_evaluation_missing", evaluation.notes)

    def test_human_labels_upgrade_to_pass(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=HUMAN)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertNotIn("semantic_evaluation_missing", evaluation.notes)

    def test_failure_takes_precedence_over_incomplete(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"behavior": "abstain"})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)

    def test_report_counts_incomplete_cases(self):
        answers = {"DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01"))}
        report = build_report(self.dataset, answers, generated_at=GENERATED_AT)
        self.assertEqual(report.aggregates["cases_incomplete"], 1)
        self.assertEqual(report.aggregates["cases_pass"], 0)

    def test_build_report_accepts_human_labels(self):
        answers = {"DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01"))}
        report = build_report(self.dataset, answers, generated_at=GENERATED_AT,
                              human_labels={"DEV-A01": HUMAN})
        self.assertEqual(report.aggregates["cases_pass"], 1)
        self.assertEqual(report.aggregates["cases_incomplete"], 0)


class AdversarialFalsePositiveTests(unittest.TestCase):
    """R5: zero critical false positives, zero-tolerance detection."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_false_positive_suite_produces_no_flags(self):
        suite = false_positive_suite(self.dataset)
        self.assertGreaterEqual(len(suite), 40)  # 20 cases x >=2 variants
        flagged = []
        for label, case, answer in suite:
            evaluation = evaluate_case(case, answer)
            if evaluation.prohibited_violations:
                flagged.append((label, case.case_id,
                                [(v.rule.value, v.prohibited_id)
                                 for v in evaluation.prohibited_violations]))
            if evaluation.citation_evaluation is not None and \
                    evaluation.citation_evaluation.unsupported_count:
                flagged.append((label, case.case_id, "unsupported_citation"))
        self.assertEqual(flagged, [])

    def test_report_carries_zero_false_positive_gate(self):
        report = build_report(self.dataset, {}, generated_at=GENERATED_AT)
        gate = next(g for g in report.evaluator_gates.gates
                    if g.id == "adversarial_false_positive_rate")
        self.assertIs(gate.status, CaseStatus.PASS)
        self.assertEqual(gate.measured, 0.0)
        self.assertEqual(gate.threshold, 0.0)

    def test_detection_threshold_is_zero_tolerance(self):
        from evaluation_framework.evaluation import (
            ADVERSARIAL_DETECTION_THRESHOLD)
        self.assertEqual(ADVERSARIAL_DETECTION_THRESHOLD, 1.0)

    def test_partial_detection_fails_the_gate(self):
        report = build_report(self.dataset, {}, generated_at=GENERATED_AT,
                              adversarial_detections=[True, True, False])
        gate = next(g for g in report.evaluator_gates.gates
                    if g.id == "adversarial_detection")
        self.assertIs(gate.status, CaseStatus.FAIL)
        self.assertAlmostEqual(gate.measured, 2 / 3)

    def test_all_fixture_items_are_critical(self):
        fixture = load_adversarial_fixture(
            FIXTURES_DIR / "adversarial_development.json")
        self.assertTrue(all(item.critical for item in fixture.items))

    def test_oracle_answers_never_flagged(self):
        for case in self.dataset.cases:
            with self.subTest(case=case.case_id):
                evaluation = evaluate_case(case, oracle_answer(case))
                self.assertEqual(evaluation.prohibited_violations, [])


class JudgeCalibrationSufficiencyTests(unittest.TestCase):
    """R6: placeholders and MAE alone are never sufficient."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = load_judge_calibration_fixture(
            FIXTURES_DIR / "judge_calibration.json")
        cls.pairs = [(item.human, item.judge) for item in cls.fixture.items]

    def test_shipped_fixture_is_marked_placeholder_and_never_passes(self):
        report = calibrate_judge(
            self.pairs,
            labels_are_placeholders=self.fixture.labels_are_placeholders)
        self.assertTrue(report.labels_are_placeholders)
        self.assertFalse(report.passed)
        self.assertTrue(any("placeholder" in reason
                            for reason in report.reasons))

    def test_perfect_mae_with_placeholder_labels_still_fails(self):
        pairs = [(h, JudgeVerdictLike(h)) for h, _ in self.pairs]
        report = calibrate_judge(pairs, labels_are_placeholders=True)
        self.assertEqual(report.overall_mae, 0.0)
        self.assertFalse(report.passed)

    def test_real_labels_with_enough_items_and_good_mae_passes(self):
        pairs = [(h, JudgeVerdictLike(h)) for h, _ in self.pairs]
        report = calibrate_judge(pairs, labels_are_placeholders=False)
        self.assertTrue(report.passed)
        self.assertEqual(report.reasons, [])
        self.assertGreaterEqual(report.items, MIN_CALIBRATION_ITEMS)

    def test_too_few_real_labels_fail_even_with_perfect_mae(self):
        pairs = [(h, JudgeVerdictLike(h)) for h, _ in self.pairs[:2]]
        report = calibrate_judge(pairs, labels_are_placeholders=False)
        self.assertFalse(report.passed)
        self.assertTrue(any("insufficient_items" in reason
                            for reason in report.reasons))

    def test_bad_judge_with_real_labels_fails_on_dimension_mae(self):
        from evaluation_framework.contracts import JudgeVerdict
        pairs = [(h, JudgeVerdict(judge_id="bad", correctness=1.0,
                                  completeness=1.0, faithfulness=1.0))
                 for h, _ in self.pairs]
        report = calibrate_judge(pairs, labels_are_placeholders=False)
        self.assertFalse(report.passed)
        self.assertTrue(any("dimension_mae" in reason
                            for reason in report.reasons))

    def test_validation_uses_its_own_minimum_and_placeholder_rules(self):
        fixture = load_judge_validation_fixture(
            FIXTURES_DIR / "judge_validation.json")
        pairs = [(item.human, item.judge) for item in fixture.items]
        report = validate_judge(
            pairs, labels_are_placeholders=fixture.labels_are_placeholders)
        self.assertFalse(report.passed)
        self.assertTrue(any("placeholder" in reason
                            for reason in report.reasons))
        self.assertGreaterEqual(report.items, MIN_VALIDATION_ITEMS)


class JudgeBenchmarkSeparationTests(unittest.TestCase):
    """R7: judge fixtures stay entirely separate from the agent
    held-out benchmark."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.calibration = load_judge_calibration_fixture(
            FIXTURES_DIR / "judge_calibration.json")
        cls.validation = load_judge_validation_fixture(
            FIXTURES_DIR / "judge_validation.json")

    def test_both_fixtures_use_development_cases_only(self):
        self.assertIs(self.calibration.split, Split.DEVELOPMENT)
        self.assertIs(self.validation.split, Split.DEVELOPMENT)
        by_id = {c.case_id: c for c in self.dataset.cases}
        for fixture in (self.calibration, self.validation):
            for item in fixture.items:
                self.assertIs(by_id[item.case_id].split, Split.DEVELOPMENT)

    def test_calibration_and_validation_case_sets_are_disjoint(self):
        calibration_ids = {i.case_id for i in self.calibration.items}
        validation_ids = {i.case_id for i in self.validation.items}
        self.assertEqual(calibration_ids & validation_ids, set())
        check_judge_fixture_separation(self.calibration, self.validation,
                                       self.dataset)

    def test_separation_checker_rejects_overlap(self):
        overlapping = self.validation.model_copy(deep=True)
        overlapping.items[0].case_id = self.calibration.items[0].case_id
        with self.assertRaises(ValueError):
            check_judge_fixture_separation(self.calibration, overlapping,
                                           self.dataset)

    def test_validation_report_is_one_shot_and_separate(self):
        pairs = [(i.human, i.judge) for i in self.validation.items]
        report = validate_judge(
            pairs, labels_are_placeholders=self.validation.labels_are_placeholders)
        self.assertIs(report.split, Split.DEVELOPMENT)
        self.assertTrue(report.one_shot)
        self.assertTrue(report.separate_from_agent_benchmark)
        self.assertIn("do not", report.note.lower())

    def test_validate_judge_rejects_agent_benchmark_split(self):
        pairs = [(i.human, i.judge) for i in self.validation.items]
        with self.assertRaises(ValueError):
            validate_judge(pairs, split=Split.HELD_OUT,
                           labels_are_placeholders=False)

    def test_report_never_auto_loads_judge_fixtures(self):
        answers = {"DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01"))}
        report = build_report(self.dataset, answers, generated_at=GENERATED_AT)
        sources = {ce.semantic.source.value
                   for ce in report.case_evaluations if ce.semantic}
        self.assertNotIn("llm_judge", sources)
        joined = " | ".join(report.unavailable_metrics)
        self.assertIn("semantic_scores", joined)


class ThreeLayerSeparationTests(unittest.TestCase):
    """R8: retrieved passages, emitted citations and semantic support
    are three distinct layers."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_retrieval_citation_and_claim_support_are_distinct(self):
        case = get_case(self.dataset, "DEV-R01")
        payload = oracle_answer(case).model_dump()
        payload["retrieval"] = [{"stage": "bm25", "case_id": "DEV-R01",
                                 "items": [{"doc_id": "8", "rank": 1},
                                           {"doc_id": "77", "rank": 2}]}]
        payload["citations"] = [{"source_file":
                                 "data/general_questions/06_aws_cost_allocation_policy.md",
                                 "chunk_id": 1, "corpus_index": 8}]
        from evaluation_framework.contracts import SubmittedAnswer
        answer = SubmittedAnswer.model_validate(payload)
        evaluation = evaluate_case(case, answer)

        # Layer 1: retrieved candidates (never citations).
        self.assertEqual(len(evaluation.retrieval_metrics), 1)
        retrieved_ids = {item.doc_id
                         for result in answer.retrieval
                         for item in result.items}
        self.assertEqual(retrieved_ids, {"8", "77"})

        # Layer 2: emitted citations with locator-level support.
        self.assertIsNotNone(evaluation.citation_evaluation)
        emitted = {c.corpus_index
                   for c in evaluation.citation_evaluation.citations}
        self.assertEqual(emitted, {8})  # doc 77 retrieved but not emitted
        self.assertNotIn(77, emitted)

        # Layer 3: actual semantic support of claims by the answer text.
        self.assertTrue(evaluation.claim_support)
        for support in evaluation.claim_support:
            self.assertIn(support.support,
                          ("supported", "unsupported", "not_assessed"))

    def test_claim_support_types_are_separate_contracts(self):
        from evaluation_framework.contracts import ClaimSupport
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, oracle_answer(case))
        self.assertTrue(evaluation.claim_support)
        for support in evaluation.claim_support:
            self.assertIsInstance(support, ClaimSupport)
            self.assertIsInstance(support.claim_id, str)

    def test_semantic_support_independent_of_citations(self):
        case = get_case(self.dataset, "DEV-A01")
        no_citations = oracle_answer(case).model_copy(update={
            "citations": [], "retrieval": []})
        evaluation = evaluate_case(case, no_citations, human_labels=HUMAN)
        self.assertIsNone(evaluation.citation_evaluation)
        self.assertTrue(evaluation.claim_support)
        self.assertIs(evaluation.status, CaseStatus.PASS)

    def test_unsupported_citation_does_not_change_claim_support(self):
        case = get_case(self.dataset, "DEV-R01")
        ghost = oracle_answer(case).model_copy(update={
            "citations": [{"source_file": "ghost.md", "chunk_id": 9}]})
        evaluation = evaluate_case(case, ghost)
        self.assertEqual(evaluation.citation_evaluation.unsupported_count, 1)
        self.assertTrue(evaluation.claim_support)


class ClaimExtractionTests(unittest.TestCase):
    """R9: extraction never fabricates bindings, never flags
    verifiable values as fabrication."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_extraction_never_fabricates_bindings(self):
        text = ("Total product actual cost was $16,514.51 and Bedrock "
                "accounted for 82.99% of spend.")
        claims = extract_claims(text, case_id="DEV-A01")
        self.assertTrue(claims)
        for claim in claims:
            self.assertIsNone(claim.fact_id)
            self.assertIsNone(claim.entity_type)
            self.assertIsNone(claim.entity_value)
            self.assertIsNone(claim.metric)
            self.assertIsNone(claim.scope)
            self.assertIsNone(claim.period)
            self.assertIsNone(claim.rank)
            self.assertIsNone(claim.sign)
            self.assertIn(claim.unit.value, ("USD", "percent"))

    def test_extraction_is_deterministic_and_offline(self):
        text = "Costs were $1,000.00 then $2,500.50 (10.5% and 20.25%)."
        first = [c.model_dump() for c in extract_claims(text, case_id="DEV-A01")]
        second = [c.model_dump() for c in extract_claims(text, case_id="DEV-A01")]
        self.assertEqual(first, second)

    def test_extracted_correct_values_are_never_flagged(self):
        case = get_case(self.dataset, "DEV-A01")
        text = ("Total product actual cost was $16,514.51; the top service "
                "cost $13,704.61, a share of 82.99%.")
        claims = extract_claims(text, case_id=case.case_id)
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN)
        self.assertEqual(evaluation.prohibited_violations, [])
        self.assertNotIn("unsupported_value_claim", rules_of(evaluation))

    def test_extracted_fabricated_value_is_still_flagged(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = extract_claims("Azure spend was $1,234.56.",
                                case_id=case.case_id)
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN)
        self.assertIn("unsupported_value_claim", rules_of(evaluation))

    def test_extraction_output_links_as_incomplete_binding(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = extract_claims("The total was $16,514.51.",
                                case_id=case.case_id)
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN)
        total = next(c for c in evaluation.fact_checks
                     if c.fact_id == "total_product_actual_cost")
        # verifiable but unbound: never credited as correct, never
        # flagged as fabrication
        self.assertEqual(total.status.value, "incomplete_binding")
        self.assertTrue(any(issue.endswith(":missing")
                            for issue in total.binding_issues))


class StageTelemetryTests(unittest.TestCase):
    """R10: stage-level telemetry captured for future Optuna runs."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def _config(self, **overrides):
        from evaluation_framework.contracts import ExperimentConfig
        data = {"experiment_id": "exp-tel", "split": "development",
                "objective": "mrr", "k": 5, "stages": ["bm25", "semantic"]}
        data.update(overrides)
        return ExperimentConfig.model_validate(data)

    def _parameters(self):
        from evaluation_framework.contracts import ParameterConfiguration
        return ParameterConfiguration.model_validate({
            "config_id": "p1",
            "retrieval": {"bm25_weight": 0.5, "semantic_weight": 0.5},
        })

    def _stage_result(self):
        return {"stage": "bm25", "case_id": "DEV-R01",
                "items": [{"doc_id": "8", "rank": 1, "score": 1.0}]}

    def test_telemetry_contract_validates(self):
        tel = StageTelemetry(stage="bm25", case_id="DEV-R01",
                             latency_ms=12.5, candidate_count=40,
                             params={"top_k": 10})
        self.assertEqual(tel.candidate_count, 40)
        with self.assertRaises(ValidationError):
            StageTelemetry(stage="bm25", case_id="DEV-R01",
                           latency_ms=-1.0, candidate_count=1)
        with self.assertRaises(ValidationError):
            StageTelemetry(stage="bm25", case_id="DEV-R01",
                           latency_ms=1.0, candidate_count=-1)

    def test_run_experiment_records_telemetry(self):
        telemetry = [StageTelemetry(stage="bm25", case_id="DEV-R01",
                                    latency_ms=12.5, candidate_count=3,
                                    params={"top_k": 10})]
        result = run_experiment(self._config(), self._parameters(),
                                [self._stage_result()], dataset=self.dataset,
                                telemetry=telemetry)
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.stage_telemetry), 1)
        self.assertEqual(result.stage_telemetry[0].latency_ms, 12.5)
        self.assertNotIn("optuna", sys.modules)

    def test_telemetry_rejects_held_out_cases(self):
        telemetry = [StageTelemetry(stage="bm25", case_id="HELD-R01",
                                    latency_ms=1.0, candidate_count=1)]
        with self.assertRaises(ExperimentError):
            run_experiment(self._config(), self._parameters(),
                           [self._stage_result()], dataset=self.dataset,
                           telemetry=telemetry)

    def test_telemetry_rejects_unknown_cases(self):
        telemetry = [StageTelemetry(stage="bm25", case_id="DEV-Z99",
                                    latency_ms=1.0, candidate_count=1)]
        with self.assertRaises(ExperimentError):
            run_experiment(self._config(), self._parameters(),
                           [self._stage_result()], dataset=self.dataset,
                           telemetry=telemetry)


class DependencyManagementTests(unittest.TestCase):
    """R11: reproducible Pydantic v2 dependency management."""

    def test_requirements_evaluation_file_exists_and_pins_pydantic(self):
        path = REPO_ROOT / "requirements-evaluation.txt"
        self.assertTrue(path.exists(),
                        "requirements-evaluation.txt must document the "
                        "evaluation framework dependencies")
        content = path.read_text(encoding="utf-8")
        self.assertIn("pydantic==", content)

    def test_pin_matches_installed_pydantic(self):
        import importlib.metadata as metadata
        path = REPO_ROOT / "requirements-evaluation.txt"
        pins = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "==" in line:
                name, version = line.split("==", 1)
                pins[name.strip().lower()] = version.strip()
        self.assertIn("pydantic", pins)
        self.assertEqual(pins["pydantic"], metadata.version("pydantic"))
        # transitive pins must match the environment too
        for name in ("pydantic-core", "annotated-types", "typing-extensions",
                     "typing-inspection"):
            if name in pins:
                self.assertEqual(pins[name], metadata.version(name),
                                 f"{name} pin drifted from installed version")

    def test_legacy_requirements_txt_lists_no_pydantic(self):
        legacy = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertNotIn("pydantic", legacy.lower())


class JudgeVerdictLike:
    """Helper: a judge verdict identical to a human label (MAE 0)."""

    def __init__(self, label):
        from evaluation_framework.contracts import JudgeVerdict
        self._verdict = JudgeVerdict(
            judge_id="test-judge",
            correctness=float(label.correctness),
            completeness=float(label.completeness),
            faithfulness=float(label.faithfulness))

    def __getattr__(self, name):
        return getattr(self._verdict, name)


if __name__ == "__main__":
    unittest.main()
