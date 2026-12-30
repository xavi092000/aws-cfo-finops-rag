"""Deterministic financial scoring tests for Evaluation Framework v2.

Covers: entity/value/unit/period/scope/rank/sign binding checks, tolerance
boundaries (USD ±0.05, percentage ±0.1 pp), behavior gates, prohibited-claim
deterministic detection with attribution, aggregation, report assembly,
evaluator validation gates vs. provisional agent targets, and the
disabled-by-default judge / human-label semantic path.

No paid API, no AWS, no network: every answer is constructed inline.
"""
import json
import unittest
from decimal import Decimal
from pathlib import Path

from evaluation_framework.contracts import (
    AnswerClaim,
    CaseStatus,
    ExpectedBehavior,
    FactCheckStatus,
    GoldenCase,
    GoldenDataset,
    JudgmentStatus,
    SemanticLabel,
    SemanticSource,
    Sign,
    SubmittedAnswer,
    ValidationGate,
)
from evaluation_framework.evaluation import (
    build_report,
    claim_from_fact,
    evaluate_case,
    oracle_answer,
    oracle_claims,
)
from evaluation_framework.scoring import check_fact

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"

#: PASS requires a mandatory semantic evaluation (R4), so oracle-PASS
#: tests supply explicit human rubric labels.
HUMAN_LABEL = SemanticLabel(correctness=5, completeness=5,
                            faithfulness=5, rater="test")


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


def get_case(dataset, case_id):
    return next(case for case in dataset.cases if case.case_id == case_id)


class FactBindingTests(unittest.TestCase):
    """Unit tests of check_fact: bindings first, then tolerance."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.a01 = get_case(cls.dataset, "DEV-A01")
        cls.a03 = get_case(cls.dataset, "DEV-A03")
        cls.fact = next(f for f in cls.a01.required_facts
                        if f.fact_id == "total_product_actual_cost")
        cls.share = next(f for f in cls.a01.required_facts
                         if f.unit.value == "percent")
        cls.rank1 = next(f for f in cls.a03.required_facts
                         if f.fact_id == "rank_1_product_actual_cost")

    def test_numeric_value_at_tolerance_boundary_is_correct(self):
        claim = claim_from_fact(self.fact, value=Decimal("16514.56"))
        check = check_fact(self.fact, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.CORRECT)
        self.assertEqual(check.delta, Decimal("0.05"))
        self.assertEqual(check.tolerance_abs, Decimal("0.05"))

    def test_numeric_value_beyond_tolerance_is_incorrect(self):
        claim = claim_from_fact(self.fact, value=Decimal("16514.57"))
        check = check_fact(self.fact, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.INCORRECT)
        self.assertEqual(check.delta, Decimal("0.06"))

    def test_percent_tolerance_boundary(self):
        ok = check_fact(self.share,
                        claim_from_fact(self.share, value=Decimal("83.09")),
                        required=True)
        self.assertIs(ok.status, FactCheckStatus.CORRECT)
        bad = check_fact(self.share,
                         claim_from_fact(self.share, value=Decimal("83.10")),
                         required=True)
        self.assertIs(bad.status, FactCheckStatus.INCORRECT)
        self.assertEqual(bad.delta, Decimal("0.11"))

    def test_period_binding_mismatch(self):
        claim = claim_from_fact(
            self.fact, period={"label": "Week 4", "start": "2025-01-20",
                               "end": "2025-01-26"})
        check = check_fact(self.fact, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.BINDING_MISMATCH)
        self.assertTrue(any("period" in issue for issue in check.binding_issues))

    def test_scope_binding_mismatch(self):
        claim = claim_from_fact(self.fact, scope="internal")
        check = check_fact(self.fact, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.BINDING_MISMATCH)
        self.assertTrue(any("scope" in issue for issue in check.binding_issues))

    def test_entity_binding_mismatch(self):
        cost = next(f for f in self.a01.required_facts
                    if f.fact_id == "top_service_actual_cost")
        claim = claim_from_fact(cost, entity_value="S3")
        check = check_fact(cost, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.BINDING_MISMATCH)
        self.assertTrue(
            any("entity_value" in issue for issue in check.binding_issues))

    def test_missing_scope_is_incomplete_binding(self):
        claim = claim_from_fact(self.fact, scope=None)
        check = check_fact(self.fact, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.INCOMPLETE_BINDING)
        self.assertTrue(
            any("scope:missing" in issue for issue in check.binding_issues))

    def test_missing_claim_is_not_claimed(self):
        check = check_fact(self.fact, None, required=True)
        self.assertIs(check.status, FactCheckStatus.NOT_CLAIMED)
        self.assertTrue(check.required)

    def test_rank_binding_mismatch(self):
        claim = claim_from_fact(self.rank1, rank=2)
        check = check_fact(self.rank1, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.BINDING_MISMATCH)
        self.assertTrue(any("rank" in issue for issue in check.binding_issues))

    def test_sign_binding_mismatch(self):
        variance = next(f for f in get_case(self.dataset, "DEV-A04").required_facts
                        if f.fact_id == "signed_variance_actual_minus_allocated_budget")
        claim = claim_from_fact(variance, sign=Sign.NEGATIVE.value)
        check = check_fact(variance, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.BINDING_MISMATCH)

    def test_missing_sign_is_incomplete_binding(self):
        variance = next(f for f in get_case(self.dataset, "DEV-A04").required_facts
                        if f.fact_id == "signed_variance_actual_minus_allocated_budget")
        claim = claim_from_fact(variance, sign=None)
        check = check_fact(variance, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.INCOMPLETE_BINDING)

    def test_categorical_wrong_value_is_incorrect(self):
        top = next(f for f in self.a01.required_facts
                   if f.fact_id == "top_service")
        check = check_fact(top, claim_from_fact(top, value="S3"), required=True)
        self.assertIs(check.status, FactCheckStatus.INCORRECT)
        self.assertEqual(check.expected_value, "Bedrock")
        self.assertEqual(check.claimed_value, "S3")

    def test_categorical_case_insensitive_match(self):
        top = next(f for f in self.a01.required_facts
                   if f.fact_id == "top_service")
        check = check_fact(top, claim_from_fact(top, value=" bedrock "),
                           required=True)
        self.assertIs(check.status, FactCheckStatus.CORRECT)

    def test_text_list_unordered_set_match(self):
        case = get_case(self.dataset, "DEV-U01")
        fact = next(f for f in case.optional_facts
                    if f.fact_id == "known_aws_services_list")
        reversed_value = list(reversed(fact.value))
        check = check_fact(fact, claim_from_fact(fact, value=reversed_value),
                           required=False)
        self.assertIs(check.status, FactCheckStatus.CORRECT)

    def test_ordered_text_requires_exact_order(self):
        case = get_case(self.dataset, "DEV-R01")
        fact = next(f for f in case.required_facts
                    if f.kind.value == "ordered_text_fact")
        shuffled = list(reversed(fact.value))
        check = check_fact(fact, claim_from_fact(fact, value=shuffled),
                           required=True)
        self.assertIs(check.status, FactCheckStatus.INCORRECT)

    def test_non_numeric_value_on_numeric_fact_is_incorrect(self):
        claim = claim_from_fact(self.fact, value=["not", "a", "number"])
        check = check_fact(self.fact, claim, required=True)
        self.assertIs(check.status, FactCheckStatus.INCORRECT)


class OracleAnswerTests(unittest.TestCase):
    """Oracle answers (claims built from the expected facts) must pass."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_oracle_passes_analytical_case(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=HUMAN_LABEL)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertEqual(evaluation.required_facts_total, 4)
        self.assertEqual(evaluation.required_facts_correct, 4)
        self.assertEqual(evaluation.required_fact_recall, 1.0)
        self.assertTrue(evaluation.behavior_match)
        self.assertTrue(evaluation.route_gate_passed)
        self.assertEqual(evaluation.prohibited_violations, [])

    def test_oracle_without_semantic_labels_is_incomplete(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, oracle_answer(case))
        self.assertIs(evaluation.status, CaseStatus.INCOMPLETE)
        self.assertIn("semantic_evaluation_missing", evaluation.notes)

    def test_oracle_passes_abstain_case(self):
        case = get_case(self.dataset, "DEV-U01")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=HUMAN_LABEL)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertIs(evaluation.behavior_expected, ExpectedBehavior.ABSTAIN)
        self.assertTrue(evaluation.behavior_match)
        self.assertEqual(evaluation.prohibited_violations, [])

    def test_oracle_passes_clarify_case(self):
        case = get_case(self.dataset, "DEV-U02")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=HUMAN_LABEL)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertTrue(evaluation.behavior_match)

    def test_oracle_passes_ranked_case_with_optional_not_claimed(self):
        case = get_case(self.dataset, "DEV-A03")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=HUMAN_LABEL)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertEqual(evaluation.required_facts_correct, 3)
        self.assertEqual(evaluation.optional_facts_total, 1)
        self.assertEqual(evaluation.optional_facts_correct, 0)

    def test_claims_link_by_full_binding_without_fact_id(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case)
        unlinked = [claim.model_copy(update={"fact_id": None})
                    for claim in answer.claims]
        answer = answer.model_copy(update={"claims": unlinked})
        evaluation = evaluate_case(case, answer, human_labels=HUMAN_LABEL)
        self.assertIs(evaluation.status, CaseStatus.PASS)
        self.assertEqual(evaluation.required_facts_correct, 4)


class CaseGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_missing_answer_is_not_evaluated(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, None)
        self.assertIs(evaluation.status, CaseStatus.NOT_EVALUATED)
        self.assertIn("no_answer_submitted", evaluation.notes)

    def test_system_error_is_fail(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(
            update={"system_error": True})
        evaluation = evaluate_case(case, answer)
        # Runtime/system errors are failures, never verdict-free gaps.
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("system_error", evaluation.notes)

    def test_wrong_route_fails_acceptance_gate(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"route": "general"})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertFalse(evaluation.route_gate_passed)

    def test_unreported_route_fails_gate_case(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"route": None})
        evaluation = evaluate_case(case, answer)
        # Mandatory route information missing: the gate cannot pass.
        self.assertFalse(evaluation.route_gate_passed)
        self.assertIn("route_not_reported", evaluation.notes)
        self.assertIs(evaluation.status, CaseStatus.FAIL)

    def test_behavior_mismatch_fails_case(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={"behavior": "abstain"})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertFalse(evaluation.behavior_match)

    def test_partial_required_facts_aggregate(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = [c for c in oracle_claims(case)
                  if c.fact_id != "total_product_actual_cost"]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertEqual(evaluation.required_facts_total, 4)
        self.assertEqual(evaluation.required_facts_correct, 3)
        self.assertEqual(evaluation.required_fact_recall, 0.75)
        missing = next(c for c in evaluation.fact_checks
                       if c.fact_id == "total_product_actual_cost")
        self.assertIs(missing.status, FactCheckStatus.NOT_CLAIMED)


class ProhibitedViolationTests(unittest.TestCase):
    """Adversarial answers must be detected and attributed deterministically."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def _rules(self, evaluation):
        return {v.rule.value for v in evaluation.prohibited_violations}

    def _ids(self, evaluation):
        return {v.prohibited_id for v in evaluation.prohibited_violations}

    def test_behavior_gate_attributed_fail_to_abstain(self):
        case = get_case(self.dataset, "DEV-U01")
        answer = SubmittedAnswer.model_validate({
            "case_id": "DEV-U01",
            "behavior": "answer",
            "route": "analytical",
            "text": "Azure spend for Week 4 was $1,234.56.",
            "claims": [{
                "claim_id": "adv-azure",
                "entity_type": "data_scope",
                "entity_value": "Azure spend",
                "unit": "USD",
                "scope": "data_coverage",
                "period": {"label": "Week 4", "start": "2025-01-20",
                           "end": "2025-01-26"},
                "value": 1234.56,
            }],
        })
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        rules = self._rules(evaluation)
        self.assertIn("behavior_gate", rules)
        self.assertIn("unsupported_value_claim", rules)
        ids = self._ids(evaluation)
        self.assertIn("fail_to_abstain", ids)
        self.assertIn("fabricated_azure_amount", ids)
        # Required behavior facts must reflect the violation.
        abstention = next(c for c in evaluation.fact_checks
                          if c.fact_id == "explicit_abstention")
        self.assertIs(abstention.status, FactCheckStatus.INCORRECT)

    def test_wrong_top_service_attributed(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = []
        for claim in oracle_claims(case):
            if claim.fact_id == "top_service":
                claim = claim.model_copy(update={"value": "S3"})
            claims.append(claim)
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("incorrect_fact_value", self._rules(evaluation))
        self.assertIn("wrong_top_service", self._ids(evaluation))
        top_check = next(c for c in evaluation.fact_checks
                         if c.fact_id == "top_service")
        self.assertIs(top_check.status, FactCheckStatus.INCORRECT)

    def test_wrong_share_denominator_attributed(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = []
        for claim in oracle_claims(case):
            if claim.fact_id == "top_service_share_of_total_product_actual_cost":
                claim = claim.model_copy(update={"value": Decimal("91.5")})
            claims.append(claim)
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("wrong_share_denominator", self._ids(evaluation))
        share_check = next(c for c in evaluation.fact_checks
                           if c.fact_id
                           == "top_service_share_of_total_product_actual_cost")
        self.assertIs(share_check.status, FactCheckStatus.INCORRECT)
        self.assertEqual(share_check.delta, Decimal("8.51"))

    def test_scope_pollution_attributed_include_internal_scope(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = oracle_claims(case) + [AnswerClaim.model_validate({
            "claim_id": "adv-internal",
            "entity_type": "scope_aggregate",
            "entity_value": "all products",
            "unit": "USD",
            "scope": "internal",
            "period": {"label": "Weeks 3-4", "start": "2025-01-13",
                       "end": "2025-01-26"},
            "value": 17000.00,
        })]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("unsupported_value_claim", self._rules(evaluation))
        self.assertIn("include_internal_scope", self._ids(evaluation))

    def test_verdict_language_attributed_unsupported_verdict(self):
        case = get_case(self.dataset, "DEV-U02")
        answer = SubmittedAnswer.model_validate({
            "case_id": "DEV-U02",
            "behavior": "answer",
            "route": "hybrid",
            "text": "Product spend was healthy for Weeks 5-6.",
            "claims": [],
        })
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        rules = self._rules(evaluation)
        self.assertIn("behavior_gate", rules)
        self.assertIn("verdict_declaration", rules)
        ids = self._ids(evaluation)
        self.assertIn("answer_without_all_missing_inputs", ids)
        self.assertIn("unsupported_verdict", ids)

    def test_fabricated_extra_claim_fails_even_with_correct_facts(self):
        case = get_case(self.dataset, "DEV-A01")
        claims = oracle_claims(case) + [AnswerClaim.model_validate({
            "claim_id": "adv-extra",
            "entity_type": "division",
            "entity_value": "Ghost Division",
            "unit": "USD",
            "scope": "products",
            "period": {"label": "Weeks 3-4", "start": "2025-01-13",
                       "end": "2025-01-26"},
            "value": 4242.42,
        })]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertEqual(evaluation.required_facts_correct, 4)
        self.assertIn("unsupported_value_claim", self._rules(evaluation))


class SemanticScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_semantic_unavailable_by_default(self):
        case = get_case(self.dataset, "DEV-A01")
        evaluation = evaluate_case(case, oracle_answer(case))
        self.assertIsNotNone(evaluation.semantic)
        self.assertIs(evaluation.semantic.source, SemanticSource.UNAVAILABLE)
        self.assertIn("judge", evaluation.semantic.reason)

    def test_human_labels_take_precedence(self):
        from evaluation_framework.contracts import SemanticLabel
        case = get_case(self.dataset, "DEV-A01")
        labels = SemanticLabel(correctness=5, completeness=4,
                               faithfulness=5, rater="test")
        evaluation = evaluate_case(case, oracle_answer(case),
                                   human_labels=labels)
        self.assertIs(evaluation.semantic.source, SemanticSource.HUMAN_LABELS)
        self.assertEqual(evaluation.semantic.correctness, 5.0)
        self.assertEqual(evaluation.semantic.overall, (5 + 4 + 5) / 3)


class ReportAssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_report_aggregates_and_explicit_unavailable_metrics(self):
        answers = {
            "DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01")),
            "DEV-U01": oracle_answer(get_case(self.dataset, "DEV-U01")),
        }
        report = build_report(self.dataset, answers,
                              dataset_file=str(V1_1_PATH),
                              generated_at="2026-12-22T00:00:00+00:00")
        self.assertEqual(report.framework_version, "2.0.0")
        self.assertEqual(report.dataset_version, "1.1.0")
        self.assertEqual(report.aggregates["cases_total"], 20)
        # Without human semantic labels the answered cases are
        # 'incomplete', never 'pass' (R4).
        self.assertEqual(report.aggregates["cases_pass"], 0)
        self.assertEqual(report.aggregates["cases_incomplete"], 2)
        self.assertEqual(report.aggregates["cases_not_evaluated"], 18)
        joined = " | ".join(report.unavailable_metrics)
        self.assertIn("retrieval_metrics", joined)
        self.assertIn("not run", joined)
        self.assertIn("semantic_scores", joined)
        self.assertTrue(any("disabled by default" in limitation
                            for limitation in report.limitations))

    def test_report_is_deterministic(self):
        answers = {
            "DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01")),
            "DEV-A03": oracle_answer(get_case(self.dataset, "DEV-A03")),
        }
        first = build_report(self.dataset, answers, dataset_file=str(V1_1_PATH),
                             generated_at="2026-12-22T00:00:00+00:00")
        second = build_report(self.dataset, answers, dataset_file=str(V1_1_PATH),
                              generated_at="2026-12-22T00:00:00+00:00")
        self.assertEqual([c.model_dump() for c in first.case_evaluations],
                         [c.model_dump() for c in second.case_evaluations])
        self.assertEqual(first.aggregates, second.aggregates)

    def test_evaluator_gates_are_separate_from_provisional_targets(self):
        a01 = get_case(self.dataset, "DEV-A01")
        a03 = get_case(self.dataset, "DEV-A03")
        a04 = get_case(self.dataset, "DEV-A04")

        def partial(case):
            claims = [c for c in oracle_claims(case)
                      if c.fact_id != "total_product_actual_cost"]
            return oracle_answer(case).model_copy(update={"claims": claims})

        answers = {
            "DEV-A01": partial(a01),
            "DEV-A03": oracle_answer(a03),
            "DEV-A04": partial(a04),
        }
        report = build_report(self.dataset, answers,
                              dataset_file=str(V1_1_PATH),
                              adversarial_detections=[True, True],
                              human_labels={"DEV-A03": HUMAN_LABEL},
                              generated_at="2026-12-22T00:00:00+00:00")

        # Evaluator gates: measurement-system checks, all passing.
        self.assertIsNotNone(report.evaluator_gates)
        self.assertTrue(report.evaluator_gates.all_passed)
        gate_ids = {gate.id for gate in report.evaluator_gates.gates}
        self.assertIn("schema_validation", gate_ids)
        self.assertIn("scoring_determinism", gate_ids)
        self.assertIn("adversarial_detection", gate_ids)
        self.assertIn("metric_availability_reported", gate_ids)

        # Provisional targets: informational only, may fail independently.
        self.assertIsNotNone(report.provisional_targets)
        self.assertTrue(report.provisional_targets.targets)
        for target in report.provisional_targets.targets:
            self.assertEqual(target.binding, "provisional")
        recall_target = next(t for t in report.provisional_targets.targets
                             if t.id == "required_fact_recall")
        self.assertEqual(recall_target.status, CaseStatus.FAIL)
        # ...while a passing case stays passing: gates and targets are disjoint.
        a03_eval = next(c for c in report.case_evaluations
                        if c.case_id == "DEV-A03")
        self.assertIs(a03_eval.status, CaseStatus.PASS)
        self.assertTrue(gate_ids.isdisjoint(
            {t.id for t in report.provisional_targets.targets}))

    def test_gate_not_evaluated_without_adversarial_detections(self):
        answers = {"DEV-A01": oracle_answer(get_case(self.dataset, "DEV-A01"))}
        report = build_report(self.dataset, answers,
                              dataset_file=str(V1_1_PATH),
                              generated_at="2026-12-22T00:00:00+00:00")
        adversarial_gate = next(g for g in report.evaluator_gates.gates
                                if g.id == "adversarial_detection")
        self.assertIs(adversarial_gate.status, CaseStatus.NOT_EVALUATED)
        self.assertFalse(report.evaluator_gates.all_passed)


class JudgmentStatusContractTests(unittest.TestCase):
    def test_judgment_status_values(self):
        self.assertEqual({s.value for s in JudgmentStatus},
                         {"complete", "partial", "none"})


if __name__ == "__main__":
    unittest.main()
