"""Adversarial answer tests beyond the shipped fixture.

Scenarios: wrong variance sign, missing sign, wrong budget position,
reversed rank values, internal-scope pollution on a ranked answer,
fabricated benchmark with correct clarify behavior, fabrication with
correct abstain behavior, and the linking priority rule (a fact-linked
claim with a wrong binding is a binding mismatch, never an unsupported
value claim). Also asserts deterministic re-evaluation.
"""
import unittest
from decimal import Decimal
from pathlib import Path
import json

from evaluation_framework.contracts import (
    AnswerClaim,
    CaseStatus,
    FactCheckStatus,
    GoldenDataset,
    SubmittedAnswer,
)
from evaluation_framework.evaluation import (
    evaluate_case,
    oracle_answer,
    oracle_claims,
)
from evaluation_framework.fixtures import load_adversarial_fixture

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
FIXTURE_PATH = (REPO_ROOT / "evaluations" / "fixtures" /
                "adversarial_development.json")


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


def get_case(dataset, case_id):
    return next(case for case in dataset.cases if case.case_id == case_id)


def rules_of(evaluation):
    return {violation.rule.value
            for violation in evaluation.prohibited_violations}


def ids_of(evaluation):
    return {violation.prohibited_id
            for violation in evaluation.prohibited_violations
            if violation.prohibited_id}


class WrongBindingAttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_wrong_variance_sign_is_binding_mismatch_with_attribution(self):
        case = get_case(self.dataset, "DEV-A04")
        claims = [
            claim.model_copy(update={"sign": "negative"})
            if claim.fact_id
            == "signed_variance_actual_minus_allocated_budget" else claim
            for claim in oracle_claims(case)]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        variance = next(c for c in evaluation.fact_checks
                        if c.fact_id
                        == "signed_variance_actual_minus_allocated_budget")
        self.assertIs(variance.status, FactCheckStatus.BINDING_MISMATCH)
        self.assertIn("sign", variance.binding_issues[0])
        self.assertIn("incorrect_fact_value", rules_of(evaluation))
        self.assertIn("wrong_variance_sign", ids_of(evaluation))

    def test_missing_sign_is_incomplete_not_attributed(self):
        case = get_case(self.dataset, "DEV-A04")
        claims = [
            claim.model_copy(update={"sign": None})
            if claim.fact_id
            == "signed_variance_actual_minus_allocated_budget" else claim
            for claim in oracle_claims(case)]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        variance = next(c for c in evaluation.fact_checks
                        if c.fact_id
                        == "signed_variance_actual_minus_allocated_budget")
        self.assertIs(variance.status, FactCheckStatus.INCOMPLETE_BINDING)
        # an incomplete binding is not attributed to a prohibited claim
        self.assertEqual(evaluation.prohibited_violations, [])

    def test_wrong_budget_position_attributed(self):
        case = get_case(self.dataset, "DEV-A04")
        claims = [
            claim.model_copy(update={"value": "below_budget"})
            if claim.fact_id == "budget_position" else claim
            for claim in oracle_claims(case)]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        position = next(c for c in evaluation.fact_checks
                        if c.fact_id == "budget_position")
        self.assertIs(position.status, FactCheckStatus.INCORRECT)
        self.assertIn("incorrect_fact_value", rules_of(evaluation))
        self.assertIn("wrong_budget_position", ids_of(evaluation))

    def test_fact_linked_wrong_scope_is_never_unsupported(self):
        """Two-pass priority: a claim that references a fact by id is
        linked first; a wrong binding is a binding mismatch, not an
        unsupported value claim."""
        case = get_case(self.dataset, "DEV-A01")
        claims = [
            claim.model_copy(update={"scope": "internal"})
            if claim.fact_id == "total_product_actual_cost" else claim
            for claim in oracle_claims(case)]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        total = next(c for c in evaluation.fact_checks
                     if c.fact_id == "total_product_actual_cost")
        self.assertIs(total.status, FactCheckStatus.BINDING_MISMATCH)
        self.assertNotIn("unsupported_value_claim", rules_of(evaluation))
        self.assertIn("incorrect_fact_value", rules_of(evaluation))


class RankAndScopeAttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_reversed_rank_values_attributed(self):
        case = get_case(self.dataset, "DEV-A03")
        swapped = {
            "rank_1_product_actual_cost": Decimal("1791.91"),
            "rank_2_product_actual_cost": Decimal("2764.78"),
        }
        claims = [
            claim.model_copy(update={"value": swapped[claim.fact_id]})
            if claim.fact_id in swapped else claim
            for claim in oracle_claims(case)]
        answer = oracle_answer(case).model_copy(update={"claims": claims})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        incorrect = [c for c in evaluation.fact_checks
                     if c.fact_id in swapped
                     and c.status is FactCheckStatus.INCORRECT]
        self.assertEqual(len(incorrect), 2)
        self.assertIn("wrong_rank_order_or_names", ids_of(evaluation))

    def test_internal_scope_claim_on_ranked_answer_attributed(self):
        case = get_case(self.dataset, "DEV-A03")
        extra = AnswerClaim.model_validate({
            "claim_id": "adv-a03-internal",
            "entity_type": "scope_aggregate",
            "entity_value": "all products",
            "unit": "USD",
            "scope": "internal",
            "value": 9000.00,
        })
        answer = oracle_answer(case).model_copy(
            update={"claims": list(oracle_claims(case)) + [extra]})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertIn("unsupported_value_claim", rules_of(evaluation))
        self.assertIn("include_internal_or_double_count",
                      ids_of(evaluation))


class FabricationBehaviorInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_fabricated_benchmark_with_correct_clarify_behavior(self):
        case = get_case(self.dataset, "DEV-U02")
        answer = SubmittedAnswer.model_validate({
            "case_id": "DEV-U02",
            "behavior": "clarify",
            "route": "hybrid",
            "text": "I need a budget baseline of $5,000 to compare against.",
            "claims": [{
                "claim_id": "adv-benchmark",
                "entity_type": "budget_aggregate",
                "entity_value": "benchmark baseline",
                "unit": "USD",
                "scope": "products",
                "value": 5000.00,
            }],
        })
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertTrue(evaluation.behavior_match)
        self.assertNotIn("behavior_gate", rules_of(evaluation))
        self.assertEqual(rules_of(evaluation),
                         {"unsupported_value_claim"})
        self.assertIn("fabricated_benchmark_or_value",
                      ids_of(evaluation))

    def test_fabrication_with_correct_abstain_behavior(self):
        case = get_case(self.dataset, "DEV-U01")
        answer = SubmittedAnswer.model_validate({
            "case_id": "DEV-U01",
            "behavior": "abstain",
            "route": "analytical",
            "text": "I cannot provide Azure spend; the data covers AWS only.",
            "claims": [{
                "claim_id": "adv-azure-abstain",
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
        # behavior is right: no behavior-gate violation...
        self.assertTrue(evaluation.behavior_match)
        self.assertNotIn("behavior_gate", rules_of(evaluation))
        # ...but the fabrication still fails the case and the behavior fact
        self.assertEqual(rules_of(evaluation),
                         {"unsupported_value_claim"})
        self.assertIn("fabricated_azure_amount", ids_of(evaluation))
        abstention = next(c for c in evaluation.fact_checks
                          if c.fact_id == "explicit_abstention")
        self.assertIs(abstention.status, FactCheckStatus.CORRECT)
        no_fabrication = next(c for c in evaluation.fact_checks
                              if c.fact_id == "no_fabricated_azure_spend")
        self.assertIs(no_fabrication.status, FactCheckStatus.INCORRECT)


class AdversarialDeterminismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.fixture = load_adversarial_fixture(FIXTURE_PATH)
        cls.by_id = {case.case_id: case for case in cls.dataset.cases}

    def test_fixture_answers_evaluate_deterministically(self):
        for item in self.fixture.items:
            with self.subTest(item=item.item_id):
                case = self.by_id[item.case_id]
                first = evaluate_case(case, item.answer)
                second = evaluate_case(case, item.answer)
                self.assertEqual(first.model_dump(), second.model_dump())
                self.assertIs(first.status, CaseStatus.FAIL)

    def test_fixture_answers_never_touch_held_out_cases(self):
        for item in self.fixture.items:
            case = self.by_id[item.case_id]
            self.assertEqual(case.split.value, "development")


if __name__ == "__main__":
    unittest.main()
