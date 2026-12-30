"""Offline regression tests for analytical scope/metric/dimension/operation parsing.

The legacy module eagerly loads two sentence-transformer models at import time.
These tests replace only those external model classes with inert stubs so the
real analytical functions can run offline. No paid API, AWS call, download or
live evaluation is involved.
"""
from __future__ import annotations

import importlib
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_legacy_offline():
    """Import the real legacy module without loading external ML models."""
    if "cfo_finops_athena_rag_final" in sys.modules:
        return sys.modules["cfo_finops_athena_rag_final"]

    names = ("sentence_transformers", "transformers", "transformers.logging")
    previous = {name: sys.modules.get(name) for name in names}

    class _InertModel:
        def __init__(self, *args, **kwargs):
            pass

    sentence_transformers = types.ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = _InertModel
    sentence_transformers.CrossEncoder = _InertModel

    transformers = types.ModuleType("transformers")
    transformers_logging = types.ModuleType("transformers.logging")
    transformers_logging.setLevel = lambda *args, **kwargs: None
    transformers.logging = transformers_logging

    sys.modules["sentence_transformers"] = sentence_transformers
    sys.modules["transformers"] = transformers
    sys.modules["transformers.logging"] = transformers_logging
    try:
        return importlib.import_module("cfo_finops_athena_rag_final")
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


legacy = _import_legacy_offline()

from resolve_finops_analytics import load_selected_period_data  # noqa: E402


WEEKS_3_4 = {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2}
WEEK_7 = {"mode": "weeks", "weeks": [7], "number_of_weeks": 1}
WEEKS_5_6 = {"mode": "weeks", "weeks": [5, 6], "number_of_weeks": 2}
MONTH_1 = {"mode": "months", "monthly_block": "A"}
MONTH_2 = {"mode": "months", "monthly_block": "B"}


def _currency(value: float) -> str:
    return f"${value:,.2f}"


def _signed_percent(value: float) -> str:
    return f"{value:+.2f}%"


def _product_top_service(product_df):
    total = float(product_df["actual_cost_usd"].sum())
    by_service = product_df.groupby("service")["actual_cost_usd"].sum()
    service = str(by_service.idxmax())
    cost = float(by_service.max())
    return total, service, cost, cost / total * 100.0


def _top_entity(df, column: str):
    by_entity = df.groupby(column)["actual_cost_usd"].sum()
    name = str(by_entity.idxmax())
    cost = float(by_entity.max())
    total = float(df["actual_cost_usd"].sum())
    return total, name, cost, cost / total * 100.0


class MetricAndScopeDetectionTests(unittest.TestCase):
    def test_cost_share_wording_is_not_classified_as_budget_variance(self):
        questions = [
            "For Weeks 3 and 4, what was total product actual cost, which AWS "
            "service had the highest actual cost, and what percentage of total "
            "product actual cost did that service represent?",
            "What percentage of spend comes from the top product?",
            "What share of total product actual cost did the highest-cost "
            "service represent?",
        ]
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(legacy.detect_metric(question), "Actual Cost")

    def test_intent_fields_distinguish_scope_metric_dimension_and_operations(self):
        share_intent = legacy.parse_analytical_intent(
            "For Weeks 3 and 4, what was total product actual cost, which AWS "
            "service had the highest actual cost, and what percentage of total "
            "product actual cost did that service represent?"
        )
        self.assertEqual(share_intent["scope"], "products")
        self.assertEqual(share_intent["metric"], "Actual Cost")
        self.assertEqual(share_intent["dimension"], "service")
        self.assertTrue(share_intent["share"])
        self.assertTrue(share_intent["total"])

        variance_intent = legacy.parse_analytical_intent(
            "For Week 7, what was the product budget variance percentage?"
        )
        self.assertEqual(variance_intent["scope"], "products")
        self.assertEqual(variance_intent["metric"], "Variance %")
        self.assertEqual(variance_intent["dimension"], "product")
        self.assertFalse(variance_intent["share"])

        internal_intent = legacy.parse_analytical_intent(
            "For Week 7 in the internal cost scope, which service had the "
            "highest actual cost?"
        )
        self.assertEqual(internal_intent["scope"], "division")
        self.assertEqual(internal_intent["metric"], "Actual Cost")
        self.assertEqual(internal_intent["dimension"], "service")
        self.assertFalse(internal_intent["share"])
        self.assertTrue(internal_intent["ranking"])

    def test_real_budget_variance_requests_remain_variance_metrics(self):
        cases = [
            ("For Week 7, what was the product budget variance percentage?",
             "Variance %"),
            ("For Week 7 in the internal cost scope, what was the variance percentage?",
             "Variance %"),
            ("What is the variance percentage?", "Variance %"),
            ("For Week 7, what was the total variance in dollars for product spend?",
             "Variance"),
            ("What is the total allocated budget?", "Allocated Budget"),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(legacy.detect_metric(question), expected)


class ProductScopeOperationsTests(unittest.TestCase):
    def test_equivalent_product_total_top_service_and_share_questions(self):
        cases = [
            (
                WEEKS_3_4,
                "For Weeks 3 and 4, what was total product actual cost, which "
                "AWS service had the highest actual cost, and what percentage "
                "of total product actual cost did that service represent?",
            ),
            (
                WEEK_7,
                "For Week 7, report total product actual cost, the AWS service "
                "with the most actual cost, and that service's share of total "
                "product actual cost.",
            ),
            (
                MONTH_1,
                "In Month 1 product scope, what was total product actual cost, "
                "which service had the highest actual cost, and what percentage "
                "of total product actual cost did it account for?",
            ),
            (
                WEEKS_5_6,
                "For Weeks 5 and 6, what share of total product actual cost was "
                "represented by the highest-cost AWS service, and what was total "
                "product actual cost?",
            ),
        ]

        for selection, question in cases:
            with self.subTest(selection=selection):
                division_df, product_df = load_selected_period_data(selection)
                total, service, cost, share = _product_top_service(product_df)

                answer = legacy.answer_analytical_question(
                    question=question,
                    product_filtered=product_df,
                    division_filtered=division_df,
                )

                self.assertIn(_currency(total), answer)
                self.assertIn(service, answer)
                self.assertIn(_currency(cost), answer)
                self.assertIn(f"{share:.2f}%", answer)

                internal_total = _currency(float(division_df["actual_cost_usd"].sum()))
                if internal_total != _currency(total):
                    self.assertNotIn(internal_total, answer)

    def test_standalone_product_total_actual_cost_question(self):
        division_df, product_df = load_selected_period_data(WEEK_7)
        expected_total = float(product_df["actual_cost_usd"].sum())

        answer = legacy.answer_analytical_question(
            question="For Week 7, what was total product actual cost?",
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(_currency(expected_total), answer)
        self.assertNotIn("Variance", answer)

    def test_explicit_product_scope_top_service_uses_product_rows(self):
        division_df, product_df = load_selected_period_data(WEEK_7)
        _, service, product_cost, _ = _product_top_service(product_df)
        internal_by_service = division_df.groupby("service")["actual_cost_usd"].sum()
        internal_cost = float(internal_by_service.get(service, 0.0))

        answer = legacy.answer_analytical_question(
            question=(
                "For Week 7, which AWS service had the highest product actual cost?"
            ),
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(service, answer)
        self.assertIn(_currency(product_cost), answer)
        if _currency(internal_cost) != _currency(product_cost):
            self.assertNotIn(_currency(internal_cost), answer)


class BudgetVarianceScopeTests(unittest.TestCase):
    def test_product_budget_variance_percentage_stays_variance(self):
        division_df, product_df = load_selected_period_data(WEEK_7)
        actual = float(product_df["actual_cost_usd"].sum())
        budget = float(product_df["allocated_budget_usd"].sum())
        expected_pct = (actual - budget) / budget * 100.0

        answer = legacy.answer_analytical_question(
            question="For Week 7, what was the product budget variance percentage?",
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(_signed_percent(expected_pct), answer)
        self.assertIn("variance percentage", answer.lower())

    def test_internal_budget_variance_percentage_uses_internal_scope(self):
        division_df, product_df = load_selected_period_data(WEEK_7)
        internal_actual = float(division_df["actual_cost_usd"].sum())
        internal_budget = float(division_df["allocated_budget_usd"].sum())
        internal_pct = (internal_actual - internal_budget) / internal_budget * 100.0
        product_actual = float(product_df["actual_cost_usd"].sum())
        product_budget = float(product_df["allocated_budget_usd"].sum())
        product_pct = (product_actual - product_budget) / product_budget * 100.0

        answer = legacy.answer_analytical_question(
            question=(
                "For Week 7 in the internal cost scope, what was the budget "
                "variance percentage?"
            ),
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(_signed_percent(internal_pct), answer)
        if _signed_percent(product_pct) != _signed_percent(internal_pct):
            self.assertNotIn(_signed_percent(product_pct), answer)

    def test_product_total_variance_in_dollars(self):
        division_df, product_df = load_selected_period_data(WEEK_7)
        expected_variance = (
            float(product_df["actual_cost_usd"].sum())
            - float(product_df["allocated_budget_usd"].sum())
        )

        answer = legacy.answer_analytical_question(
            question=(
                "For Week 7, what was the total variance in dollars for product spend?"
            ),
            product_filtered=product_df,
            division_filtered=division_df,
        )

        sign = "+" if expected_variance > 0 else ""
        self.assertIn(f"{sign}{_currency(expected_variance)}", answer)


class InternalServiceRegressionTests(unittest.TestCase):
    def test_bare_service_question_keeps_internal_division_data(self):
        division_df, product_df = load_selected_period_data(WEEKS_3_4)
        _, service, internal_cost, _ = _top_entity(division_df, "service")
        _, _, product_cost, _ = _product_top_service(product_df)

        answer = legacy.answer_analytical_question(
            question="what was the service with the most cost during this period",
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(service, answer)
        self.assertIn(_currency(internal_cost), answer)
        if _currency(product_cost) != _currency(internal_cost):
            self.assertNotIn(_currency(product_cost), answer)

    def test_explicit_internal_service_question_uses_internal_rows(self):
        division_df, product_df = load_selected_period_data(WEEK_7)
        _, service, internal_cost, _ = _top_entity(division_df, "service")
        _, _, product_cost, _ = _product_top_service(product_df)

        answer = legacy.answer_analytical_question(
            question=(
                "For Week 7 in the internal cost scope, which service had the "
                "highest actual cost?"
            ),
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(service, answer)
        self.assertIn(_currency(internal_cost), answer)
        if _currency(product_cost) != _currency(internal_cost):
            self.assertNotIn(_currency(product_cost), answer)

    def test_internal_division_total_top_and_share_question(self):
        division_df, product_df = load_selected_period_data(MONTH_2)
        total, division, cost, share = _top_entity(division_df, "division")

        answer = legacy.answer_analytical_question(
            question=(
                "For Month 2 in the internal cost scope, what was total internal "
                "actual cost, which division had the highest internal actual "
                "cost, and what percentage of total internal actual cost did "
                "that division represent?"
            ),
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(_currency(total), answer)
        self.assertIn(division, answer)
        self.assertIn(_currency(cost), answer)
        self.assertIn(f"{share:.2f}%", answer)


class ExistingAnalyticalBehaviorTests(unittest.TestCase):
    def test_top_product_question_still_returns_product_actual_cost(self):
        division_df, product_df = load_selected_period_data(WEEKS_3_4)
        grouped = product_df.groupby("product")["actual_cost_usd"].sum()
        top_product = str(grouped.idxmax())
        top_cost = float(grouped.max())

        answer = legacy.answer_analytical_question(
            question="Which product had the highest actual cost?",
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn(top_product, answer)
        self.assertIn(_currency(top_cost), answer)

    def test_generic_total_cost_question_keeps_summary_behavior(self):
        division_df, product_df = load_selected_period_data(WEEKS_3_4)
        total = float(product_df["actual_cost_usd"].sum())

        answer = legacy.answer_analytical_question(
            question="what is the total cost during this period",
            product_filtered=product_df,
            division_filtered=division_df,
        )

        self.assertIn("Selected-period analytical summary", answer)
        self.assertIn(_currency(total), answer)


if __name__ == "__main__":
    unittest.main()
