"""Pydantic v2 contract tests for Evaluation Framework v2.

Covers: schema parsing of Golden Dataset v1.0.0 and v1.1.0, closed enums,
extra-field forbid, cross-field validators (periods, scopes, rankings, units,
numerator/denominator references), Decimal money handling, and answer-side /
retrieval-side / report-side strict contracts.

These tests validate *schema structure only*; factual correctness scoring is
covered by test_financial_scoring.py.
"""
import json
import unittest
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from evaluation_framework.contracts import (
    FRAMEWORK_VERSION,
    AnswerClaim,
    CaseCategory,
    CaseStatus,
    EntityType,
    EmittedCitation,
    ExpectedBehavior,
    ExpectedRoute,
    FactCheck,
    FactCheckStatus,
    FactKind,
    GoldenCase,
    GoldenDataset,
    MetricValue,
    Ordering,
    PeriodRelevance,
    RetrievalMetrics,
    RetrievalResult,
    RetrievalStage,
    RetrievedItem,
    Scope,
    SemanticLabel,
    SelectionMode,
    Sign,
    SubmittedAnswer,
    ToleranceUnit,
    Unit,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1.json"
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DatasetParsingTests(unittest.TestCase):
    """Both supported dataset versions must parse into strict contracts."""

    def test_framework_version_is_explicit(self):
        self.assertEqual(FRAMEWORK_VERSION, "2.0.0")

    def test_parses_v1_0_0(self):
        dataset = GoldenDataset.model_validate(load_json(V1_PATH))
        self.assertEqual(dataset.dataset_version, "1.0.0")
        self.assertEqual(len(dataset.cases), 20)
        self.assertIsNone(dataset.parent_version)
        dev = [c for c in dataset.cases if c.split.value == "development"]
        held = [c for c in dataset.cases if c.split.value == "held_out"]
        self.assertEqual((len(dev), len(held)), (10, 10))
        for case in dataset.cases:
            self.assertIsNotNone(case.expected_facts, case.case_id)
            self.assertIsNone(case.required_facts, case.case_id)

    def test_parses_v1_1_0(self):
        dataset = GoldenDataset.model_validate(load_json(V1_1_PATH))
        self.assertEqual(dataset.dataset_version, "1.1.0")
        self.assertEqual(dataset.parent_version, "1.0.0")
        self.assertEqual(len(dataset.cases), 20)
        dev = [c for c in dataset.cases if c.split.value == "development"]
        held = [c for c in dataset.cases if c.split.value == "held_out"]
        self.assertEqual((len(dev), len(held)), (10, 10))
        for case in dev:
            self.assertIsNotNone(case.required_facts, case.case_id)
            self.assertIsNotNone(case.optional_facts, case.case_id)
            self.assertIsNotNone(case.prohibited_claims, case.case_id)
            self.assertIsNone(case.expected_facts, case.case_id)
        for case in held:
            self.assertIsNotNone(case.expected_facts, case.case_id)
            self.assertIsNone(case.required_facts, case.case_id)

    def test_case_ids_identical_across_versions(self):
        v1 = [c.case_id for c in GoldenDataset.model_validate(load_json(V1_PATH)).cases]
        v11 = [c.case_id for c in GoldenDataset.model_validate(load_json(V1_1_PATH)).cases]
        self.assertEqual(v1, v11)

    def test_fact_kinds_and_units_are_enums(self):
        dataset = GoldenDataset.model_validate(load_json(V1_1_PATH))
        kinds, units = set(), set()
        for case in dataset.cases:
            for fact in case.all_facts():
                self.assertIsInstance(fact.kind, FactKind)
                self.assertIsInstance(fact.unit, Unit)
                kinds.add(fact.kind)
                units.add(fact.unit)
        self.assertEqual(kinds, set(FactKind))
        self.assertIn(Unit.USD, units)
        self.assertIn(Unit.PERCENT, units)

    def test_numeric_values_are_decimal_money(self):
        dataset = GoldenDataset.model_validate(load_json(V1_1_PATH))
        case = next(c for c in dataset.cases if c.case_id == "DEV-A01")
        total = next(f for f in case.required_facts if f.fact_id == "total_product_actual_cost")
        self.assertIsInstance(total.value, Decimal)
        self.assertEqual(total.value, Decimal("16514.51"))
        self.assertEqual(total.tolerance.abs, Decimal("0.05"))
        self.assertEqual(total.tolerance.unit, ToleranceUnit.USD)


class EnumAndStrictnessTests(unittest.TestCase):
    """Closed enums, extra-field forbid, bool-for-int, Decimal guards."""

    @classmethod
    def setUpClass(cls):
        cls.raw = load_json(V1_1_PATH)
        cls.case_raw = next(c for c in cls.raw["cases"] if c["case_id"] == "DEV-A01")

    def _case(self, **tamper):
        data = deepcopy(self.case_raw)
        data.update(tamper)
        return data

    def test_rejects_unknown_split_enum(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case(split="validation"))
        self.assertIn("split", str(ctx.exception))

    def test_rejects_unknown_category_enum(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case(category="creative_writing"))
        self.assertIn("category", str(ctx.exception))

    def test_rejects_unknown_behavior_enum(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case(expected_behavior="guess"))
        self.assertIn("expected_behavior", str(ctx.exception))

    def test_rejects_unknown_period_relevance(self):
        data = self._case()
        data["selected_period"]["period_relevance"] = "sometimes"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("period_relevance", str(ctx.exception))

    def test_rejects_unknown_selection_mode(self):
        data = self._case()
        data["selected_period"]["selection"]["mode"] = "quarters"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_unknown_fact_kind(self):
        data = self._case()
        data["required_facts"][0]["kind"] = "vibes_fact"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("kind", str(ctx.exception))

    def test_rejects_unknown_unit(self):
        data = self._case()
        data["required_facts"][0]["unit"] = "EUR"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_unknown_scope(self):
        data = self._case()
        data["required_facts"][0]["scope"] = "moon"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_unknown_entity_type(self):
        data = self._case()
        data["required_facts"][0]["entity"]["type"] = "cryptocurrency"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_extra_field_on_case(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case(surprise_field=1))
        self.assertIn("surprise_field", str(ctx.exception))

    def test_rejects_extra_field_on_fact(self):
        data = self._case()
        data["required_facts"][0]["mystery"] = True
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("mystery", str(ctx.exception))

    def test_rejects_bool_for_int_row_count(self):
        data = self._case()
        data["expected_evidence"][0]["row_count"] = True
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("row_count", str(ctx.exception))

    def test_rejects_bool_as_numeric_fact_value(self):
        data = self._case()
        data["required_facts"][0]["value"] = True
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("value", str(ctx.exception))

    def test_rejects_string_as_numeric_fact_value(self):
        data = self._case()
        data["required_facts"][0]["value"] = "16514.51"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_unknown_behavior_constraint_value(self):
        data = load_json(V1_1_PATH)
        case = next(c for c in data["cases"] if c["case_id"] == "DEV-U01")
        fact = next(f for f in case["required_facts"] if f["kind"] == "behavior_fact")
        fact["value"] = "maybe_abstain"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(case)
        self.assertIn("value", str(ctx.exception))


class PeriodCrossValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_json(V1_1_PATH)
        cls.case_raw = next(c for c in cls.raw["cases"] if c["case_id"] == "DEV-A01")

    def test_rejects_inverted_selected_date_range(self):
        data = deepcopy(self.case_raw)
        data["selected_period"]["date_range"] = {"start": "2025-02-01", "end": "2025-01-01"}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("date_range", str(ctx.exception))

    def test_rejects_fact_period_outside_selected_range(self):
        data = deepcopy(self.case_raw)
        data["required_facts"][0]["period"]["start"] = "2024-12-01"
        data["required_facts"][0]["period"]["end"] = "2024-12-07"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(case_data := data)
        message = str(ctx.exception)
        self.assertTrue("period" in message, message)

    def test_rejects_na_general_route_period_with_dates(self):
        data = load_json(V1_1_PATH)
        case = next(c for c in data["cases"] if c["case_id"] == "DEV-R01")
        fact = case["required_facts"][0]
        fact["period"] = {"label": "not_applicable_general_route",
                          "start": "2025-01-01", "end": "2025-01-07"}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(case)
        self.assertIn("not_applicable_general_route", str(ctx.exception))

    def test_rejects_named_period_without_dates(self):
        data = deepcopy(self.case_raw)
        data["required_facts"][0]["period"] = {"label": "Weeks 3-4", "start": None, "end": None}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("period", str(ctx.exception))

    def test_rejects_inverted_fact_period(self):
        data = deepcopy(self.case_raw)
        data["required_facts"][0]["period"]["start"] = "2025-01-26"
        data["required_facts"][0]["period"]["end"] = "2025-01-13"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_weeks_selection_count_mismatch(self):
        data = deepcopy(self.case_raw)
        data["selected_period"]["selection"] = {
            "mode": "weeks", "weeks": [3, 4], "number_of_weeks": 1}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("number_of_weeks", str(ctx.exception))

    def test_rejects_weeks_selection_missing_count(self):
        data = deepcopy(self.case_raw)
        data["selected_period"]["selection"] = {"mode": "weeks", "weeks": [3, 4]}
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_foreign_fields_in_weeks_selection(self):
        data = deepcopy(self.case_raw)
        data["selected_period"]["selection"] = {
            "mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2,
            "monthly_block": "A"}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("monthly_block", str(ctx.exception))

    def test_rejects_unknown_monthly_block(self):
        data = load_json(V1_1_PATH)
        case = next(c for c in data["cases"]
                    if c["selected_period"]["selection"]["mode"] == "months")
        case["selected_period"]["selection"]["monthly_block"] = "Q1"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(case)


class RankingScopeUnitCrossValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_json(V1_1_PATH)
        cls.a01 = next(c for c in cls.raw["cases"] if c["case_id"] == "DEV-A01")
        cls.a03 = next(c for c in cls.raw["cases"] if c["case_id"] == "DEV-A03")

    def test_rejects_rank_on_non_ranked_kind(self):
        data = deepcopy(self.a01)
        data["required_facts"][1]["rank"] = 1
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("rank", str(ctx.exception))

    def test_rejects_ranked_fact_without_rank(self):
        data = deepcopy(self.a03)
        del data["required_facts"][0]["rank"]
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("rank", str(ctx.exception))

    def test_rejects_ranked_fact_without_ordering(self):
        data = deepcopy(self.a03)
        del data["required_facts"][0]["ordering"]
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("ordering", str(ctx.exception))

    def test_rejects_numeric_fact_without_tolerance(self):
        data = deepcopy(self.a01)
        del data["required_facts"][0]["tolerance"]
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("tolerance", str(ctx.exception))

    def test_rejects_tolerance_unit_mismatch_for_usd(self):
        data = deepcopy(self.a01)
        data["required_facts"][0]["tolerance"] = {"abs": 0.1, "unit": "percentage_point"}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("tolerance", str(ctx.exception))

    def test_rejects_non_positive_tolerance(self):
        data = deepcopy(self.a01)
        data["required_facts"][0]["tolerance"] = {"abs": 0, "unit": "USD"}
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_tolerance_on_text_fact(self):
        data = load_json(V1_1_PATH)
        case = next(c for c in data["cases"] if c["case_id"] == "DEV-U01")
        fact = next(f for f in case["required_facts"] if f["kind"] == "text_fact")
        fact["tolerance"] = {"abs": 0.05, "unit": "USD"}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(case)
        self.assertIn("tolerance", str(ctx.exception))

    def test_rejects_percent_without_denominator_reference(self):
        data = deepcopy(self.a01)
        del data["required_facts"][3]["denominator_fact_id"]
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("denominator", str(ctx.exception))

    def test_rejects_percent_with_unresolved_numerator_reference(self):
        data = deepcopy(self.a01)
        data["required_facts"][3]["numerator_fact_id"] = "ghost_fact"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("ghost_fact", str(ctx.exception))

    def test_rejects_sign_on_non_numeric_fact(self):
        data = deepcopy(self.a01)
        data["required_facts"][1]["sign"] = "positive"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("sign", str(ctx.exception))

    def test_rejects_unknown_sign(self):
        data = deepcopy(self.a01)
        data["required_facts"][0]["sign"] = "sideways"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_entity_rank_value_incoherence(self):
        data = deepcopy(self.a01)
        data["required_facts"][1]["entity"] = {"type": "aws_service_rank", "value": "Bedrock"}
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("rank", str(ctx.exception).lower())

    def test_rejects_rank_value_on_plain_entity(self):
        data = deepcopy(self.a03)
        data["required_facts"][0]["entity"] = {"type": "product", "value": "rank_1"}
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_duplicate_fact_ids(self):
        data = deepcopy(self.a01)
        data["required_facts"][1]["fact_id"] = data["required_facts"][0]["fact_id"]
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("fact_id", str(ctx.exception))


class CaseCoherenceTests(unittest.TestCase):
    """Cross-field coherence between route gate, behavior, category, split."""

    @classmethod
    def setUpClass(cls):
        cls.raw = load_json(V1_1_PATH)

    def _case(self, case_id, **tamper):
        data = deepcopy(next(c for c in self.raw["cases"] if c["case_id"] == case_id))
        data.update(tamper)
        return data

    def test_rejects_gate_behavior_incoherence(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case("DEV-U01", route_is_acceptance_gate=True))
        self.assertIn("route_is_acceptance_gate", str(ctx.exception))

    def test_rejects_gate_false_for_answer_case(self):
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(self._case("DEV-A01", route_is_acceptance_gate=False))

    def test_rejects_abstain_behavior_on_analytical_category(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case("DEV-A01", expected_behavior="abstain"))
        self.assertIn("expected_behavior", str(ctx.exception))

    def test_rejects_answer_behavior_on_unsupported_category(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case("DEV-U01", expected_behavior="answer"))
        self.assertIn("expected_behavior", str(ctx.exception))

    def test_rejects_period_relevance_mismatch_for_knowledge_case(self):
        data = self._case("DEV-R01")
        data["selected_period"]["period_relevance"] = "required"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("period_relevance", str(ctx.exception))

    def test_rejects_wrong_period_relevance_for_abstain(self):
        data = self._case("DEV-U01")
        data["selected_period"]["period_relevance"] = "needed_but_underspecified"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("period_relevance", str(ctx.exception))

    def test_rejects_split_prefix_mismatch(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case("DEV-A01", split="held_out"))
        self.assertIn("case_id", str(ctx.exception))

    def test_rejects_case_id_category_letter_mismatch(self):
        data = self._case("DEV-A01")
        data["case_id"] = "DEV-R99"
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("DEV-R99", str(ctx.exception))

    def test_rejects_malformed_case_id(self):
        data = self._case("DEV-A01")
        data["case_id"] = "CASE-1"
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_both_fact_shapes(self):
        data = self._case("DEV-A01", expected_facts={"total_product_actual_cost_usd": 1.0})
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("expected_facts", str(ctx.exception))

    def test_rejects_neither_fact_shape(self):
        data = self._case("DEV-A01")
        for key in ("required_facts", "optional_facts", "prohibited_claims"):
            data.pop(key, None)
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(data)
        self.assertIn("required_facts", str(ctx.exception))

    def test_rejects_missing_optional_facts_when_required_present(self):
        data = self._case("DEV-A01")
        data.pop("optional_facts")
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(data)

    def test_rejects_empty_question(self):
        with self.assertRaises(ValidationError) as ctx:
            GoldenCase.model_validate(self._case("DEV-A01", question="   "))
        self.assertIn("question", str(ctx.exception))

    def test_rejects_empty_acceptance_criteria(self):
        with self.assertRaises(ValidationError):
            GoldenCase.model_validate(self._case("DEV-A01", acceptance_criteria=[]))


class DatasetLevelTests(unittest.TestCase):
    def test_rejects_split_policy_count_mismatch(self):
        data = load_json(V1_1_PATH)
        data["split_policy"]["development"]["case_count"] = 99
        with self.assertRaises(ValidationError) as ctx:
            GoldenDataset.model_validate(data)
        self.assertIn("case_count", str(ctx.exception))

    def test_rejects_missing_behavior_definition(self):
        data = load_json(V1_1_PATH)
        data["behavior_definitions"].pop("clarify")
        with self.assertRaises(ValidationError) as ctx:
            GoldenDataset.model_validate(data)
        self.assertIn("behavior_definitions", str(ctx.exception))

    def test_rejects_duplicate_case_ids(self):
        data = load_json(V1_1_PATH)
        data["cases"][1]["case_id"] = data["cases"][0]["case_id"]
        with self.assertRaises(ValidationError) as ctx:
            GoldenDataset.model_validate(data)
        self.assertIn("case_id", str(ctx.exception))

    def test_rejects_v1_1_without_parent_version(self):
        data = load_json(V1_1_PATH)
        data.pop("parent_version")
        with self.assertRaises(ValidationError) as ctx:
            GoldenDataset.model_validate(data)
        self.assertIn("parent_version", str(ctx.exception))

    def test_rejects_v1_0_with_parent_version(self):
        data = load_json(V1_PATH)
        data["parent_version"] = "1.0.0"
        with self.assertRaises(ValidationError) as ctx:
            GoldenDataset.model_validate(data)
        self.assertIn("parent_version", str(ctx.exception))

    def test_rejects_unknown_dataset_version(self):
        data = load_json(V1_PATH)
        data["dataset_version"] = "2.0.0"
        with self.assertRaises(ValidationError) as ctx:
            GoldenDataset.model_validate(data)
        self.assertIn("dataset_version", str(ctx.exception))

    def test_rejects_empty_cases(self):
        data = load_json(V1_PATH)
        data["cases"] = []
        with self.assertRaises(ValidationError):
            GoldenDataset.model_validate(data)


class AnswerSideContractTests(unittest.TestCase):
    """Answer, retrieval, citation, check, label and report contracts."""

    def test_answer_claim_rejects_unknown_unit(self):
        with self.assertRaises(ValidationError):
            AnswerClaim.model_validate({"claim_id": "c1", "unit": "EUR"})

    def test_answer_claim_accepts_decimal_money(self):
        claim = AnswerClaim.model_validate(
            {"claim_id": "c1", "unit": "USD", "value": 16514.51})
        self.assertEqual(claim.value, Decimal("16514.51"))

    def test_answer_claim_rejects_bool_value(self):
        with self.assertRaises(ValidationError):
            AnswerClaim.model_validate({"claim_id": "c1", "value": True})

    def test_submitted_answer_rejects_unknown_behavior(self):
        with self.assertRaises(ValidationError):
            SubmittedAnswer.model_validate({"case_id": "DEV-A01", "behavior": "shrug"})

    def test_submitted_answer_rejects_negative_latency(self):
        with self.assertRaises(ValidationError):
            SubmittedAnswer.model_validate(
                {"case_id": "DEV-A01", "behavior": "answer", "latency_ms": -1.0})

    def test_emitted_citation_requires_a_locator(self):
        with self.assertRaises(ValidationError):
            EmittedCitation.model_validate({"source_file": "data/x.md"})
        citation = EmittedCitation.model_validate(
            {"source_file": "data/x.md", "chunk_id": 3})
        self.assertEqual(citation.chunk_id, 3)

    def test_retrieval_result_rejects_non_contiguous_ranks(self):
        payload = {"stage": "bm25", "case_id": "DEV-R01",
                   "items": [{"doc_id": "a", "rank": 1}, {"doc_id": "b", "rank": 3}]}
        with self.assertRaises(ValidationError) as ctx:
            RetrievalResult.model_validate(payload)
        self.assertIn("rank", str(ctx.exception))

    def test_retrieval_result_rejects_duplicate_doc_ids(self):
        payload = {"stage": "bm25", "case_id": "DEV-R01",
                   "items": [{"doc_id": "a", "rank": 1}, {"doc_id": "a", "rank": 2}]}
        with self.assertRaises(ValidationError):
            RetrievalResult.model_validate(payload)

    def test_retrieval_stage_enum_is_closed(self):
        with self.assertRaises(ValidationError):
            RetrievalResult.model_validate(
                {"stage": "telepathy", "case_id": "DEV-R01", "items": []})

    def test_metric_value_computed_requires_value(self):
        with self.assertRaises(ValidationError) as ctx:
            MetricValue.model_validate({"status": "computed", "value": None})
        self.assertIn("MetricValue", str(ctx.exception))

    def test_metric_value_unavailable_requires_reason(self):
        with self.assertRaises(ValidationError):
            MetricValue.model_validate({"status": "unavailable", "value": None})

    def test_retrieval_metrics_rejects_unknown_judgments(self):
        with self.assertRaises(ValidationError):
            RetrievalMetrics.model_validate(
                {"stage": "bm25", "case_id": "DEV-R01", "k": 5,
                 "recall_at_k": {"status": "unavailable", "value": None, "reason": "x"},
                 "precision_at_k": {"status": "unavailable", "value": None, "reason": "x"},
                 "mrr": {"status": "unavailable", "value": None, "reason": "x"},
                 "ndcg_at_k": {"status": "unavailable", "value": None, "reason": "x"},
                 "judgments": "guessing"})

    def test_semantic_label_bounds(self):
        SemanticLabel.model_validate(
            {"correctness": 5, "completeness": 4, "faithfulness": 3})
        with self.assertRaises(ValidationError) as ctx:
            SemanticLabel.model_validate(
                {"correctness": 6, "completeness": 4, "faithfulness": 3})
        self.assertIn("correctness", str(ctx.exception))
        with self.assertRaises(ValidationError):
            SemanticLabel.model_validate(
                {"correctness": 0, "completeness": 4, "faithfulness": 3})

    def test_fact_check_status_enum(self):
        FactCheck.model_validate({"fact_id": "f1", "required": True,
                                  "status": "correct"})
        with self.assertRaises(ValidationError):
            FactCheck.model_validate({"fact_id": "f1", "required": True,
                                      "status": "kind_of_correct"})

    def test_case_status_uses_runner_vocabulary(self):
        values = {s.value for s in CaseStatus}
        # The legacy baseline_runner vocabulary stays intact; v2 adds
        # 'incomplete' for missing mandatory semantic evaluations.
        self.assertEqual(values, {"pass", "fail", "not_evaluated",
                                  "incomplete"})
        for status in ("pass", "fail", "not_evaluated"):
            self.assertIn(status, values)

    def test_expected_route_and_behavior_enums(self):
        self.assertEqual({r.value for r in ExpectedRoute},
                         {"general", "analytical", "hybrid"})
        self.assertEqual({b.value for b in ExpectedBehavior},
                         {"answer", "clarify", "abstain"})

    def test_all_dataset_enums_closed(self):
        self.assertEqual({s.value for s in Scope},
                         {"products", "internal", "policy_corpus", "knowledge_corpus",
                          "response_behavior", "data_coverage", "selected_period"})
        self.assertEqual({o.value for o in Ordering},
                         {"descending_by_actual_cost", "exact_source_order",
                          "complete_set_unordered"})
        self.assertEqual({m.value for m in SelectionMode}, {"weeks", "days", "months"})
        self.assertEqual({p.value for p in PeriodRelevance},
                         {"required", "not_used_general_route",
                          "requested_but_unsupported", "needed_but_underspecified"})
        self.assertEqual({e.value for e in EntityType},
                         {"scope_aggregate", "aws_service_rank", "aws_service",
                          "division_rank", "division", "product", "budget_aggregate",
                          "variance_scope_aggregate", "budget_file_column_sum",
                          "policy", "policy_rule", "product_rank",
                          "knowledge_guidance", "response_action", "data_scope",
                          "service_universe", "clarification_request",
                          "selected_period_context"})
        self.assertEqual({c.value for c in CaseCategory},
                         {"analytical", "knowledge_rag", "hybrid",
                          "unsupported_or_ambiguous"})


if __name__ == "__main__":
    unittest.main()
