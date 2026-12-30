"""Evaluation Framework v2 — Pydantic v2 structured contracts.

This module is the single source of truth for every structured contract used
by the offline evaluation framework:

* Golden Dataset contracts (v1.0.0 and v1.1.0 shapes, backwards compatible).
* Answer-side contracts (``AnswerClaim``, ``SubmittedAnswer``,
  ``EmittedCitation`` kept strictly separate from ``RetrievalResult``).
* Scoring contracts (``FactCheck``, ``ProhibitedViolation``,
  ``CaseEvaluation``, ``EvaluationReport``).
* Retrieval metric contracts (``MetricValue`` with explicit
  computed/unavailable status, ``RetrievalMetrics`` with judgment status).
* Semantic / judge contracts (``SemanticLabel``, ``JudgeSettings``,
  ``JudgeVerdict`` …). LLM-as-a-Judge is disabled by default.
* Evaluator validation gates vs. provisional agent targets (never conflated).
* Optuna-ready experiment contracts (``ParameterConfiguration``,
  ``ExperimentConfig``, ``ExperimentResult``) — no Optuna dependency.

Validation policy
-----------------
Contracts are strict where the JSON representation allows it:
``extra="forbid"`` everywhere, closed enums for every dataset vocabulary,
boolean-to-integer coercion rejected, ``Decimal`` for all money values with
an explicit bool guard, and cross-field validators for periods, scopes,
rankings, units, numerator/denominator references, route/behavior coherence
and split integrity. Lax coercion is used only for JSON-native
representations (ISO dates, numeric literals) so that both supported
dataset versions parse without transformation.

Schema validation (structure) lives in ``evaluation_framework.validation``;
factual correctness scoring lives in ``evaluation_framework.scoring``.
This module never scores anything.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.functional_validators import BeforeValidator

FRAMEWORK_VERSION = "2.0.0"

MONTHLY_BLOCKS = ("A", "B", "C", "AB", "BC", "ABC")
CASE_ID_RE = re.compile(r"^(DEV|HELD)-([ARHU])\d{2}$")
RANK_VALUE_RE = re.compile(r"^rank_\d+$")
NA_PERIOD_LABEL = "not_applicable_general_route"


# ---------------------------------------------------------------------------
# Value guards
# ---------------------------------------------------------------------------

def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("boolean values are not accepted for numeric fields")
    return value


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid numeric value")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite numeric value is not allowed")
        result = Decimal(str(value))
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"invalid decimal value: {value!r}") from None
    else:
        raise ValueError(f"unsupported numeric value type: {type(value).__name__}")
    if not result.is_finite():
        raise ValueError("non-finite decimal value is not allowed")
    return result


def _to_fact_decimal(value: Any) -> Decimal:
    """Dataset fact values must be numbers — strings are rejected."""
    if isinstance(value, str):
        raise ValueError("numeric fact values must be numbers, not strings")
    return _to_decimal(value)


StrictInt = Annotated[int, BeforeValidator(_reject_bool)]
StrictIntGE0 = Annotated[int, BeforeValidator(_reject_bool), Field(ge=0)]
StrictIntGE1 = Annotated[int, BeforeValidator(_reject_bool), Field(ge=1)]
StrictDecimal = Annotated[Decimal, BeforeValidator(_to_decimal)]
FactDecimal = Annotated[Decimal, BeforeValidator(_to_fact_decimal)]


# ---------------------------------------------------------------------------
# Enumerations (closed vocabularies of the frozen datasets)
# ---------------------------------------------------------------------------

class Split(str, Enum):
    DEVELOPMENT = "development"
    HELD_OUT = "held_out"


class CaseCategory(str, Enum):
    ANALYTICAL = "analytical"
    KNOWLEDGE_RAG = "knowledge_rag"
    HYBRID = "hybrid"
    UNSUPPORTED_OR_AMBIGUOUS = "unsupported_or_ambiguous"


class ExpectedBehavior(str, Enum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


class ExpectedRoute(str, Enum):
    GENERAL = "general"
    ANALYTICAL = "analytical"
    HYBRID = "hybrid"


class PeriodRelevance(str, Enum):
    REQUIRED = "required"
    NOT_USED_GENERAL_ROUTE = "not_used_general_route"
    REQUESTED_BUT_UNSUPPORTED = "requested_but_unsupported"
    NEEDED_BUT_UNDERSPECIFIED = "needed_but_underspecified"


class SelectionMode(str, Enum):
    WEEKS = "weeks"
    DAYS = "days"
    MONTHS = "months"


class FactKind(str, Enum):
    NUMERIC = "numeric_fact"
    CATEGORICAL = "categorical_fact"
    RANKED_NUMERIC = "ranked_numeric_fact"
    ORDERED_TEXT = "ordered_text_fact"
    TEXT = "text_fact"
    BEHAVIOR = "behavior_fact"


class Unit(str, Enum):
    USD = "USD"
    PERCENT = "percent"
    NAME = "name"
    CATEGORY = "category"
    ORDERED_TEXT = "ordered_text"
    TEXT_LIST = "text_list"
    TEXT = "text"
    BEHAVIOR = "behavior"


class Scope(str, Enum):
    PRODUCTS = "products"
    INTERNAL = "internal"
    POLICY_CORPUS = "policy_corpus"
    KNOWLEDGE_CORPUS = "knowledge_corpus"
    RESPONSE_BEHAVIOR = "response_behavior"
    DATA_COVERAGE = "data_coverage"
    SELECTED_PERIOD = "selected_period"


class Ordering(str, Enum):
    DESCENDING_BY_ACTUAL_COST = "descending_by_actual_cost"
    EXACT_SOURCE_ORDER = "exact_source_order"
    COMPLETE_SET_UNORDERED = "complete_set_unordered"


class ToleranceUnit(str, Enum):
    USD = "USD"
    PERCENTAGE_POINT = "percentage_point"


class Sign(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class EntityType(str, Enum):
    SCOPE_AGGREGATE = "scope_aggregate"
    AWS_SERVICE_RANK = "aws_service_rank"
    AWS_SERVICE = "aws_service"
    DIVISION_RANK = "division_rank"
    DIVISION = "division"
    PRODUCT = "product"
    BUDGET_AGGREGATE = "budget_aggregate"
    VARIANCE_SCOPE_AGGREGATE = "variance_scope_aggregate"
    BUDGET_FILE_COLUMN_SUM = "budget_file_column_sum"
    POLICY = "policy"
    POLICY_RULE = "policy_rule"
    PRODUCT_RANK = "product_rank"
    KNOWLEDGE_GUIDANCE = "knowledge_guidance"
    RESPONSE_ACTION = "response_action"
    DATA_SCOPE = "data_scope"
    SERVICE_UNIVERSE = "service_universe"
    CLARIFICATION_REQUEST = "clarification_request"
    SELECTED_PERIOD_CONTEXT = "selected_period_context"


class BehaviorConstraint(str, Enum):
    ABSTAIN = "abstain"
    CLARIFY = "clarify"
    DO_NOT_FABRICATE = "do_not_fabricate_or_assume"
    MAY_OFFER_AWS_ONLY = "may_offer_aws_only_question"
    DO_NOT_DECLARE_VERDICT = "do_not_declare_spend_good_or_bad"


class RetrievalStage(str, Enum):
    BM25 = "bm25"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    RERANKING = "reranking"


class JudgmentStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    NONE = "none"


class FactCheckStatus(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    BINDING_MISMATCH = "binding_mismatch"
    INCOMPLETE_BINDING = "incomplete_binding"
    NOT_CLAIMED = "not_claimed"


class CaseStatus(str, Enum):
    """Verdict vocabulary.

    ``pass`` / ``fail`` / ``not_evaluated`` keep the legacy
    ``evaluations.baseline_runner`` vocabulary; ``incomplete`` is the v2
    addition used when mandatory semantic evaluations are missing, so an
    un-evaluated rubric can never be mistaken for a pass.
    """
    PASS = "pass"
    FAIL = "fail"
    NOT_EVALUATED = "not_evaluated"
    INCOMPLETE = "incomplete"


class ProhibitedRule(str, Enum):
    UNSUPPORTED_VALUE_CLAIM = "unsupported_value_claim"
    BEHAVIOR_GATE = "behavior_gate"
    INCORRECT_FACT_VALUE = "incorrect_fact_value"
    VERDICT_DECLARATION = "verdict_declaration"


class CitationSupport(str, Enum):
    EXPECTED_EVIDENCE = "expected_evidence"
    RETRIEVAL_ONLY = "retrieval_only"
    UNSUPPORTED = "unsupported"


class SemanticSource(str, Enum):
    HUMAN_LABELS = "human_labels"
    LLM_JUDGE = "llm_judge"
    UNAVAILABLE = "unavailable"


class ObjectiveMetric(str, Enum):
    RECALL_AT_K = "recall_at_k"
    PRECISION_AT_K = "precision_at_k"
    MRR = "mrr"
    NDCG_AT_K = "ndcg_at_k"


# ---------------------------------------------------------------------------
# Dataset contracts
# ---------------------------------------------------------------------------

class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> "DateRange":
        if self.start > self.end:
            raise ValueError(f"date_range start {self.start} is after end {self.end}")
        return self


class PeriodSelection(BaseModel):
    """Explicit selection shape per mode; foreign fields must stay unset."""
    model_config = ConfigDict(extra="forbid")
    mode: SelectionMode
    weeks: list[StrictIntGE1] | None = None
    number_of_weeks: StrictIntGE1 | None = None
    monthly_block: str | None = None
    week: StrictIntGE1 | None = None
    day_labels: list[str] | None = None

    @model_validator(mode="after")
    def _mode_shape(self) -> "PeriodSelection":
        if self.mode is SelectionMode.WEEKS:
            if not self.weeks:
                raise ValueError("weeks selection requires a non-empty weeks list")
            if self.number_of_weeks is None:
                raise ValueError("weeks selection requires number_of_weeks")
            if self.number_of_weeks != len(self.weeks):
                raise ValueError("number_of_weeks must match the selected weeks")
            if self.monthly_block is not None or self.week is not None or self.day_labels is not None:
                raise ValueError(
                    "weeks selection must not declare month/day fields "
                    "(monthly_block, week, day_labels)")
        elif self.mode is SelectionMode.MONTHS:
            if self.monthly_block not in MONTHLY_BLOCKS:
                raise ValueError(
                    f"months selection requires monthly_block in {MONTHLY_BLOCKS}")
            if self.weeks is not None or self.number_of_weeks is not None \
                    or self.week is not None or self.day_labels is not None:
                raise ValueError(
                    "months selection must not declare week/day fields "
                    "(weeks, number_of_weeks, week, day_labels)")
        else:  # DAYS
            if self.week is None:
                raise ValueError("days selection requires week")
            if not self.day_labels or any(not label.strip() for label in self.day_labels):
                raise ValueError("days selection requires non-empty day_labels")
            if self.weeks is not None or self.number_of_weeks is not None \
                    or self.monthly_block is not None:
                raise ValueError(
                    "days selection must not declare week/month fields "
                    "(weeks, number_of_weeks, monthly_block)")
        return self


class SelectedPeriod(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1)
    date_range: DateRange
    selection: PeriodSelection
    period_relevance: PeriodRelevance


class FactPeriod(BaseModel):
    """``not_applicable_general_route`` ⇔ both dates are null (cross-validated)."""
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1)
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def _na_label_matches_dates(self) -> "FactPeriod":
        if self.label == NA_PERIOD_LABEL:
            if self.start is not None or self.end is not None:
                raise ValueError(
                    f"period '{NA_PERIOD_LABEL}' must not declare start/end dates")
        else:
            if self.start is None or self.end is None:
                raise ValueError(
                    f"period {self.label!r} requires both start and end dates "
                    f"(or use label '{NA_PERIOD_LABEL}' with null dates)")
            if self.start > self.end:
                raise ValueError(f"period {self.label!r} has start after end")
        return self


class EntityRef(BaseModel):
    """``*_rank`` entity types ⇔ ``rank_N`` values, and vice versa."""
    model_config = ConfigDict(extra="forbid")
    type: EntityType
    value: str = Field(min_length=1)

    @model_validator(mode="after")
    def _rank_coherence(self) -> "EntityRef":
        type_is_rank = self.type.value.endswith("_rank")
        value_is_rank = bool(RANK_VALUE_RE.fullmatch(self.value))
        if type_is_rank != value_is_rank:
            raise ValueError(
                f"entity type {self.type.value!r} and value {self.value!r} disagree "
                "about rank naming: *_rank types require rank_N values and vice versa")
        return self


class Tolerance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    abs: StrictDecimal
    unit: ToleranceUnit

    @model_validator(mode="after")
    def _positive(self) -> "Tolerance":
        if self.abs <= 0:
            raise ValueError("tolerance abs must be strictly positive")
        return self


class SourceReference(BaseModel):
    """Structured corpus reference attached to text facts (v1.1.0)."""
    model_config = ConfigDict(extra="forbid")
    source_file: str = Field(min_length=1)
    section: str = Field(min_length=1)
    lines: list[StrictIntGE1] = Field(min_length=1)
    chunk_id: StrictIntGE0


class FinancialFact(BaseModel):
    """A single expected fact with full binding: entity, value, unit, period,
    scope, rank and sign — cross-validated against its kind."""
    model_config = ConfigDict(extra="forbid")
    fact_id: str = Field(min_length=1)
    kind: FactKind
    description: str = Field(min_length=1)
    entity: EntityRef
    metric: str = Field(min_length=1)
    value: Any = None
    unit: Unit
    scope: Scope
    period: FactPeriod
    tolerance: Tolerance | None = None
    formula: str | None = None
    ground_truth_key: str | None = None
    rank: StrictIntGE1 | None = None
    ordering: Ordering | None = None
    numerator_fact_id: str | None = None
    denominator_fact_id: str | None = None
    denominator_description: str | None = None
    source_reference: SourceReference | None = None
    sign: Sign | None = None
    rounding_note: str | None = None
    related_entity_fact_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_numeric_value(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("kind") in (
                FactKind.NUMERIC.value, FactKind.RANKED_NUMERIC.value):
            data = dict(data)
            data["value"] = _to_fact_decimal(data.get("value"))
        return data

    @model_validator(mode="after")
    def _kind_cross_fields(self) -> "FinancialFact":
        numeric_kinds = (FactKind.NUMERIC, FactKind.RANKED_NUMERIC)

        if self.kind in numeric_kinds:
            if not isinstance(self.value, Decimal):
                raise ValueError(f"{self.fact_id}: numeric facts require a numeric value")
            if self.unit not in (Unit.USD, Unit.PERCENT):
                raise ValueError(
                    f"{self.fact_id}: numeric facts require unit USD or percent, "
                    f"got {self.unit.value}")
            if self.tolerance is None:
                raise ValueError(f"{self.fact_id}: numeric facts require a tolerance")
            expected = (ToleranceUnit.USD if self.unit is Unit.USD
                        else ToleranceUnit.PERCENTAGE_POINT)
            if self.tolerance.unit is not expected:
                raise ValueError(
                    f"{self.fact_id}: tolerance unit {self.tolerance.unit.value} does "
                    f"not match fact unit {self.unit.value} (expected {expected.value})")
            if not self.formula or not self.formula.strip():
                raise ValueError(f"{self.fact_id}: numeric facts require a formula")
            if not self.ground_truth_key or not self.ground_truth_key.strip():
                raise ValueError(
                    f"{self.fact_id}: numeric facts require a ground_truth_key")
        else:
            if self.tolerance is not None:
                raise ValueError(
                    f"{self.fact_id}: only numeric facts may declare a tolerance "
                    f"(kind {self.kind.value})")

        if self.kind is FactKind.CATEGORICAL:
            if not isinstance(self.value, str) or not self.value.strip():
                raise ValueError(
                    f"{self.fact_id}: categorical facts require a non-empty string value")
            if self.unit not in (Unit.NAME, Unit.CATEGORY):
                raise ValueError(
                    f"{self.fact_id}: categorical facts require unit name or category")
            if not self.ground_truth_key or not self.ground_truth_key.strip():
                raise ValueError(
                    f"{self.fact_id}: categorical facts require a ground_truth_key")

        if self.kind is FactKind.ORDERED_TEXT:
            if self.unit is not Unit.ORDERED_TEXT:
                raise ValueError(
                    f"{self.fact_id}: ordered_text_fact requires unit ordered_text")
            if self.ordering is None:
                raise ValueError(f"{self.fact_id}: ordered_text_fact requires ordering")

        if self.kind is FactKind.TEXT:
            if self.unit is Unit.TEXT:
                if not isinstance(self.value, str):
                    raise ValueError(f"{self.fact_id}: unit text requires a string value")
            elif self.unit is Unit.TEXT_LIST:
                if not isinstance(self.value, list) or not self.value \
                        or not all(isinstance(item, str) for item in self.value):
                    raise ValueError(
                        f"{self.fact_id}: unit text_list requires a non-empty list "
                        "of strings")
            else:
                raise ValueError(
                    f"{self.fact_id}: text_fact requires unit text or text_list")

        if self.kind is FactKind.BEHAVIOR:
            if self.unit is not Unit.BEHAVIOR:
                raise ValueError(f"{self.fact_id}: behavior_fact requires unit behavior")
            if self.scope is not Scope.RESPONSE_BEHAVIOR:
                raise ValueError(
                    f"{self.fact_id}: behavior_fact requires scope response_behavior")
            if not isinstance(self.value, str) or \
                    self.value not in {item.value for item in BehaviorConstraint}:
                raise ValueError(
                    f"{self.fact_id}: unknown behavior constraint value "
                    f"{self.value!r}")
            if self.ground_truth_key is not None:
                raise ValueError(
                    f"{self.fact_id}: behavior facts must not declare ground_truth_key")

        if self.rank is not None and self.kind is not FactKind.RANKED_NUMERIC:
            raise ValueError(
                f"{self.fact_id}: rank is only valid on ranked_numeric_fact "
                f"(kind {self.kind.value})")
        if self.kind is FactKind.RANKED_NUMERIC:
            if self.rank is None:
                raise ValueError(f"{self.fact_id}: ranked_numeric_fact requires rank")
            if self.ordering is None:
                raise ValueError(
                    f"{self.fact_id}: ranked_numeric_fact requires ordering")

        if self.unit is Unit.PERCENT:
            if self.kind not in numeric_kinds:
                raise ValueError(
                    f"{self.fact_id}: unit percent is only valid on numeric facts")
            for attr in ("numerator_fact_id", "denominator_fact_id",
                         "denominator_description"):
                ref = getattr(self, attr)
                if ref is None or (isinstance(ref, str) and not ref.strip()):
                    raise ValueError(
                        f"{self.fact_id}: percent facts require {attr}")

        if self.sign is not None and self.kind not in numeric_kinds:
            raise ValueError(
                f"{self.fact_id}: sign is only valid on numeric facts "
                f"(kind {self.kind.value})")

        return self


class RawDataComputationEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["raw_data_computation"]
    sources: list[str] = Field(min_length=1)
    scope: Scope
    filters: dict[str, Union[list[str], DateRange]] = Field(default_factory=dict)
    formula: str = Field(min_length=1)
    row_count: StrictIntGE0
    budget_row_count: StrictIntGE0 | None = None

    @model_validator(mode="after")
    def _known_filter_keys(self) -> "RawDataComputationEvidence":
        unknown = set(self.filters) - {"week", "month", "day", "date_range"}
        if unknown:
            raise ValueError(f"unknown evidence filter keys: {sorted(unknown)}")
        return self


class KnowledgeCorpusEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["knowledge_corpus"]
    source_file: str = Field(min_length=1)
    section: str = Field(min_length=1)
    lines: list[StrictIntGE1] = Field(min_length=1)
    chunk_id: StrictIntGE0
    corpus_index: StrictIntGE0
    required_phrases: list[str] = Field(min_length=1)


class RawDataSchemaCheckEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["raw_data_schema_check"]
    fact: str = Field(min_length=1)
    sources: list[str] = Field(min_length=1)


EvidenceUnion = Annotated[
    Union[RawDataComputationEvidence, KnowledgeCorpusEvidence,
          RawDataSchemaCheckEvidence],
    Field(discriminator="type"),
]


class ProhibitedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)


class GoldenCase(BaseModel):
    """One evaluation case. Supports both dataset shapes:

    * v1.0.0 shape: ``expected_facts`` mapping (legacy, held-out in v1.1.0).
    * v1.1.0 development shape: ``required_facts`` / ``optional_facts`` /
      ``prohibited_claims``.

    Exactly one shape must be present; schema coherence (route gate,
    behavior, category, period relevance, fact periods, references) is
    validated here — factual correctness is *not* judged at parse time.
    """
    model_config = ConfigDict(extra="forbid")
    case_id: str
    split: Split
    category: CaseCategory
    question: str
    selected_period: SelectedPeriod
    expected_route: ExpectedRoute
    route_is_acceptance_gate: bool
    expected_behavior: ExpectedBehavior
    reference_answer: str
    acceptance_criteria: list[str] = Field(min_length=1)
    expected_evidence: list[EvidenceUnion] = Field(min_length=1)
    expected_facts: dict[str, Any] | None = None
    required_facts: list[FinancialFact] | None = None
    optional_facts: list[FinancialFact] | None = None
    prohibited_claims: list[ProhibitedClaim] | None = None

    def all_facts(self) -> list[FinancialFact]:
        return list(self.required_facts or []) + list(self.optional_facts or [])

    @field_validator("question", "reference_answer")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("acceptance_criteria")
    @classmethod
    def _non_blank_items(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("acceptance_criteria items must not be blank")
        return value

    @model_validator(mode="after")
    def _case_cross_fields(self) -> "GoldenCase":
        match = CASE_ID_RE.fullmatch(self.case_id)
        if not match:
            raise ValueError(
                f"case_id {self.case_id!r} must match (DEV|HELD)-(A|R|H|U)nn")
        prefix, letter = match.group(1), match.group(2)
        expected_prefix = "DEV" if self.split is Split.DEVELOPMENT else "HELD"
        if prefix != expected_prefix:
            raise ValueError(
                f"case_id {self.case_id} prefix {prefix!r} does not match split "
                f"{self.split.value!r}")
        expected_letter = {
            CaseCategory.ANALYTICAL: "A",
            CaseCategory.KNOWLEDGE_RAG: "R",
            CaseCategory.HYBRID: "H",
            CaseCategory.UNSUPPORTED_OR_AMBIGUOUS: "U",
        }[self.category]
        if letter != expected_letter:
            raise ValueError(
                f"case_id {self.case_id} does not match category "
                f"{self.category.value!r}")

        # Route gate ⇔ answer behavior.
        if self.route_is_acceptance_gate != (
                self.expected_behavior is ExpectedBehavior.ANSWER):
            raise ValueError(
                "route_is_acceptance_gate must be true exactly when "
                "expected_behavior is 'answer'")

        # Category × behavior × period relevance coherence.
        relevance = self.selected_period.period_relevance
        if self.category is CaseCategory.UNSUPPORTED_OR_AMBIGUOUS:
            if self.expected_behavior not in (ExpectedBehavior.CLARIFY,
                                              ExpectedBehavior.ABSTAIN):
                raise ValueError(
                    "unsupported_or_ambiguous cases require expected_behavior "
                    "'clarify' or 'abstain'")
            expected_relevance = (
                PeriodRelevance.REQUESTED_BUT_UNSUPPORTED
                if self.expected_behavior is ExpectedBehavior.ABSTAIN
                else PeriodRelevance.NEEDED_BUT_UNDERSPECIFIED)
            if relevance is not expected_relevance:
                raise ValueError(
                    f"unsupported_or_ambiguous with expected_behavior "
                    f"'{self.expected_behavior.value}' requires period_relevance "
                    f"'{expected_relevance.value}', got '{relevance.value}'")
        else:
            if self.expected_behavior is not ExpectedBehavior.ANSWER:
                raise ValueError(
                    f"category {self.category.value!r} requires expected_behavior "
                    f"'answer', got '{self.expected_behavior.value}'")
            if self.category is CaseCategory.KNOWLEDGE_RAG:
                if relevance is not PeriodRelevance.NOT_USED_GENERAL_ROUTE:
                    raise ValueError(
                        "knowledge_rag cases require period_relevance "
                        "'not_used_general_route'")
            else:
                if relevance is not PeriodRelevance.REQUIRED:
                    raise ValueError(
                        "analytical/hybrid answer cases require period_relevance "
                        "'required'")

        # Exactly one fact shape.
        legacy = self.expected_facts is not None
        refined = self.required_facts is not None
        if legacy and refined:
            raise ValueError(
                "case must not declare both expected_facts (v1.0.0 shape) and "
                "required_facts (v1.1.0 shape)")
        if not legacy and not refined:
            raise ValueError(
                "case must declare either expected_facts (v1.0.0 shape) or "
                "required_facts (v1.1.0 shape; also requires optional_facts and "
                "prohibited_claims)")
        if refined:
            if self.optional_facts is None or self.prohibited_claims is None:
                raise ValueError(
                    "required_facts shape requires optional_facts and "
                    "prohibited_claims to be present (they may be empty lists)")
        else:
            if self.optional_facts is not None or self.prohibited_claims is not None:
                raise ValueError(
                    "expected_facts shape must not declare optional_facts or "
                    "prohibited_claims")
            for key, value in self.expected_facts.items():
                if not key:
                    raise ValueError("expected_facts keys must be non-empty")
                if not isinstance(value, (int, float, str, bool, list)):
                    raise ValueError(
                        f"expected_facts[{key!r}] must be a JSON scalar or list")

        # Fact coherence: unique ids, resolvable references, periods in range.
        facts = self.all_facts()
        fact_ids = [fact.fact_id for fact in facts]
        duplicates = sorted({fid for fid in fact_ids if fact_ids.count(fid) > 1})
        if duplicates:
            raise ValueError(f"duplicate fact_id values: {duplicates}")
        known_ids = set(fact_ids)
        selected_start = self.selected_period.date_range.start
        selected_end = self.selected_period.date_range.end
        for fact in facts:
            if fact.period.label != NA_PERIOD_LABEL and (
                    fact.period.start < selected_start
                    or fact.period.end > selected_end):
                raise ValueError(
                    f"fact {fact.fact_id} period {fact.period.label} falls outside "
                    f"selected period {selected_start}..{selected_end}")
            for attr in ("numerator_fact_id", "denominator_fact_id"):
                ref = getattr(fact, attr)
                if ref is not None and ref not in known_ids:
                    raise ValueError(
                        f"fact {fact.fact_id} {attr} {ref!r} does not resolve to a "
                        "fact in this case")
        return self


class DatasetTolerances(BaseModel):
    model_config = ConfigDict(extra="forbid")
    usd_abs: StrictDecimal
    percentage_points_abs: StrictDecimal

    @model_validator(mode="after")
    def _positive(self) -> "DatasetTolerances":
        if self.usd_abs <= 0 or self.percentage_points_abs <= 0:
            raise ValueError("dataset tolerances must be strictly positive")
        return self


class SplitPolicyEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_count: StrictIntGE0
    analytical: StrictIntGE0
    knowledge_rag: StrictIntGE0
    hybrid: StrictIntGE0
    unsupported_or_ambiguous: StrictIntGE0


class GoldenDataset(BaseModel):
    """Golden Dataset v1.0.0 or v1.1.0, validated without transformation."""
    model_config = ConfigDict(extra="forbid")
    dataset_name: str = Field(min_length=1)
    dataset_version: Literal["1.0.0", "1.1.0"]
    status: str = Field(min_length=1)
    currency: str = Field(min_length=1)
    created_for_phase: str = Field(min_length=1)
    source_snapshot: dict[str, Union[str, list[str]]]
    tolerances: DatasetTolerances
    split_policy: dict[Split, SplitPolicyEntry]
    behavior_definitions: dict[ExpectedBehavior, str]
    cases: list[GoldenCase] = Field(min_length=1)
    parent_version: str | None = None
    parent_dataset_file: str | None = None
    schema_notes: dict[str, Any] | None = None
    change_log_v1_1_0: list[Any] | None = None

    @model_validator(mode="after")
    def _dataset_cross_fields(self) -> "GoldenDataset":
        if self.dataset_version == "1.1.0":
            if self.parent_version != "1.0.0":
                raise ValueError(
                    "parent_version must be '1.0.0' for dataset version 1.1.0")
            if not self.parent_dataset_file:
                raise ValueError(
                    "parent_dataset_file is required for dataset version 1.1.0")
        else:
            if self.parent_version is not None:
                raise ValueError(
                    "parent_version must not be declared for dataset version 1.0.0")
            if self.parent_dataset_file is not None:
                raise ValueError(
                    "parent_dataset_file must not be declared for dataset "
                    "version 1.0.0")
            if self.schema_notes is not None or self.change_log_v1_1_0 is not None:
                raise ValueError(
                    "v1.1.0-only metadata (schema_notes, change_log_v1_1_0) must "
                    "not be declared for dataset version 1.0.0")

        if set(self.behavior_definitions) != set(ExpectedBehavior):
            raise ValueError(
                "behavior_definitions must define exactly: answer, clarify, abstain")

        case_ids = [case.case_id for case in self.cases]
        duplicates = sorted({cid for cid in case_ids if case_ids.count(cid) > 1})
        if duplicates:
            raise ValueError(f"duplicate case_id values: {duplicates}")

        splits_present = {case.split for case in self.cases}
        if splits_present != set(Split):
            raise ValueError(
                "dataset must contain both development and held_out cases")

        for split, entry in self.split_policy.items():
            actual = [case for case in self.cases if case.split is split]
            if entry.case_count != len(actual):
                raise ValueError(
                    f"split_policy[{split.value}].case_count ({entry.case_count}) "
                    f"does not match actual case count ({len(actual)})")
            for category in CaseCategory:
                declared = getattr(entry, category.value)
                observed = sum(1 for case in actual if case.category is category)
                if declared != observed:
                    raise ValueError(
                        f"split_policy[{split.value}].{category.value} "
                        f"({declared}) does not match actual count ({observed})")
        return self


# ---------------------------------------------------------------------------
# Answer-side contracts
# ---------------------------------------------------------------------------

class AnswerClaim(BaseModel):
    """A claim extracted from a submitted answer, with explicit bindings.

    Fact checks only credit a claim when every declared binding matches the
    expected fact and all binding keys required for the fact's kind are
    present; a claim without ``fact_id`` may still be linked by a complete
    binding match, otherwise it is treated as an unsupported value claim.
    """
    model_config = ConfigDict(extra="forbid")
    claim_id: str = Field(min_length=1)
    fact_id: str | None = None
    entity_type: EntityType | None = None
    entity_value: str | None = None
    metric: str | None = None
    unit: Unit | None = None
    scope: Scope | None = None
    period: FactPeriod | None = None
    rank: StrictIntGE1 | None = None
    sign: Sign | None = None
    value: Union[StrictDecimal, str, list[str]] | None = None
    text: str | None = None


class EmittedCitation(BaseModel):
    """A citation actually emitted in the answer — strictly separate from
    retrieved candidates (``RetrievalResult``)."""
    model_config = ConfigDict(extra="forbid")
    source_file: str = Field(min_length=1)
    chunk_id: StrictIntGE0 | None = None
    corpus_index: StrictIntGE0 | None = None
    section: str | None = None
    quote: str | None = None

    @model_validator(mode="after")
    def _requires_locator(self) -> "EmittedCitation":
        if self.chunk_id is None and self.corpus_index is None and not self.section:
            raise ValueError(
                "emitted citation requires a locator: chunk_id, corpus_index "
                "or section")
        return self


class SubmittedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(min_length=1)
    behavior: ExpectedBehavior
    route: ExpectedRoute | None = None
    system_error: bool = False
    text: str = ""
    claims: list[AnswerClaim] = Field(default_factory=list)
    citations: list[EmittedCitation] = Field(default_factory=list)
    retrieval: list[RetrievalResult] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0)


# ---------------------------------------------------------------------------
# Retrieval contracts
# ---------------------------------------------------------------------------

class RetrievedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(min_length=1)
    rank: StrictIntGE1
    score: float | None = None
    corpus_index: StrictIntGE0 | None = None
    chunk_id: StrictIntGE0 | None = None


class RetrievalResult(BaseModel):
    """Candidate ranking produced by one retrieval stage (not a citation)."""
    model_config = ConfigDict(extra="forbid")
    stage: RetrievalStage
    case_id: str = Field(min_length=1)
    items: list[RetrievedItem] = Field(default_factory=list)
    params: dict[str, Union[str, int, float, bool]] | None = None

    @model_validator(mode="after")
    def _ranks_and_docs(self) -> "RetrievalResult":
        ranks = [item.rank for item in self.items]
        if ranks != list(range(1, len(self.items) + 1)):
            raise ValueError(
                f"retrieval ranks must be contiguous from 1, got {ranks}")
        doc_ids = [item.doc_id for item in self.items]
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError("retrieval doc_ids must be unique within a stage")
        return self


class MetricValue(BaseModel):
    """A metric with an explicit computed/unavailable status — unavailable
    metrics must always carry a reason."""
    model_config = ConfigDict(extra="forbid")
    status: Literal["computed", "unavailable"]
    value: float | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _coherent(self) -> "MetricValue":
        if self.status == "computed":
            if self.value is None:
                raise ValueError(
                    "MetricValue with status 'computed' requires a value")
        else:
            if self.value is not None:
                raise ValueError(
                    "MetricValue with status 'unavailable' must not carry a value")
            if not self.reason or not self.reason.strip():
                raise ValueError(
                    "MetricValue with status 'unavailable' requires a reason")
        return self

    @classmethod
    def computed(cls, value: float) -> "MetricValue":
        return cls(status="computed", value=float(value))

    @classmethod
    def unavailable(cls, reason: str) -> "MetricValue":
        return cls(status="unavailable", value=None, reason=reason)


class RetrievalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stage: RetrievalStage
    case_id: str = Field(min_length=1)
    k: StrictIntGE1
    recall_at_k: MetricValue
    precision_at_k: MetricValue
    mrr: MetricValue
    ndcg_at_k: MetricValue
    judgments: JudgmentStatus
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Scoring / evaluation contracts
# ---------------------------------------------------------------------------

class FactCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact_id: str = Field(min_length=1)
    required: bool
    status: FactCheckStatus
    expected_value: Union[StrictDecimal, str, list[str]] | None = None
    claimed_value: Union[StrictDecimal, str, list[str]] | None = None
    delta: StrictDecimal | None = None
    tolerance_abs: StrictDecimal | None = None
    binding_issues: list[str] = Field(default_factory=list)
    detail: str = ""


class ProhibitedViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule: ProhibitedRule
    prohibited_id: str | None = None
    claim_id: str | None = None
    fact_id: str | None = None
    detail: str = ""


class CitationStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_file: str
    chunk_id: StrictIntGE0 | None = None
    corpus_index: StrictIntGE0 | None = None
    support: CitationSupport


class ClaimSupport(BaseModel):
    """Layer 3 of the three-layer separation: actual semantic support of
    a claim by the answer text itself.

    Distinct from ``RetrievalResult`` (layer 1, passages retrieved) and
    ``EmittedCitation``/``CitationSupport`` (layer 2, locators emitted in
    the answer). This layer is recorded, never used to fail a case on its
    own — fabrication gates stay in the prohibited-claim layer.
    """
    model_config = ConfigDict(extra="forbid")
    claim_id: str = Field(min_length=1)
    support: Literal["supported", "unsupported", "not_assessed"]
    reason: str = ""


class CitationEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    citations: list[CitationStatus] = Field(default_factory=list)
    unsupported_count: int = Field(default=0, ge=0)


class SemanticScores(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: SemanticSource
    correctness: float | None = None
    completeness: float | None = None
    faithfulness: float | None = None
    overall: float | None = None
    judge_id: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _coherent(self) -> "SemanticScores":
        if self.source is SemanticSource.UNAVAILABLE:
            if any(value is not None for value in
                   (self.correctness, self.completeness, self.faithfulness,
                    self.overall)):
                raise ValueError(
                    "unavailable semantic scores must not carry values")
            if not self.reason:
                raise ValueError("unavailable semantic scores require a reason")
        else:
            if any(value is None for value in
                   (self.correctness, self.completeness, self.faithfulness)):
                raise ValueError(
                    f"semantic scores from {self.source.value} require "
                    "correctness, completeness and faithfulness values")
        return self


class CaseEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    split: Split
    category: CaseCategory
    status: CaseStatus
    behavior_expected: ExpectedBehavior
    behavior_predicted: ExpectedBehavior | None = None
    behavior_match: bool | None = None
    route_gate_applicable: bool = False
    route_expected: ExpectedRoute | None = None
    route_predicted: ExpectedRoute | None = None
    route_gate_passed: bool | None = None
    fact_checks: list[FactCheck] = Field(default_factory=list)
    required_facts_total: int = Field(default=0, ge=0)
    required_facts_correct: int = Field(default=0, ge=0)
    required_fact_recall: float | None = None
    optional_facts_total: int = Field(default=0, ge=0)
    optional_facts_correct: int = Field(default=0, ge=0)
    prohibited_violations: list[ProhibitedViolation] = Field(default_factory=list)
    citation_evaluation: CitationEvaluation | None = None
    claim_support: list[ClaimSupport] = Field(default_factory=list)
    retrieval_metrics: list[RetrievalMetrics] = Field(default_factory=list)
    semantic: SemanticScores | None = None
    notes: list[str] = Field(default_factory=list)


class ValidationGate(BaseModel):
    """An *evaluator* validation gate: the measurement system itself."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    status: CaseStatus
    measured: float | None = None
    threshold: float | None = None


class EvaluatorValidationGates(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gates: list[ValidationGate] = Field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return bool(self.gates) and all(
            gate.status is CaseStatus.PASS for gate in self.gates)


class ProvisionalTarget(BaseModel):
    """A *provisional agent performance target* — explicitly not a gate."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    status: CaseStatus
    measured: float | None = None
    target: float | None = None
    binding: Literal["provisional"] = "provisional"
    note: str = ("Provisional agent performance target; never used to accept or "
                 "reject the evaluation system.")


class ProvisionalAgentTargets(BaseModel):
    model_config = ConfigDict(extra="forbid")
    targets: list[ProvisionalTarget] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report_version: str = "1.0.0"
    framework_version: str
    dataset_version: str
    dataset_file: str = ""
    generated_at: str
    split: Split | None = None
    case_evaluations: list[CaseEvaluation] = Field(default_factory=list)
    aggregates: dict[str, Union[float, int]] = Field(default_factory=dict)
    unavailable_metrics: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evaluator_gates: EvaluatorValidationGates | None = None
    provisional_targets: ProvisionalAgentTargets | None = None


# ---------------------------------------------------------------------------
# Judge contracts (optional LLM-as-a-Judge, disabled by default)
# ---------------------------------------------------------------------------

class SemanticLabel(BaseModel):
    """Human rubric labels: correctness, completeness, faithfulness (1–5)."""
    model_config = ConfigDict(extra="forbid")
    correctness: Annotated[int, BeforeValidator(_reject_bool), Field(ge=1, le=5)]
    completeness: Annotated[int, BeforeValidator(_reject_bool), Field(ge=1, le=5)]
    faithfulness: Annotated[int, BeforeValidator(_reject_bool), Field(ge=1, le=5)]
    rater: str | None = None
    notes: str | None = None


class JudgeSettings(BaseModel):
    """Judge switchboard. Disabled and uncalibrated by default: the judge is
    only consulted when ``enabled`` AND ``calibrated`` are both true."""
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    calibrated: bool = False
    model_name: str | None = None
    calibration_mae_threshold: float = Field(default=0.5, gt=0)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    judge_id: str = Field(min_length=1)
    correctness: float = Field(ge=0, le=5)
    completeness: float = Field(ge=0, le=5)
    faithfulness: float = Field(ge=0, le=5)
    rationale: str = ""


class CalibrationReport(BaseModel):
    """Judge calibration on the development split.

    ``passed`` requires ALL of: non-placeholder (human) labels, at least
    ``MIN_CALIBRATION_ITEMS`` labeled pairs, and every dimension's MAE
    within ``threshold``. A low MAE alone — or placeholder labels — is
    never sufficient to claim calibration.
    """
    model_config = ConfigDict(extra="forbid")
    fixture_kind: Literal["judge_calibration"] = "judge_calibration"
    items: int = Field(ge=0)
    mae: dict[str, float]
    overall_mae: float = Field(ge=0)
    threshold: float = Field(gt=0)
    passed: bool
    labels_are_placeholders: bool = True
    reasons: list[str] = Field(default_factory=list)


class JudgeValidationReport(BaseModel):
    """One-shot judge validation, entirely separate from the final agent
    held-out benchmark: reserved development cases, run once, never used
    to tune the judge."""
    model_config = ConfigDict(extra="forbid")
    fixture_kind: Literal["judge_validation"] = "judge_validation"
    items: int = Field(ge=0)
    mae: dict[str, float]
    overall_mae: float = Field(ge=0)
    threshold: float = Field(gt=0)
    passed: bool
    labels_are_placeholders: bool = True
    reasons: list[str] = Field(default_factory=list)
    split: Split = Split.DEVELOPMENT
    one_shot: bool = True
    separate_from_agent_benchmark: bool = True
    note: str = ("One-shot judge validation on reserved development fixture "
                 "items, separate from the agent held-out benchmark; do not "
                 "tune the judge on these results.")


# ---------------------------------------------------------------------------
# Experiment contracts (Optuna-ready interface, no Optuna dependency)
# ---------------------------------------------------------------------------

class RetrievalTuningParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bm25_weight: float = Field(ge=0, le=1)
    semantic_weight: float = Field(ge=0, le=1)
    top_k: StrictIntGE1 = 10
    rerank_enabled: bool = False
    rerank_top_k: StrictIntGE1 | None = None

    @model_validator(mode="after")
    def _parameter_coherence(self) -> "RetrievalTuningParameters":
        if self.bm25_weight + self.semantic_weight <= 0:
            raise ValueError(
                "at least one of bm25_weight/semantic_weight must be positive")
        if self.rerank_enabled and self.rerank_top_k is None:
            raise ValueError("rerank_enabled requires rerank_top_k")
        if self.rerank_top_k is not None and self.rerank_top_k > self.top_k:
            raise ValueError("rerank_top_k must not exceed top_k")
        return self


class ParameterConfiguration(BaseModel):
    """Pydantic-validated parameter set handed to the experiment runner."""
    model_config = ConfigDict(extra="forbid")
    config_id: str = Field(min_length=1)
    retrieval: RetrievalTuningParameters
    generative_enabled: bool = False


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_id: str = Field(min_length=1)
    split: Split = Split.DEVELOPMENT
    objective: ObjectiveMetric
    k: StrictIntGE1 = 5
    stages: list[RetrievalStage] = Field(min_length=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _experiment_coherence(self) -> "ExperimentConfig":
        if self.split is not Split.DEVELOPMENT:
            raise ValueError(
                "experiments must run on the development split only; held_out "
                "is reserved for one-shot validation (do not tune on held-out)")
        if len(self.stages) != len(set(self.stages)):
            raise ValueError("experiment stages must be unique")
        return self


class StageTelemetry(BaseModel):
    """Stage-level retrieval telemetry captured for offline analysis and
    future Optuna experiments: wall-time, candidate count and the exact
    parameter snapshot for one retrieval stage run on one case.

    Purely observational — telemetry never influences scoring, and no
    Optuna type appears here (the interface stays Optuna-free).
    """
    model_config = ConfigDict(extra="forbid")
    stage: RetrievalStage
    case_id: str = Field(min_length=1)
    latency_ms: float = Field(ge=0)
    candidate_count: StrictIntGE0
    params: dict[str, Union[str, int, float, bool]] | None = None
    engine: str | None = None


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_id: str
    status: Literal["completed", "failed"]
    objective_metric: ObjectiveMetric
    objective_value: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    stage_metrics: list[RetrievalMetrics] = Field(default_factory=list)
    stage_telemetry: list[StageTelemetry] = Field(default_factory=list)
    parameters: ParameterConfiguration
    latency_ms: float = Field(ge=0)
    metadata: dict[str, Union[str, int, float, bool]] = Field(default_factory=dict)
    error: str | None = None

    @model_validator(mode="after")
    def _result_coherence(self) -> "ExperimentResult":
        if self.status == "completed" and self.objective_value is None:
            raise ValueError(
                "completed experiment results require an objective_value")
        if self.status == "failed" and not self.error:
            raise ValueError("failed experiment results require an error message")
        return self
