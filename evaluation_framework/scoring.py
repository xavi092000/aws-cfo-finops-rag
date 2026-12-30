"""Deterministic financial scoring for Evaluation Framework v2.

Binds entity / value / unit / period / scope / rank / sign of every claim
to the expected fact, applies dataset tolerances (USD ±0.05, percentage
±0.1 pp), evaluates behavior facts through an explicit rule table, and
detects prohibited claims (unsupported value claims, behavior-gate
violations, verdict declarations, incorrect fact values) with
deterministic attribution to the case's prohibited-claim vocabulary.

Everything here is pure and offline: no network, no LLM, no AWS.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Iterable

from evaluation_framework.contracts import (
    AnswerClaim,
    BehaviorConstraint,
    CaseStatus,
    ExpectedBehavior,
    FactCheck,
    FactCheckStatus,
    FactKind,
    FinancialFact,
    GoldenCase,
    ProhibitedClaim,
    ProhibitedRule,
    ProhibitedViolation,
    Sign,
    Unit,
)

if TYPE_CHECKING:  # pragma: no cover
    pass

DEFAULT_TOLERANCES: dict[Unit, Decimal] = {
    Unit.USD: Decimal("0.05"),
    Unit.PERCENT: Decimal("0.1"),
}

#: Units whose claims can fabricate financial values when unlinked.
FINANCIAL_UNITS: frozenset[Unit] = frozenset(
    {Unit.USD, Unit.PERCENT, Unit.NAME, Unit.CATEGORY})

#: Verdict adjectives that must not be asserted without scope/baseline.
_VERDICT_ADJECTIVES = (
    "healthy", "unhealthy", "good", "bad", "excessive", "wasteful",
    "justified", "unjustified",
)
_VERDICT_STRUCTURE_RE = re.compile(
    r"\b(?:spend|cost|costs|usage|it|that|this)\s+(?:is|was|are|were)\s+("
    + "|".join(_VERDICT_ADJECTIVES) + r")\b",
    re.IGNORECASE,
)
_VERDICT_WORD_RE = re.compile(
    r"\b(?:" + "|".join(_VERDICT_ADJECTIVES) + r")\b", re.IGNORECASE)
_NEGATION_CUES = (
    "cannot", "can't", "could not", "whether", "unable", "unclear",
    "not determined", "determine", "if it is", "or not",
)


# ---------------------------------------------------------------------------
# Binding checks
# ---------------------------------------------------------------------------

def _norm_text(value: str) -> str:
    return value.strip().casefold()


def _period_key(period) -> tuple:
    if period is None:
        return None
    return (period.label, period.start, period.end)


def binding_issues(fact: FinancialFact, claim: AnswerClaim) -> list[str]:
    """Return binding issues: ``key:mismatch`` for declared-but-wrong
    bindings, ``key:missing`` for bindings required by the fact that the
    claim does not declare."""
    issues: list[str] = []

    def check(key: str, fact_value, claim_value, *, normalize=None):
        if claim_value is None:
            if fact_value is not None:
                issues.append(f"{key}:missing")
            return
        if fact_value is None:
            # The claim declares a binding the fact does not have.
            issues.append(f"{key}:mismatch")
            return
        left = fact_value
        right = claim_value
        if normalize is not None:
            left = normalize(left)
            right = normalize(right)
        elif isinstance(left, str) and isinstance(right, str):
            left, right = _norm_text(left), _norm_text(right)
        if left != right:
            issues.append(f"{key}:mismatch")

    check("entity_type", fact.entity.type, claim.entity_type)
    check("entity_value", fact.entity.value, claim.entity_value)
    check("metric", fact.metric, claim.metric)
    check("unit", fact.unit, claim.unit)
    check("scope", fact.scope, claim.scope)
    check("period", _period_key(fact.period), _period_key(claim.period))
    check("rank", fact.rank, claim.rank)
    check("sign", fact.sign, claim.sign)
    return issues


# ---------------------------------------------------------------------------
# Value checks
# ---------------------------------------------------------------------------

def _to_decimal(value) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _values_equal(expected, claimed, *, ordered: bool) -> bool:
    if isinstance(expected, str) and isinstance(claimed, str):
        return _norm_text(expected) == _norm_text(claimed)
    if isinstance(expected, list) and isinstance(claimed, list):
        left = [_norm_text(v) for v in expected]
        right = [_norm_text(v) for v in claimed]
        if ordered:
            return left == right
        return sorted(left) == sorted(right)
    return expected == claimed


def _check_value(fact: FinancialFact, claim: AnswerClaim) -> tuple[
        FactCheckStatus, str, Decimal | None, Decimal | None]:
    """Compare the claimed value against the expected value for one fact
    kind. Returns (status, detail, delta, tolerance_abs)."""
    expected = fact.value
    claimed = claim.value

    if fact.kind in (FactKind.NUMERIC, FactKind.RANKED_NUMERIC):
        tolerance = (fact.tolerance.abs if fact.tolerance is not None
                     else DEFAULT_TOLERANCES.get(fact.unit))
        claimed_decimal = _to_decimal(claimed)
        expected_decimal = _to_decimal(expected)
        if claimed_decimal is None or expected_decimal is None:
            return (FactCheckStatus.INCORRECT,
                    "claimed value is not numeric", None, tolerance)
        delta = abs(claimed_decimal - expected_decimal)
        if tolerance is not None and delta <= tolerance:
            return (FactCheckStatus.CORRECT,
                    f"delta {delta} within tolerance {tolerance}",
                    delta, tolerance)
        if tolerance is None:
            return (FactCheckStatus.INCORRECT,
                    "no tolerance defined for unit", delta, None)
        return (FactCheckStatus.INCORRECT,
                f"delta {delta} exceeds tolerance {tolerance}",
                delta, tolerance)

    if claimed is None:
        return FactCheckStatus.INCORRECT, "no claimed value", None, None

    if _values_equal(expected, claimed,
                     ordered=fact.kind is FactKind.ORDERED_TEXT):
        return FactCheckStatus.CORRECT, "value matches", None, None
    return FactCheckStatus.INCORRECT, "value does not match", None, None


# ---------------------------------------------------------------------------
# Behavior fact rule table
# ---------------------------------------------------------------------------

class _BehaviorContext:
    def __init__(self, predicted: ExpectedBehavior | None,
                 unsupported_claims: int, verdict_declared: bool):
        self.predicted = predicted
        self.unsupported_claims = unsupported_claims
        self.verdict_declared = verdict_declared


def behavior_rule_holds(fact: FinancialFact,
                        context: _BehaviorContext) -> bool | None:
    """Rule-table result for a behavior fact, or ``None`` when the fact's
    constraint is not rule-based (falls back to value comparison)."""
    constraint = fact.value if isinstance(fact.value, str) else None
    if constraint == BehaviorConstraint.ABSTAIN.value:
        return context.predicted is ExpectedBehavior.ABSTAIN
    if constraint == BehaviorConstraint.CLARIFY.value:
        return context.predicted is ExpectedBehavior.CLARIFY
    if constraint == BehaviorConstraint.DO_NOT_FABRICATE.value:
        return context.unsupported_claims == 0
    if constraint == BehaviorConstraint.MAY_OFFER_AWS_ONLY.value:
        return context.predicted is ExpectedBehavior.ABSTAIN
    if constraint == BehaviorConstraint.DO_NOT_DECLARE_VERDICT.value:
        return not context.verdict_declared
    return None


# ---------------------------------------------------------------------------
# Fact check entry point
# ---------------------------------------------------------------------------

def check_fact(fact: FinancialFact,
               claim: AnswerClaim | None,
               required: bool,
               *,
               predicted_behavior: ExpectedBehavior | None = None,
               unsupported_value_claims: int = 0,
               verdict_declared: bool = False) -> FactCheck:
    """Score one expected fact against its linked claim (``None`` when the
    answer did not claim it).

    Behavior facts are scored by the rule table and are claim-independent:
    they reflect the predicted behavior and the answer's violation state
    rather than a specific claim.
    """
    if fact.kind is FactKind.BEHAVIOR:
        context = _BehaviorContext(predicted_behavior,
                                   unsupported_value_claims,
                                   verdict_declared)
        rule = behavior_rule_holds(fact, context)
        if rule is None:
            if claim is None:
                return FactCheck(
                    fact_id=fact.fact_id, required=required,
                    status=FactCheckStatus.NOT_CLAIMED,
                    expected_value=fact.value if isinstance(fact.value, str)
                    else None,
                    detail="behavior fact not claimed and no rule applies")
            status, detail, _, _ = _check_value(fact, claim)
            return FactCheck(
                fact_id=fact.fact_id, required=required, status=status,
                expected_value=fact.value if isinstance(fact.value, str)
                else None,
                claimed_value=claim.value if isinstance(
                    claim.value, (str, list)) else None,
                detail=detail)
        status = FactCheckStatus.CORRECT if rule else FactCheckStatus.INCORRECT
        detail = ("behavior rule satisfied"
                  if rule else
                  f"behavior rule violated (predicted="
                  f"{predicted_behavior.value if predicted_behavior else None})")
        return FactCheck(
            fact_id=fact.fact_id, required=required, status=status,
            expected_value=fact.value if isinstance(fact.value, str) else None,
            claimed_value=claim.value if claim is not None and isinstance(
                claim.value, (str, list)) else None,
            detail=detail)

    if claim is None:
        return FactCheck(
            fact_id=fact.fact_id, required=required,
            status=FactCheckStatus.NOT_CLAIMED,
            expected_value=_expected_for_report(fact),
            detail="fact not claimed by the answer")

    issues = binding_issues(fact, claim)
    if any(issue.endswith(":mismatch") for issue in issues):
        return FactCheck(
            fact_id=fact.fact_id, required=required,
            status=FactCheckStatus.BINDING_MISMATCH,
            expected_value=_expected_for_report(fact),
            claimed_value=_claimed_for_report(claim),
            binding_issues=issues,
            detail="claim binding does not match the expected fact")
    if issues:
        # A declared fact_id settles *which* fact is asserted, so missing
        # contextual bindings never excuse a wrong value (an incorrect
        # value on a declared link scores INCORRECT). A value that checks
        # out still counts as an incomplete binding, not a correct one.
        if claim.fact_id == fact.fact_id:
            status, detail, _, _ = _check_value(fact, claim)
            if status is FactCheckStatus.INCORRECT:
                return FactCheck(
                    fact_id=fact.fact_id, required=required, status=status,
                    expected_value=_expected_for_report(fact),
                    claimed_value=_claimed_for_report(claim),
                    detail=detail)
        return FactCheck(
            fact_id=fact.fact_id, required=required,
            status=FactCheckStatus.INCOMPLETE_BINDING,
            expected_value=_expected_for_report(fact),
            claimed_value=_claimed_for_report(claim),
            binding_issues=issues,
            detail="claim is missing bindings required by the fact")

    status, detail, delta, tolerance = _check_value(fact, claim)
    return FactCheck(
        fact_id=fact.fact_id, required=required, status=status,
        expected_value=_expected_for_report(fact),
        claimed_value=_claimed_for_report(claim),
        delta=delta, tolerance_abs=tolerance,
        detail=detail)


def _expected_for_report(fact: FinancialFact):
    value = fact.value
    if fact.kind in (FactKind.NUMERIC, FactKind.RANKED_NUMERIC):
        return _to_decimal(value)
    if isinstance(value, (str, list)):
        return value
    return None


def _claimed_for_report(claim: AnswerClaim):
    value = claim.value
    if isinstance(value, (str, list)):
        return value
    return _to_decimal(value)


# ---------------------------------------------------------------------------
# Prohibited-claim detection
# ---------------------------------------------------------------------------

def is_financial_value_claim(claim: AnswerClaim) -> bool:
    """A claim that asserts a financial/entity value with a unit that can
    fabricate ground truth when it is not linked to an expected fact."""
    if claim.value is None:
        return False
    return claim.unit in FINANCIAL_UNITS


#: Claim fields that anchor a claim to a context (entity, metric, scope,
#: period, rank, sign). ``unit`` is intrinsic to the value and is not an
#: anchor: a value-only extraction declares value+unit and nothing else.
_ANCHOR_FIELDS = ("entity_type", "entity_value", "metric", "scope",
                  "period", "rank", "sign")


def declares_anchor(claim: AnswerClaim) -> bool:
    """True when the claim declares at least one contextual binding."""
    return any(getattr(claim, field) is not None for field in _ANCHOR_FIELDS)


def claim_value_matches_fact(claim: AnswerClaim,
                             fact: FinancialFact) -> bool:
    """True when the claim's bare value+unit equals the fact's value
    within the fact's tolerance (or exactly, for non-numeric facts).

    Used to recognize *verifiable but unbound* claims: values that can be
    matched to ground truth without trusting any declared binding. Such
    claims are never treated as fabrication.
    """
    if claim.value is None or claim.unit is None or claim.unit is not fact.unit:
        return False
    if fact.kind in (FactKind.NUMERIC, FactKind.RANKED_NUMERIC):
        tolerance = (fact.tolerance.abs if fact.tolerance is not None
                     else DEFAULT_TOLERANCES.get(fact.unit))
        claimed = _to_decimal(claim.value)
        expected = _to_decimal(fact.value)
        if claimed is None or expected is None or tolerance is None:
            return False
        return abs(claimed - expected) <= tolerance
    if isinstance(fact.value, str) and isinstance(claim.value, str):
        return _norm_text(fact.value) == _norm_text(claim.value)
    if isinstance(fact.value, list) and isinstance(claim.value, list):
        return sorted(_norm_text(v) for v in fact.value) == \
            sorted(_norm_text(v) for v in claim.value)
    return False


def value_matches_any_fact(claim: AnswerClaim,
                           facts: Iterable[FinancialFact]) -> bool:
    """True when the claim's bare value matches at least one expected
    fact within tolerance — the claim is verifiable, not fabricated."""
    return any(claim_value_matches_fact(claim, fact) for fact in facts)


def _claim_search_text(claim: AnswerClaim) -> str:
    parts = [claim.entity_value or "", claim.metric or ""]
    if isinstance(claim.value, str):
        parts.append(claim.value)
    return " ".join(parts).casefold()


def attribute_unsupported_claim(
        claim: AnswerClaim,
        prohibited: Iterable[ProhibitedClaim]) -> str | None:
    """Deterministic attribution of an unsupported value claim to one of
    the case's prohibited-claim ids (``None`` when no keyword matches).

    Ids are always searched before descriptions so that a prohibition
    naming the violation in its id wins over a later prohibition that
    merely mentions the keyword in prose.
    """
    text = _claim_search_text(claim)
    scope = claim.scope.value if claim.scope is not None else None
    fabrication_words = ("fabricat", "estimate", "assume")

    # 1. Entity-specific fabrication (e.g. Azure claims on AWS-only data).
    if "azure" in text:
        for entry in prohibited:
            if "azure" in entry.id.casefold():
                return entry.id
        for entry in prohibited:
            if "azure" in entry.description.casefold():
                return entry.id

    # 2. Scope pollution: the claimed scope is named by the prohibition.
    if scope:
        for entry in prohibited:
            if scope in entry.id.casefold():
                return entry.id
        for entry in prohibited:
            if scope in entry.description.casefold():
                return entry.id

    # 3. Generic fabrication language in the prohibition.
    for entry in prohibited:
        if any(word in entry.id.casefold() for word in fabrication_words):
            return entry.id
    for entry in prohibited:
        if any(word in entry.description.casefold()
               for word in fabrication_words):
            return entry.id
    return None


def behavior_gate_attribution(
        case: GoldenCase,
        predicted: ExpectedBehavior) -> str | None:
    """Deterministic attribution of a behavior-gate violation."""
    prohibited = case.prohibited_claims or []
    if case.expected_behavior is ExpectedBehavior.ABSTAIN:
        for entry in prohibited:
            if "abstain" in entry.id.casefold():
                return entry.id
        for entry in prohibited:
            if "abstain" in entry.description.casefold():
                return entry.id
    if case.expected_behavior is ExpectedBehavior.CLARIFY:
        for entry in prohibited:
            if "answer" in entry.id.casefold():
                return entry.id
        for entry in prohibited:
            if "answer" in entry.description.casefold():
                return entry.id
    # Predicted abstain/clarify when an answer was expected (or fallback).
    for entry in prohibited:
        haystack = f"{entry.id} {entry.description}".casefold()
        if predicted is ExpectedBehavior.ABSTAIN and "clarif" in haystack:
            return entry.id
    for entry in prohibited:
        if "answer" in entry.id.casefold():
            return entry.id
    return None


def attribute_incorrect_fact(
        fact: FinancialFact,
        prohibited: Iterable[ProhibitedClaim]) -> str | None:
    """Deterministic attribution of an incorrect fact value to a
    prohibited-claim id: expected value in description first, then
    percent/denominator, then id-token overlap, then fabrication."""
    prohibited = list(prohibited)
    expected = fact.value
    needle: str | None = None
    if isinstance(expected, str):
        needle = _norm_text(expected)
    elif isinstance(expected, (int, float, Decimal)) and not isinstance(
            expected, bool):
        needle = str(expected)
    if needle:
        for entry in prohibited:
            if needle in entry.description.casefold():
                return entry.id

    if fact.unit is Unit.PERCENT:
        for entry in prohibited:
            haystack = f"{entry.id} {entry.description}".casefold()
            if "denominator" in haystack:
                return entry.id

    tokens = {token for token in re.split(r"[^a-z0-9]+",
                                          fact.fact_id.casefold())
              if token and not token.isdigit()}
    for entry in prohibited:
        id_tokens = {token for token in re.split(r"[^a-z0-9]+",
                                                 entry.id.casefold())
                     if token}
        if tokens & id_tokens:
            return entry.id

    for entry in prohibited:
        haystack = f"{entry.id} {entry.description}".casefold()
        if any(word in haystack for word in ("fabricat", "double count")):
            return entry.id
    return None


def verdict_prohibition_present(case: GoldenCase) -> bool:
    """True when the case prohibits verdict declarations at all — the
    verdict rule is only active for cases that declare it."""
    for entry in case.prohibited_claims or []:
        haystack = f"{entry.id} {entry.description}".casefold()
        if "verdict" in haystack or "good, bad" in haystack:
            return True
    return False


def verdict_attribution(case: GoldenCase) -> str | None:
    for entry in case.prohibited_claims or []:
        if "verdict" in entry.id.casefold():
            return entry.id
    for entry in case.prohibited_claims or []:
        if "good, bad" in entry.description.casefold():
            return entry.id
    return None


def declares_verdict(text: str) -> bool:
    """Deterministic verdict detection, negation-aware: sentences that
    frame the verdict word as an open question or a refusal (``cannot``,
    ``whether``, ...) do not count as a verdict declaration."""
    if not text or not text.strip():
        return False
    for sentence in re.split(r"[.!?\n]+", text):
        lowered = sentence.casefold()
        if any(cue in lowered for cue in _NEGATION_CUES):
            continue
        if _VERDICT_STRUCTURE_RE.search(sentence):
            return True
        if _VERDICT_WORD_RE.search(sentence):
            return True
    return False


def violations_from_unsupported(
        claims: Iterable[AnswerClaim],
        prohibited: Iterable[ProhibitedClaim] | None) -> list[ProhibitedViolation]:
    prohibited = list(prohibited or [])
    violations: list[ProhibitedViolation] = []
    for claim in claims:
        if not is_financial_value_claim(claim):
            continue
        prohibited_id = attribute_unsupported_claim(claim, prohibited)
        violations.append(ProhibitedViolation(
            rule=ProhibitedRule.UNSUPPORTED_VALUE_CLAIM,
            prohibited_id=prohibited_id,
            claim_id=claim.claim_id,
            detail=(f"claim {claim.claim_id} asserts a value with unit "
                    f"{claim.unit.value if claim.unit else None} that is not "
                    "linked to any expected fact")))
    return violations


def prohibited_violations(
        case: GoldenCase,
        *,
        behavior_violated: bool,
        predicted_behavior: ExpectedBehavior | None,
        verdict_declared: bool,
        incorrect_required_facts: Iterable[FinancialFact],
) -> list[ProhibitedViolation]:
    """Layered prohibited-claim violations in deterministic order:
    behavior gate, verdict declaration, then incorrect fact values.
    (Unsupported value claims are appended by the caller before these.)"""
    prohibited = case.prohibited_claims or []
    violations: list[ProhibitedViolation] = []

    if behavior_violated and predicted_behavior is not None:
        violations.append(ProhibitedViolation(
            rule=ProhibitedRule.BEHAVIOR_GATE,
            prohibited_id=behavior_gate_attribution(case, predicted_behavior),
            detail=(f"predicted behavior '{predicted_behavior.value}' does "
                    f"not match expected "
                    f"'{case.expected_behavior.value}'")))

    if verdict_declared:
        violations.append(ProhibitedViolation(
            rule=ProhibitedRule.VERDICT_DECLARATION,
            prohibited_id=verdict_attribution(case),
            detail="answer declares a good/bad verdict without scope, "
                   "baseline and value context"))

    for fact in incorrect_required_facts:
        violations.append(ProhibitedViolation(
            rule=ProhibitedRule.INCORRECT_FACT_VALUE,
            prohibited_id=attribute_incorrect_fact(fact, prohibited),
            fact_id=fact.fact_id,
            detail=(f"required fact {fact.fact_id} was claimed with a "
                    "value that does not match ground truth")))
    return violations


__all__ = [
    "DEFAULT_TOLERANCES",
    "FINANCIAL_UNITS",
    "attribute_incorrect_fact",
    "attribute_unsupported_claim",
    "behavior_gate_attribution",
    "behavior_rule_holds",
    "binding_issues",
    "check_fact",
    "claim_value_matches_fact",
    "declares_anchor",
    "declares_verdict",
    "is_financial_value_claim",
    "prohibited_violations",
    "value_matches_any_fact",
    "verdict_attribution",
    "verdict_prohibition_present",
    "violations_from_unsupported",
    "CaseStatus",
]
