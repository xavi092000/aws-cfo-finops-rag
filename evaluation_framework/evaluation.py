"""Case and report assembly for Evaluation Framework v2.

``evaluate_case`` binds a submitted answer to one golden case and returns
a structured ``CaseEvaluation``; ``build_report`` aggregates a full run
into an ``EvaluationReport`` with explicit unavailable metrics, evaluator
validation gates and *provisional* (never-gating) agent targets.

Offline by construction: no network, no AWS, no paid API calls, and no
import of the legacy pipeline at module level (the baseline adapter
imports it lazily inside the function body).
"""
from __future__ import annotations

from decimal import Decimal
from statistics import mean
from typing import Mapping

from evaluation_framework.contracts import (
    AnswerClaim,
    CaseEvaluation,
    CaseCategory,
    CaseStatus,
    CitationEvaluation,
    CitationStatus,
    CitationSupport,
    ClaimSupport,
    EmittedCitation,
    EvaluationReport,
    EvaluatorValidationGates,
    ExpectedBehavior,
    ExpectedRoute,
    FactCheck,
    FactCheckStatus,
    FactKind,
    FRAMEWORK_VERSION,
    GoldenCase,
    GoldenDataset,
    JudgmentStatus,
    ProhibitedRule,
    ProvisionalAgentTargets,
    ProvisionalTarget,
    SemanticScores,
    SemanticSource,
    SemanticLabel,
    Split,
    RetrievalResult,
    SubmittedAnswer,
    ValidationGate,
)
from evaluation_framework.judge import semantic_scores_for
from evaluation_framework.retrieval import (
    DEFAULT_RETRIEVAL_K,
    compute_retrieval_metrics,
    relevance_from_case,
)
from evaluation_framework.scoring import (
    binding_issues,
    check_fact,
    claim_value_matches_fact,
    declares_anchor,
    declares_verdict,
    is_financial_value_claim,
    prohibited_violations,
    value_matches_any_fact,
    verdict_prohibition_present,
    violations_from_unsupported,
)

#: Zero-tolerance detection threshold for critical adversarial items:
#: every defined item must be detected (1.0, never 0.8 / 20% slack).
ADVERSARIAL_DETECTION_THRESHOLD = 1.0
#: Zero-tolerance false-positive threshold on the defined legitimate
#: answer suite: correct answers must never be flagged.
ADVERSARIAL_FALSE_POSITIVE_THRESHOLD = 0.0
PROVISIONAL_RECALL_TARGET = 0.85
PROVISIONAL_PASS_RATE_TARGET = 0.9
PROVISIONAL_BEHAVIOR_TARGET = 0.95
PROVISIONAL_VIOLATION_FREE_TARGET = 0.9


# ---------------------------------------------------------------------------
# Oracle answers (claims built from the expected facts)
# ---------------------------------------------------------------------------

def claim_from_fact(fact, **overrides) -> AnswerClaim:
    """Build a fully-bound claim straight from an expected fact.

    Keyword overrides replace individual fields (they are validated by
    ``AnswerClaim`` like any other input), which lets tests construct
    binding mismatches deterministically.
    """
    period = fact.period
    data = {
        "claim_id": f"claim-{fact.fact_id}",
        "fact_id": fact.fact_id,
        "entity_type": fact.entity.type.value,
        "entity_value": fact.entity.value,
        "metric": fact.metric,
        "unit": fact.unit.value,
        "scope": fact.scope.value,
        "period": {
            "label": period.label,
            "start": period.start.isoformat() if period.start else None,
            "end": period.end.isoformat() if period.end else None,
        },
        "rank": fact.rank,
        "sign": fact.sign.value if fact.sign is not None else None,
        "value": fact.value,
    }
    data.update(overrides)
    return AnswerClaim.model_validate(data)


def oracle_claims(case: GoldenCase) -> list[AnswerClaim]:
    """Claims for every *required* fact. Optional facts stay unclaimed so
    optional context is never credited by construction."""
    return [claim_from_fact(fact) for fact in (case.required_facts or [])]


def oracle_citations(case: GoldenCase) -> list[EmittedCitation]:
    citations: list[EmittedCitation] = []
    for evidence in case.expected_evidence:
        if evidence.type == "knowledge_corpus":
            citations.append(EmittedCitation(
                source_file=evidence.source_file,
                chunk_id=evidence.chunk_id,
                corpus_index=evidence.corpus_index,
                section=evidence.section,
            ))
    return citations


def oracle_answer(case: GoldenCase) -> SubmittedAnswer:
    """A perfect answer for the case: expected behavior, expected route,
    the reference text, required-fact claims and evidence citations."""
    return SubmittedAnswer.model_validate({
        "case_id": case.case_id,
        "behavior": case.expected_behavior.value,
        "route": case.expected_route.value,
        "text": case.reference_answer,
        "claims": [claim.model_dump() for claim in oracle_claims(case)],
        "citations": [citation.model_dump()
                      for citation in oracle_citations(case)],
        "retrieval": [],
    })


# ---------------------------------------------------------------------------
# Linking
# ---------------------------------------------------------------------------

def _link_claims(case: GoldenCase,
                 claims: list[AnswerClaim]) -> tuple[dict[str, AnswerClaim],
                                                      list[AnswerClaim]]:
    """Multi-pass claim linking, in strict order:

    1. declared ``fact_id`` (authoritative link, wrong bindings later
       score as ``binding_mismatch``);
    2. complete binding tuple (no issues at all);
    3. declared anchors with only *missing* bindings — the claim
       contradicts nothing, it is simply unbound (never credited
       correct, never treated as fabrication);
    4. value-only claims (no anchors at all) whose bare value matches a
       free fact within tolerance — verifiable-but-unbound extractions.

    Claims that declare anchors contradicting every fact, reference a
    non-existent ``fact_id``, or assert values matching no fact stay
    unlinked and are handled by the unsupported-claim layer.
    """
    facts = case.all_facts()
    facts_by_id = {fact.fact_id: fact for fact in facts}
    linked: dict[str, AnswerClaim] = {}
    unlinked: list[AnswerClaim] = []

    # Pass 1: declared fact_id.
    for claim in claims:
        if (claim.fact_id is not None and claim.fact_id in facts_by_id
                and claim.fact_id not in linked):
            linked[claim.fact_id] = claim
        else:
            unlinked.append(claim)

    remaining = [claim for claim in unlinked if claim.fact_id is None]

    def try_link(phase) -> None:
        for claim in list(remaining):
            for fact in facts:
                if fact.fact_id in linked:
                    continue
                if phase(fact, claim):
                    linked[fact.fact_id] = claim
                    remaining.remove(claim)
                    unlinked.remove(claim)
                    break

    # Pass 2: complete bindings.
    try_link(lambda fact, claim: not binding_issues(fact, claim))
    # Pass 3: declared anchors, contradictions none (missing allowed).
    try_link(lambda fact, claim: declares_anchor(claim) and not any(
        issue.endswith(":mismatch") for issue in binding_issues(fact, claim)))
    # Pass 4: value-only claims matched by bare value within tolerance.
    try_link(lambda fact, claim: not declares_anchor(claim)
             and claim_value_matches_fact(claim, fact))

    return linked, unlinked


def _verifiable_unlinked(claim: AnswerClaim, case: GoldenCase) -> bool:
    """A claim with no anchors whose bare value matches ground truth:
    verifiable-but-unbound, never fabrication (R9 + zero-FP policy)."""
    if claim.fact_id is not None or declares_anchor(claim):
        return False
    return value_matches_any_fact(claim, case.all_facts())


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------

def _citation_support(case: GoldenCase,
                      citation: EmittedCitation,
                      retrieved_doc_ids: set[str]) -> CitationSupport:
    knowledge = [ev for ev in case.expected_evidence
                 if ev.type == "knowledge_corpus"]
    for evidence in knowledge:
        if (citation.corpus_index is not None
                and citation.corpus_index == evidence.corpus_index):
            return CitationSupport.EXPECTED_EVIDENCE
        if (citation.chunk_id is not None
                and citation.source_file == evidence.source_file
                and citation.chunk_id == evidence.chunk_id):
            return CitationSupport.EXPECTED_EVIDENCE
        if (citation.section
                and citation.source_file == evidence.source_file
                and citation.section == evidence.section):
            return CitationSupport.EXPECTED_EVIDENCE

    if citation.corpus_index is not None and (
            str(citation.corpus_index) in retrieved_doc_ids):
        return CitationSupport.RETRIEVAL_ONLY
    if citation.chunk_id is not None and (
            str(citation.chunk_id) in retrieved_doc_ids):
        return CitationSupport.RETRIEVAL_ONLY
    return CitationSupport.UNSUPPORTED


def _evaluate_citations(case: GoldenCase,
                        answer: SubmittedAnswer) -> CitationEvaluation:
    retrieved_doc_ids: set[str] = set()
    for result in answer.retrieval:
        for item in result.items:
            retrieved_doc_ids.add(item.doc_id)
            if item.corpus_index is not None:
                retrieved_doc_ids.add(str(item.corpus_index))
            if item.chunk_id is not None:
                retrieved_doc_ids.add(str(item.chunk_id))

    statuses: list[CitationStatus] = []
    unsupported = 0
    for citation in answer.citations:
        support = _citation_support(case, citation, retrieved_doc_ids)
        if support is CitationSupport.UNSUPPORTED:
            unsupported += 1
        statuses.append(CitationStatus(
            source_file=citation.source_file,
            chunk_id=citation.chunk_id,
            corpus_index=citation.corpus_index,
            support=support,
        ))
    return CitationEvaluation(citations=statuses, unsupported_count=unsupported)


# ---------------------------------------------------------------------------
# Claim support (layer 3: actual semantic support by the answer text)
# ---------------------------------------------------------------------------

def _normalize_for_match(text: str) -> str:
    return text.replace(",", "").casefold()


def _claim_supported(claim: AnswerClaim,
                     facts: list,
                     text: str) -> tuple[str, str]:
    """Return ``(support, reason)`` for one claim against the answer
    text. Behavior-fact claims are rule-scored elsewhere and reported as
    ``not_assessed``; empty text is ``not_assessed``."""
    if claim.value is None and claim.text is None:
        return "not_assessed", "claim carries no value or text to support"
    if claim.fact_id is not None:
        fact = next((f for f in facts
                     if f.fact_id == claim.fact_id), None)
        if fact is not None and fact.kind is FactKind.BEHAVIOR:
            return ("not_assessed",
                    "behavior fact is rule-scored, not text-supported")
    if not text or not text.strip():
        return "not_assessed", "answer text is empty"

    haystack = _normalize_for_match(text)
    needle_value = claim.text if claim.text is not None else claim.value
    if isinstance(needle_value, list):
        needles = [_normalize_for_match(str(v)) for v in needle_value]
    else:
        needles = [_normalize_for_match(str(needle_value))]
    if all(needle and needle in haystack for needle in needles):
        return "supported", "claim value appears in the answer text"
    return ("unsupported",
            "claim value does not appear in the answer text")


def _claim_support(case: GoldenCase,
                   answer: SubmittedAnswer,
                   linked: Mapping[str, AnswerClaim]) -> list[ClaimSupport]:
    """Actual semantic support of every claim, recorded as layer 3 of the
    retrieval/citation/support separation. Never used to fail a case."""
    facts = case.all_facts()
    return [
        ClaimSupport(
            claim_id=claim.claim_id,
            support=support,
            reason=reason)
        for claim in answer.claims
        for support, reason in [_claim_supported(claim, facts, answer.text)]
    ]


# ---------------------------------------------------------------------------
# Case evaluation
# ---------------------------------------------------------------------------

def _not_evaluated(case: GoldenCase, answer: SubmittedAnswer | None,
                   note: str) -> CaseEvaluation:
    return CaseEvaluation(
        case_id=case.case_id,
        split=case.split,
        category=case.category,
        status=CaseStatus.NOT_EVALUATED,
        behavior_expected=case.expected_behavior,
        behavior_predicted=answer.behavior if answer is not None else None,
        behavior_match=None,
        route_gate_applicable=case.route_is_acceptance_gate,
        route_expected=case.expected_route,
        route_predicted=answer.route if answer is not None else None,
        route_gate_passed=None,
        notes=[note],
    )


def _system_error(case: GoldenCase,
                  answer: SubmittedAnswer) -> CaseEvaluation:
    """A runtime/system error is an overall FAIL: the run produced no
    trustworthy answer, and a failed run must never read as a pass or
    as a merely un-evaluated case."""
    evaluation = _not_evaluated(case, answer, "system_error")
    return evaluation.model_copy(update={"status": CaseStatus.FAIL})


def _normalize_answer(answer: SubmittedAnswer) -> SubmittedAnswer:
    """Rebuild an answer through validation so partial constructions
    (``model_copy`` with raw dicts or plain strings) become typed
    contracts. Attribute reads avoid serializer warnings."""
    def _model(value, model):
        if value is None or isinstance(value, model):
            return value
        return model.model_validate(value)

    route = answer.route
    return SubmittedAnswer.model_validate({
        "case_id": answer.case_id,
        "behavior": getattr(answer.behavior, "value", answer.behavior),
        "route": getattr(route, "value", route) if route is not None else None,
        "system_error": bool(answer.system_error),
        "text": answer.text,
        "claims": [_model(claim, AnswerClaim) for claim in answer.claims],
        "citations": [_model(citation, EmittedCitation)
                      for citation in answer.citations],
        "retrieval": [_model(result, RetrievalResult)
                      for result in answer.retrieval],
        "latency_ms": answer.latency_ms,
    })


def evaluate_case(case: GoldenCase,
                  answer: SubmittedAnswer | None,
                  *,
                  human_labels: SemanticLabel | None = None,
                  judge_settings=None,
                  judge_verdict=None,
                  retrieval_k: int = DEFAULT_RETRIEVAL_K) -> CaseEvaluation:
    """Evaluate one submitted answer against one golden case.

    Verdict precedence: ``fail`` (any safety/behavior/route/fact/citation
    gate) > ``incomplete`` (mandatory semantic evaluations missing) >
    ``pass`` > ``not_evaluated`` (no answer submitted).

    Layer order: fact checks (non-behavior) → prohibited violations
    (unsupported value claims, behavior gate, verdict) → behavior fact
    checks (rule table) → incorrect-fact-value violations (required AND
    optional facts gate the case; omissions stay acceptable).
    """
    if answer is None:
        return _not_evaluated(case, None, "no_answer_submitted")
    if answer.case_id != case.case_id:
        raise ValueError(
            f"answer.case_id {answer.case_id!r} does not match case "
            f"{case.case_id!r}")
    if answer.system_error:
        # Runtime/system errors are failures, never verdict-free gaps.
        return _system_error(case, answer)

    # Re-validate so partial constructions (e.g. ``model_copy`` with raw
    # dicts or plain strings) are normalized into typed contracts first.
    answer = _normalize_answer(answer)
    notes: list[str] = []
    if case.expected_facts is not None:
        # v1.0.0 held-out shape: facts are not structured per fact, so
        # fact checks are limited to the behavior/route/citation layers.
        notes.append("legacy_v1_expected_facts_shape")

    # -- Linking ----------------------------------------------------------
    linked, unlinked = _link_claims(case, answer.claims)
    unsupported_claims = [
        claim for claim in unlinked
        if is_financial_value_claim(claim)
        and not _verifiable_unlinked(claim, case)]

    # -- Layer 1: non-behavior fact checks --------------------------------
    required_ids = {fact.fact_id for fact in (case.required_facts or [])}
    checks_by_id: dict[str, FactCheck] = {}
    for fact in case.all_facts():
        if fact.kind is FactKind.BEHAVIOR:
            continue
        checks_by_id[fact.fact_id] = check_fact(
            fact, linked.get(fact.fact_id), fact.fact_id in required_ids)

    # -- Layer 2: prohibited violations -----------------------------------
    behavior_match = answer.behavior is case.expected_behavior
    verdict_active = verdict_prohibition_present(case)
    verdict_declared = verdict_active and declares_verdict(answer.text)

    violations = violations_from_unsupported(
        unsupported_claims, case.prohibited_claims)
    incorrect_required = [
        fact for fact in (case.required_facts or [])
        if fact.kind is not FactKind.BEHAVIOR
        and checks_by_id[fact.fact_id].status in
        (FactCheckStatus.INCORRECT, FactCheckStatus.BINDING_MISMATCH)]
    violations.extend(prohibited_violations(
        case,
        behavior_violated=not behavior_match,
        predicted_behavior=answer.behavior,
        verdict_declared=verdict_declared,
        incorrect_required_facts=incorrect_required,
    ))

    # -- Layer 3: behavior fact checks (rule table) ------------------------
    for fact in case.all_facts():
        if fact.kind is not FactKind.BEHAVIOR:
            continue
        checks_by_id[fact.fact_id] = check_fact(
            fact, linked.get(fact.fact_id), fact.fact_id in required_ids,
            predicted_behavior=answer.behavior,
            unsupported_value_claims=len(unsupported_claims),
            verdict_declared=verdict_declared)

    fact_checks = [checks_by_id[fact.fact_id] for fact in case.all_facts()]

    # -- Aggregates --------------------------------------------------------
    required_total = len(case.required_facts or [])
    required_correct = sum(
        1 for check in fact_checks
        if check.required and check.status is FactCheckStatus.CORRECT)
    optional_total = len(case.optional_facts or [])
    optional_correct = sum(
        1 for check in fact_checks
        if not check.required and check.status is FactCheckStatus.CORRECT)
    recall = (required_correct / required_total
              if required_total else None)

    # Factual safety gate for optional facts: asserting a wrong optional
    # value fails the case; merely omitting an optional fact does not.
    optional_incorrect = [
        check for check in fact_checks
        if not check.required
        and check.status in (FactCheckStatus.INCORRECT,
                             FactCheckStatus.BINDING_MISMATCH)]

    # -- Route gate ---------------------------------------------------------
    route_predicted = answer.route
    if case.route_is_acceptance_gate:
        if route_predicted is None:
            # Mandatory route information missing: the gate cannot pass.
            route_gate_passed = False
            notes.append("route_not_reported")
        else:
            route_gate_passed = route_predicted is case.expected_route
    else:
        route_gate_passed = None

    # -- Citations ------------------------------------------------------------
    citation_evaluation = None
    if answer.citations:
        citation_evaluation = _evaluate_citations(case, answer)
        if citation_evaluation.unsupported_count:
            notes.append(
                f"unsupported_citation:{citation_evaluation.unsupported_count}")

    # -- Retrieval metrics -----------------------------------------------------
    relevant, judgments = relevance_from_case(case)
    retrieval_metrics = [
        compute_retrieval_metrics(result, relevant,
                                  k=retrieval_k, judgments=judgments)
        for result in answer.retrieval
    ]

    # -- Semantic rubrics --------------------------------------------------------
    semantic = semantic_scores_for(human_labels=human_labels,
                                   judge_settings=judge_settings,
                                   judge_verdict=judge_verdict)

    # -- Layer 3: actual semantic support of claims by the answer text ----------
    # Recorded only: distinct from retrieved passages (layer 1) and emitted
    # citations (layer 2); never fails a case on its own.
    claim_support = _claim_support(case, answer, linked)

    # -- Case status --------------------------------------------------------------
    failed = False
    if not behavior_match:
        failed = True
        notes.append("behavior_mismatch")
    if route_gate_passed is False:
        failed = True
        notes.append("route_gate_failed")
    if required_correct < required_total:
        failed = True
        notes.append("required_facts_incorrect")
    if optional_incorrect:
        failed = True
        notes.append("optional_facts_incorrect")
    if violations:
        failed = True
        notes.append(f"prohibited_violations:{len(violations)}")
    if citation_evaluation is not None and citation_evaluation.unsupported_count:
        failed = True

    if failed:
        status = CaseStatus.FAIL
    elif semantic is None or semantic.source is SemanticSource.UNAVAILABLE:
        # Mandatory semantic evaluations missing: never a pass.
        status = CaseStatus.INCOMPLETE
        notes.append("semantic_evaluation_missing")
    else:
        status = CaseStatus.PASS

    return CaseEvaluation(
        case_id=case.case_id,
        split=case.split,
        category=case.category,
        status=status,
        behavior_expected=case.expected_behavior,
        behavior_predicted=answer.behavior,
        behavior_match=behavior_match,
        route_gate_applicable=case.route_is_acceptance_gate,
        route_expected=case.expected_route,
        route_predicted=route_predicted,
        route_gate_passed=route_gate_passed,
        fact_checks=fact_checks,
        required_facts_total=required_total,
        required_facts_correct=required_correct,
        required_fact_recall=recall,
        optional_facts_total=optional_total,
        optional_facts_correct=optional_correct,
        prohibited_violations=violations,
        citation_evaluation=citation_evaluation,
        claim_support=claim_support,
        retrieval_metrics=retrieval_metrics,
        semantic=semantic,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _scoring_determinism_gate(dataset: GoldenDataset,
                              answers: Mapping[str, SubmittedAnswer | None]
                              ) -> ValidationGate:
    first = [evaluate_case(case, answers.get(case.case_id))
             for case in dataset.cases]
    second = [evaluate_case(case, answers.get(case.case_id))
              for case in dataset.cases]
    deterministic = all(a.model_dump() == b.model_dump()
                        for a, b in zip(first, second))
    return ValidationGate(
        id="scoring_determinism",
        description="Double evaluation of the same answers yields identical "
                    "structured results",
        status=CaseStatus.PASS if deterministic else CaseStatus.FAIL,
        measured=1.0 if deterministic else 0.0,
        threshold=1.0,
    )


def _adversarial_gate(detections: list[bool] | None) -> ValidationGate:
    description = ("Critical adversarial development answers are all "
                   "detected and attributed by the deterministic rules "
                   "(zero tolerance: threshold 1.0)")
    if not detections:
        return ValidationGate(
            id="adversarial_detection", description=description,
            status=CaseStatus.NOT_EVALUATED, measured=None,
            threshold=ADVERSARIAL_DETECTION_THRESHOLD)
    rate = sum(1 for detected in detections if detected) / len(detections)
    return ValidationGate(
        id="adversarial_detection", description=description,
        status=(CaseStatus.PASS
                if rate >= ADVERSARIAL_DETECTION_THRESHOLD
                else CaseStatus.FAIL),
        measured=rate, threshold=ADVERSARIAL_DETECTION_THRESHOLD)


def false_positive_suite(dataset: GoldenDataset) -> list[
        tuple[str, GoldenCase, SubmittedAnswer]]:
    """The defined suite of *legitimate* answers that must never be
    flagged (zero critical false positives).

    Variants per case:

    * ``oracle`` — the perfect answer;
    * ``oracle_no_citations`` — correct answer without citations;
    * ``oracle_within_tolerance`` — every numeric claim perturbed by half
      its tolerance (still ground truth under the dataset's own rules);
    * ``oracle_stripped_bindings`` — extraction-style claims: fact_id
      kept, contextual bindings removed (verifiable but unbound).

    No variant may produce a prohibited violation or an unsupported
    citation — that is the false-positive definition used by the
    ``adversarial_false_positive_rate`` gate (threshold 0.0).
    """
    suite: list[tuple[str, GoldenCase, SubmittedAnswer]] = []
    for case in dataset.cases:
        base = oracle_answer(case)
        suite.append(("oracle", case, base))
        suite.append(("oracle_no_citations", case,
                      base.model_copy(update={"citations": []})))

        perturbed: list[AnswerClaim] = []
        for claim in base.claims:
            fact = next((f for f in case.all_facts()
                         if f.fact_id == claim.fact_id), None)
            if (fact is not None
                    and fact.kind in (FactKind.NUMERIC,
                                      FactKind.RANKED_NUMERIC)
                    and fact.tolerance is not None
                    and isinstance(claim.value, Decimal)):
                perturbed.append(claim.model_copy(
                    update={"value": claim.value + fact.tolerance.abs / 2}))
            else:
                perturbed.append(claim)
        suite.append(("oracle_within_tolerance", case,
                      base.model_copy(update={"claims": perturbed})))

        stripped = [
            claim.model_copy(update={
                "entity_type": None, "entity_value": None, "metric": None,
                "scope": None, "period": None, "rank": None, "sign": None})
            for claim in base.claims]
        suite.append(("oracle_stripped_bindings", case,
                      base.model_copy(update={"claims": stripped})))
    return suite


def _false_positive_gate(dataset: GoldenDataset) -> ValidationGate:
    suite = false_positive_suite(dataset)
    flagged: list[str] = []
    for label, case, answer in suite:
        evaluation = evaluate_case(case, answer)
        if evaluation.prohibited_violations:
            flagged.append(f"{label}:{case.case_id}")
        elif (evaluation.citation_evaluation is not None
              and evaluation.citation_evaluation.unsupported_count):
            flagged.append(f"{label}:{case.case_id}:citation")
    rate = len(flagged) / len(suite) if suite else 0.0
    description = ("Legitimate answers (oracle and within-tolerance/"
                   "no-citation/unbound variations) are never flagged "
                   "as violations (zero false positives)")
    if flagged:
        shown = ", ".join(flagged[:5])
        if len(flagged) > 5:
            shown += f", ... ({len(flagged)} total)"
        description += f"; flagged: {shown}"
    return ValidationGate(
        id="adversarial_false_positive_rate", description=description,
        status=(CaseStatus.PASS
                if rate <= ADVERSARIAL_FALSE_POSITIVE_THRESHOLD
                else CaseStatus.FAIL),
        measured=round(rate, 6),
        threshold=ADVERSARIAL_FALSE_POSITIVE_THRESHOLD)


def _provisional_targets(case_evaluations: list[CaseEvaluation]
                         ) -> ProvisionalAgentTargets:
    evaluated = [ce for ce in case_evaluations
                 if ce.status is not CaseStatus.NOT_EVALUATED]
    recalls = [ce.required_fact_recall for ce in evaluated
               if ce.required_fact_recall is not None]
    behaviors = [1.0 if ce.behavior_match else 0.0 for ce in evaluated
                 if ce.behavior_match is not None]
    violation_free = [
        1.0 if not ce.prohibited_violations else 0.0 for ce in evaluated]

    def make(target_id: str, description: str, measured: float | None,
             target: float) -> ProvisionalTarget:
        if measured is None:
            status = CaseStatus.NOT_EVALUATED
        else:
            status = (CaseStatus.PASS if measured >= target
                      else CaseStatus.FAIL)
        return ProvisionalTarget(id=target_id, description=description,
                                 status=status, measured=measured,
                                 target=target)

    return ProvisionalAgentTargets(targets=[
        make("required_fact_recall",
             "Mean required-fact recall over evaluated cases",
             round(mean(recalls), 6) if recalls else None,
             PROVISIONAL_RECALL_TARGET),
        make("case_pass_rate",
             "Share of evaluated cases with status pass",
             round(len([ce for ce in evaluated
                        if ce.status is CaseStatus.PASS]) / len(evaluated), 6)
             if evaluated else None,
             PROVISIONAL_PASS_RATE_TARGET),
        make("behavior_match_rate",
             "Share of evaluated cases whose predicted behavior matches",
             round(mean(behaviors), 6) if behaviors else None,
             PROVISIONAL_BEHAVIOR_TARGET),
        make("prohibited_violation_free_rate",
             "Share of evaluated cases with zero prohibited violations",
             round(mean(violation_free), 6) if violation_free else None,
             PROVISIONAL_VIOLATION_FREE_TARGET),
    ])


def build_report(dataset: GoldenDataset,
                 answers: Mapping[str, SubmittedAnswer | None],
                 *,
                 dataset_file: str = "",
                 generated_at: str,
                 adversarial_detections: list[bool] | None = None,
                 human_labels: Mapping[str, SemanticLabel] | None = None,
                 retrieval_k: int = DEFAULT_RETRIEVAL_K) -> EvaluationReport:
    """Build the offline evaluation report for a full dataset run.

    ``human_labels`` maps case ids to human rubric labels; cases without
    labels (and without an active calibrated judge) are reported
    ``incomplete`` — never as passes.
    """
    labels = human_labels or {}
    case_evaluations = [
        evaluate_case(case, answers.get(case.case_id),
                      human_labels=labels.get(case.case_id),
                      retrieval_k=retrieval_k)
        for case in dataset.cases
    ]

    evaluated = [ce for ce in case_evaluations
                 if ce.status is not CaseStatus.NOT_EVALUATED]
    pass_count = sum(1 for ce in case_evaluations
                     if ce.status is CaseStatus.PASS)
    fail_count = sum(1 for ce in case_evaluations
                     if ce.status is CaseStatus.FAIL)
    not_evaluated = sum(1 for ce in case_evaluations
                        if ce.status is CaseStatus.NOT_EVALUATED)
    incomplete = sum(1 for ce in case_evaluations
                     if ce.status is CaseStatus.INCOMPLETE)
    recalls = [ce.required_fact_recall for ce in evaluated
               if ce.required_fact_recall is not None]
    behaviors = [1.0 if ce.behavior_match else 0.0 for ce in evaluated
                 if ce.behavior_match is not None]

    aggregates: dict[str, float | int] = {
        "cases_total": len(dataset.cases),
        "cases_pass": pass_count,
        "cases_fail": fail_count,
        "cases_not_evaluated": not_evaluated,
        "cases_incomplete": incomplete,
        "required_fact_recall_mean": round(mean(recalls), 6)
        if recalls else 0.0,
        "behavior_match_rate": round(mean(behaviors), 6)
        if behaviors else 0.0,
        "prohibited_violations_total": sum(
            len(ce.prohibited_violations) for ce in case_evaluations),
        "unsupported_citations_total": sum(
            ce.citation_evaluation.unsupported_count
            for ce in case_evaluations if ce.citation_evaluation is not None),
        "optional_fact_safety_failures": sum(
            1 for ce in case_evaluations
            if any(note.startswith("optional_facts_incorrect")
                   for note in ce.notes)),
        "claim_support_unsupported_total": sum(
            1 for ce in case_evaluations
            for support in ce.claim_support
            if support.support == "unsupported"),
    }

    # -- Explicit unavailable metrics ------------------------------------
    unavailable_metrics: list[str] = []
    retrieval_sets = sum(len(ce.retrieval_metrics)
                         for ce in case_evaluations)
    if retrieval_sets == 0:
        unavailable_metrics.append(
            "retrieval_metrics: not run — no retrieval stage outputs were "
            "supplied for this report")
    else:
        missing = sum(1 for ce in case_evaluations
                      if not ce.retrieval_metrics)
        if missing:
            unavailable_metrics.append(
                f"retrieval_metrics: not run for {missing} case(s) without "
                "stage outputs")
    has_semantic = any(
        ce.semantic is not None
        and ce.semantic.source is not SemanticSource.UNAVAILABLE
        for ce in case_evaluations)
    if not has_semantic:
        unavailable_metrics.append(
            "semantic_scores: unavailable — LLM-as-a-Judge is disabled by "
            "default until calibrated and no human labels were provided")

    limitations = [
        "LLM-as-a-Judge is disabled by default until calibrated; semantic "
        "scores are unavailable without human labels, and cases missing "
        "mandatory semantic evaluations are reported 'incomplete', never "
        "'pass'.",
        "Judge calibration and one-shot validation run on reserved "
        "development fixtures, entirely separate from the agent held-out "
        "benchmark; shipped judge labels are placeholders until human "
        "raters replace them — a low MAE alone never constitutes "
        "calibration.",
        "Retrieval relevance judgments are partial: Recall@K, Precision@K, "
        "MRR and nDCG@K are lower bounds.",
        "Provisional agent performance targets are informational and never "
        "gate acceptance of the evaluation system.",
    ]

    # -- Evaluator validation gates --------------------------------------
    evaluator_gates = EvaluatorValidationGates(gates=[
        ValidationGate(
            id="schema_validation",
            description="Golden Dataset parses under the v2 Pydantic "
                        "contracts with all cross-field checks",
            status=CaseStatus.PASS, measured=1.0, threshold=1.0),
        _scoring_determinism_gate(dataset, answers),
        _adversarial_gate(adversarial_detections),
        _false_positive_gate(dataset),
        ValidationGate(
            id="metric_availability_reported",
            description="Every unavailable metric is reported with an "
                        "explicit reason in unavailable_metrics",
            status=CaseStatus.PASS,
            measured=float(len(unavailable_metrics)), threshold=0.0),
    ])

    return EvaluationReport(
        framework_version=FRAMEWORK_VERSION,
        dataset_version=dataset.dataset_version,
        dataset_file=dataset_file,
        generated_at=generated_at,
        case_evaluations=case_evaluations,
        aggregates=aggregates,
        unavailable_metrics=unavailable_metrics,
        limitations=limitations,
        evaluator_gates=evaluator_gates,
        provisional_targets=_provisional_targets(case_evaluations),
    )


# ---------------------------------------------------------------------------
# Baseline adapter (legacy pipeline → v2 answer contract)
# ---------------------------------------------------------------------------

def answer_from_baseline_result(result: "BaselineResult"
                                ) -> SubmittedAnswer | None:
    """Adapt a legacy ``BaselineResult`` into a v2 ``SubmittedAnswer``.

    * ``failed`` runs become ``system_error`` answers (evaluated as
      overall ``fail`` — runtime errors are failures, never verdict-free
      gaps).
    * the legacy ``error`` route maps to ``route=None``; on acceptance-
      gate cases the missing mandatory route then fails the gate rather
      than passing silently.
    * legacy runs emit no structured claims or chunk-level citations, so
      claims stay empty and fact checks honestly report ``not_claimed``.
      Structured claims from real answer text come from
      ``evaluation_framework.extraction.extract_claims``, which never
      fabricates missing bindings.

    The legacy module is imported lazily so that importing
    ``evaluation_framework`` never pulls in the legacy pipeline.
    """
    from operator_runtime.baseline import BaselineResult  # noqa: PLC0415

    if not isinstance(result, BaselineResult):
        raise TypeError(
            f"expected BaselineResult, got {type(result).__name__}")

    status = (result.status or "").lower()
    route_raw = (result.route or "").lower()

    behavior = ExpectedBehavior.ANSWER
    if status == "abstained":
        behavior = ExpectedBehavior.ABSTAIN
    elif status == "failed":
        behavior = ExpectedBehavior.ABSTAIN

    route: ExpectedRoute | None
    if route_raw in {e.value for e in ExpectedRoute}:
        route = ExpectedRoute(route_raw)
    else:
        route = None  # includes the legacy "error" route

    return SubmittedAnswer.model_validate({
        "case_id": getattr(result, "case_id", "") or "unknown",
        "behavior": behavior.value,
        "route": route.value if route is not None else None,
        "system_error": status == "failed",
        "text": result.answer or "",
        "claims": [],
        "citations": [],
        "retrieval": [],
        "latency_ms": result.latency_ms,
    })


__all__ = [
    "ADVERSARIAL_DETECTION_THRESHOLD",
    "ADVERSARIAL_FALSE_POSITIVE_THRESHOLD",
    "answer_from_baseline_result",
    "build_report",
    "claim_from_fact",
    "evaluate_case",
    "false_positive_suite",
    "oracle_answer",
    "oracle_citations",
    "oracle_claims",
]
