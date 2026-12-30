"""Retrieval stage metrics for Evaluation Framework v2.

Computes Recall@K, Precision@K, MRR and nDCG@K per retrieval stage
(bm25 / semantic / hybrid / reranking) against relevance judgments derived
from the golden dataset's ``knowledge_corpus`` evidence.

Judgment honesty rules
----------------------
* Cases without knowledge evidence have **no relevance judgments**: every
  metric is reported as ``unavailable`` with an explicit reason.
* Cases with knowledge evidence have **partial** judgments (the dataset
  annotates required phrases for selected sections, not the full relevant
  set): metrics are computed but flagged as lower bounds via
  ``judgments="partial"`` and a note.
* ``JudgmentStatus.COMPLETE`` is reserved for future fully-annotated
  judgments and can be passed explicitly by callers.

``corpus_index`` is the canonical document identity of this repository's
corpus; ``doc_id`` and ``chunk_id`` are also matched when present.
This module never performs network calls.
"""
from __future__ import annotations

import math
from typing import Iterable

from evaluation_framework.contracts import (
    GoldenCase,
    JudgmentStatus,
    MetricValue,
    RetrievalMetrics,
    RetrievalResult,
    RetrievedItem,
)

DEFAULT_RETRIEVAL_K = 5
PARTIAL_JUDGMENT_NOTE = (
    "relevance_judgments_incomplete: metrics are computed against a partial "
    "gold set and must be read as lower bounds"
)


def relevance_from_case(case: GoldenCase) -> tuple[set[str] | None, JudgmentStatus]:
    """Relevant document ids derivable from expected evidence.

    Returns ``(None, NONE)`` when the case carries no knowledge evidence
    (no judgments exist), otherwise the corpus indices of the required
    knowledge sections with judgment status ``PARTIAL``.
    """
    relevant = {
        str(evidence.corpus_index)
        for evidence in case.expected_evidence
        if evidence.type == "knowledge_corpus"
    }
    if not relevant:
        return None, JudgmentStatus.NONE
    return relevant, JudgmentStatus.PARTIAL


def _is_relevant(item: RetrievedItem, relevant: set[str]) -> bool:
    if item.doc_id in relevant:
        return True
    if item.corpus_index is not None and str(item.corpus_index) in relevant:
        return True
    if item.chunk_id is not None and str(item.chunk_id) in relevant:
        return True
    return False


def _as_result(value: RetrievalResult | dict) -> RetrievalResult:
    if isinstance(value, RetrievalResult):
        return value
    return RetrievalResult.model_validate(value)


def compute_retrieval_metrics(
    result: RetrievalResult | dict,
    relevant_doc_ids: Iterable[str] | None,
    *,
    k: int,
    judgments: JudgmentStatus,
) -> RetrievalMetrics:
    """Compute Recall@K / Precision@K / MRR / nDCG@K for one stage result.

    Unavailable metrics always carry an explicit reason; partial judgments
    are always flagged in ``judgments`` and ``notes``.
    """
    result = _as_result(result)
    relevant: set[str] | None = set(relevant_doc_ids) if relevant_doc_ids else None

    if relevant is None or not relevant:
        reason = "no_relevance_judgments_for_case"
        if judgments is JudgmentStatus.COMPLETE:
            note = ("judgments marked complete but no relevant documents "
                    "are annotated; treating as no judgments")
            return RetrievalMetrics(
                stage=result.stage, case_id=result.case_id, k=k,
                recall_at_k=MetricValue.unavailable(reason),
                precision_at_k=MetricValue.unavailable(reason),
                mrr=MetricValue.unavailable(reason),
                ndcg_at_k=MetricValue.unavailable(reason),
                judgments=JudgmentStatus.NONE, notes=[note])
        return RetrievalMetrics(
            stage=result.stage, case_id=result.case_id, k=k,
            recall_at_k=MetricValue.unavailable(reason),
            precision_at_k=MetricValue.unavailable(reason),
            mrr=MetricValue.unavailable(reason),
            ndcg_at_k=MetricValue.unavailable(reason),
            judgments=JudgmentStatus.NONE,
            notes=["relevance judgments are not annotated for this case"])

    items = result.items
    top_k = items[:k]
    hits = sum(1 for item in top_k if _is_relevant(item, relevant))
    recall = hits / len(relevant)
    precision = hits / k

    first_rank = next(
        (index for index, item in enumerate(items, start=1)
         if _is_relevant(item, relevant)),
        None)
    mrr = 0.0 if first_rank is None else 1.0 / first_rank

    dcg = sum(
        (1.0 / math.log2(index + 1))
        for index, item in enumerate(top_k, start=1)
        if _is_relevant(item, relevant))
    ideal_length = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_length + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    notes: list[str] = []
    if judgments is JudgmentStatus.PARTIAL:
        notes.append(PARTIAL_JUDGMENT_NOTE)

    return RetrievalMetrics(
        stage=result.stage,
        case_id=result.case_id,
        k=k,
        recall_at_k=MetricValue.computed(recall),
        precision_at_k=MetricValue.computed(precision),
        mrr=MetricValue.computed(mrr),
        ndcg_at_k=MetricValue.computed(ndcg),
        judgments=judgments,
        notes=notes,
    )
