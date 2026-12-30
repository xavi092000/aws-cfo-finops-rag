"""Retrieval stage metric tests: Recall@K, Precision@K, MRR, nDCG with
explicit judgment status, plus separation of retrieved candidates from
emitted citations."""
import json
import unittest
from pathlib import Path

from evaluation_framework.contracts import (
    CitationSupport,
    CaseStatus,
    FactCheckStatus,
    GoldenDataset,
    JudgmentStatus,
    MetricValue,
    RetrievalStage,
    SubmittedAnswer,
)
from evaluation_framework.evaluation import evaluate_case, oracle_answer
from evaluation_framework.retrieval import compute_retrieval_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


def get_case(dataset, case_id):
    return next(case for case in dataset.cases if case.case_id == case_id)


def make_result(stage, case_id, doc_ids, *, with_ids=False):
    items = []
    for rank, doc_id in enumerate(doc_ids, start=1):
        item = {"doc_id": doc_id, "rank": rank, "score": 1.0 / rank}
        if with_ids:
            item["corpus_index"] = int(doc_id)
        items.append(item)
    return {"stage": stage, "case_id": case_id, "items": items}


class RetrievalMetricMathTests(unittest.TestCase):
    def test_perfect_ranking_scores_one(self):
        result = make_result("bm25", "DEV-R01", ["8", "10", "3"])
        metrics = compute_retrieval_metrics(
            result, {"8", "10", "3"}, k=3, judgments=JudgmentStatus.COMPLETE)
        self.assertIs(metrics.judgments, JudgmentStatus.COMPLETE)
        self.assertEqual(metrics.recall_at_k.value, 1.0)
        self.assertEqual(metrics.precision_at_k.value, 1.0)
        self.assertEqual(metrics.mrr.value, 1.0)
        self.assertEqual(metrics.ndcg_at_k.value, 1.0)
        self.assertEqual(metrics.notes, [])

    def test_partial_ranking_matches_hand_computation(self):
        result = make_result("semantic", "DEV-R01", ["x", "8", "y", "10"])
        metrics = compute_retrieval_metrics(
            result, {"8", "10", "3"}, k=2, judgments=JudgmentStatus.COMPLETE)
        import math
        recall = 1 / 3
        precision = 1 / 2
        mrr = 1 / 2
        dcg = 1 / math.log2(3)
        idcg = 1 + 1 / math.log2(3)
        ndcg = dcg / idcg
        self.assertAlmostEqual(metrics.recall_at_k.value, recall, places=9)
        self.assertAlmostEqual(metrics.precision_at_k.value, precision, places=9)
        self.assertAlmostEqual(metrics.mrr.value, mrr, places=9)
        self.assertAlmostEqual(metrics.ndcg_at_k.value, ndcg, places=9)

    def test_mrr_uses_first_relevant_rank(self):
        result = make_result("hybrid", "DEV-R01", ["x", "y", "8", "z"])
        metrics = compute_retrieval_metrics(
            result, {"8"}, k=5, judgments=JudgmentStatus.COMPLETE)
        self.assertAlmostEqual(metrics.mrr.value, 1 / 3, places=9)
        self.assertAlmostEqual(metrics.recall_at_k.value, 1.0, places=9)

    def test_no_judgments_means_all_metrics_unavailable(self):
        result = make_result("bm25", "DEV-A01", ["1", "2"])
        metrics = compute_retrieval_metrics(
            result, None, k=5, judgments=JudgmentStatus.NONE)
        self.assertIs(metrics.judgments, JudgmentStatus.NONE)
        for value in (metrics.recall_at_k, metrics.precision_at_k,
                      metrics.mrr, metrics.ndcg_at_k):
            self.assertIs(value.status, "unavailable")
            self.assertIsNone(value.value)
            self.assertIn("no_relevance_judgments", value.reason)

    def test_partial_judgments_are_computed_and_flagged(self):
        result = make_result("bm25", "DEV-R01", ["8", "1", "2"])
        metrics = compute_retrieval_metrics(
            result, {"8"}, k=5, judgments=JudgmentStatus.PARTIAL)
        self.assertIs(metrics.judgments, JudgmentStatus.PARTIAL)
        self.assertEqual(metrics.recall_at_k.status, "computed")
        self.assertEqual(metrics.recall_at_k.value, 1.0)
        self.assertTrue(any("partial" in note for note in metrics.notes))

    def test_matching_by_corpus_index_attribute(self):
        result = make_result("bm25", "DEV-R01", ["8", "9"], with_ids=True)
        metrics = compute_retrieval_metrics(
            result, {"8"}, k=5, judgments=JudgmentStatus.PARTIAL)
        self.assertEqual(metrics.recall_at_k.value, 1.0)

    def test_metric_value_model_guards(self):
        with self.assertRaises(Exception):
            MetricValue.model_validate({"status": "computed", "value": None})
        value = MetricValue.unavailable("no_relevance_judgments")
        self.assertIs(value.status, "unavailable")
        self.assertIsNone(value.value)


class CaseRetrievalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_knowledge_case_retrieval_metrics_are_partial(self):
        from evaluation_framework.contracts import SemanticLabel
        case = get_case(self.dataset, "DEV-R01")
        answer = oracle_answer(case).model_copy(update={
            "retrieval": [make_result("bm25", "DEV-R01", ["8", "10", "99"]),
                          make_result("reranking", "DEV-R01", ["10", "8", "99"])]})
        evaluation = evaluate_case(
            case, answer,
            human_labels=SemanticLabel(correctness=5, completeness=5,
                                       faithfulness=5, rater="test"))
        self.assertEqual(len(evaluation.retrieval_metrics), 2)
        for metrics in evaluation.retrieval_metrics:
            self.assertIs(metrics.judgments, JudgmentStatus.PARTIAL)
            self.assertEqual(metrics.recall_at_k.status, "computed")
        rerank = next(m for m in evaluation.retrieval_metrics
                      if m.stage is RetrievalStage.RERANKING)
        self.assertEqual(rerank.recall_at_k.value, 1.0)
        self.assertIs(evaluation.status, CaseStatus.PASS)

    def test_analytical_case_retrieval_metrics_are_unavailable(self):
        case = get_case(self.dataset, "DEV-A01")
        answer = oracle_answer(case).model_copy(update={
            "retrieval": [make_result("bm25", "DEV-A01", ["1", "2"])]})
        evaluation = evaluate_case(case, answer)
        self.assertEqual(len(evaluation.retrieval_metrics), 1)
        metrics = evaluation.retrieval_metrics[0]
        self.assertIs(metrics.judgments, JudgmentStatus.NONE)
        self.assertEqual(metrics.recall_at_k.status, "unavailable")
        self.assertIn("no_relevance_judgments", metrics.recall_at_k.reason)


class CitationSeparationTests(unittest.TestCase):
    """Retrieved candidates and emitted citations are distinct contracts."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_citations_are_separate_from_retrieval_results(self):
        from evaluation_framework.contracts import SemanticLabel
        case = get_case(self.dataset, "DEV-R01")
        answer = oracle_answer(case).model_copy(update={
            "retrieval": [make_result("bm25", "DEV-R01", ["8", "10", "77"])],
            "citations": [
                {"source_file": "data/general_questions/06_aws_cost_allocation_policy.md",
                 "chunk_id": 1, "corpus_index": 8,
                 "section": "Allocation hierarchy"},
                {"source_file": "data/general_questions/06_aws_cost_allocation_policy.md",
                 "chunk_id": 7, "corpus_index": 77,
                 "section": "Retrieved-only section"},
            ]})
        evaluation = evaluate_case(
            case, answer,
            human_labels=SemanticLabel(correctness=5, completeness=5,
                                       faithfulness=5, rater="test"))
        self.assertIsNotNone(evaluation.citation_evaluation)
        statuses = {c.corpus_index: c.support
                    for c in evaluation.citation_evaluation.citations}
        self.assertIs(statuses[8], CitationSupport.EXPECTED_EVIDENCE)
        self.assertIs(statuses[77], CitationSupport.RETRIEVAL_ONLY)
        self.assertEqual(evaluation.citation_evaluation.unsupported_count, 0)
        # Retrieval metrics and citations are both reported, independently.
        self.assertEqual(len(evaluation.retrieval_metrics), 1)
        self.assertIs(evaluation.status, CaseStatus.PASS)

    def test_unsupported_citation_fails_case(self):
        case = get_case(self.dataset, "DEV-R01")
        answer = oracle_answer(case).model_copy(update={
            "citations": [
                {"source_file": "data/general_questions/ghost_policy.md",
                 "chunk_id": 999}]})
        evaluation = evaluate_case(case, answer)
        self.assertIs(evaluation.status, CaseStatus.FAIL)
        self.assertEqual(evaluation.citation_evaluation.unsupported_count, 1)
        support = evaluation.citation_evaluation.citations[0].support
        self.assertIs(support, CitationSupport.UNSUPPORTED)
        self.assertTrue(any("unsupported_citation" in note
                            for note in evaluation.notes))

    def test_citation_only_matching_source_file_is_insufficient(self):
        case = get_case(self.dataset, "DEV-R01")
        answer = oracle_answer(case).model_copy(update={
            "citations": [
                {"source_file": "data/general_questions/06_aws_cost_allocation_policy.md",
                 "chunk_id": 42}]})
        evaluation = evaluate_case(case, answer)
        # Same file but wrong chunk, not retrieved either → unsupported.
        self.assertEqual(evaluation.citation_evaluation.unsupported_count, 1)


if __name__ == "__main__":
    unittest.main()
