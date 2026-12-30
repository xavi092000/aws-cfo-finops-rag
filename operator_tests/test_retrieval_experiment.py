"""Offline retrieval-only experiment (final_context_k = 3,4,5,6) tests.

TDD red phase for ``evaluations/retrieval_experiment.py``.

Covers:
* legacy retrieval configuration preserved exactly (BM25 top-5,
  semantic top-5, rank-union candidates, cross-encoder rerank order,
  model ids unchanged);
* candidate merging (semantic-first, deduplicated);
* stage-level recording: valid ``RetrievalResult`` per stage and
  ``StageTelemetry`` entries consumed by ``run_experiment``;
* context building in the legacy ``[Source N] File: ... | Chunk: ...``
  format and context token counting when tiktoken is available;
* per-k report assembly through the existing ``run_experiment``
  interface: per-case and aggregate evidence recall@k, MRR, context
  tokens, retrieval latency from telemetry;
* development-split-only enforcement (held-out and unknown cases are
  rejected by the report phase);
* no model / sentence-transformers import at module import time.

No models are loaded, no network, no paid APIs, no generative LLM, no
Optuna, no legacy pipeline import.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation_framework.contracts import (
    GoldenDataset,
    RetrievalStage,
)
from evaluation_framework.experiment import ExperimentError

from evaluations import retrieval_experiment as rx

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"

TARGET_IDS = ["DEV-R01", "DEV-R02", "DEV-H01", "DEV-H02"]

# Known synthetic reranked orders (doc_id = corpus_index as strings).
# Relevance sets: R01 {8,10}, R02 {31}, H01 {21}, H02 {43,46}.
RERANK_ORDERS = {
    "DEV-R01": ["8", "99", "10", "97", "96", "95"],
    "DEV-R02": ["99", "31", "98", "97", "96", "95"],
    "DEV-H01": ["99", "98", "97", "21", "96", "95"],
    "DEV-H02": ["43", "99", "98", "97", "96", "46"],
}

# Expected recall@k from the synthetic orders:
#   k=3: R01 1.0 (8,10 both in top3), R02 1.0 (31@2), H01 0.0 (21@4),
#        H02 0.5 (43@1 only)                      -> mean 0.625
#   k=4: R01 1.0, R02 1.0, H01 1.0, H02 0.5      -> mean 0.875
#   k=5: same as k=4                              -> mean 0.875
#   k=6: all 1.0 (46@6 enters)                    -> mean 1.0
EXPECTED_RECALL_MEAN = {3: 0.625, 4: 0.875, 5: 0.875, 6: 1.0}
# MRR is computed over the full reranked list, independent of k:
#   R01 1/1, R02 1/2, H01 1/4, H02 1/1 -> mean 0.6875
EXPECTED_MRR_MEAN = 0.6875
EXPECTED_PER_CASE_MRR = {
    "DEV-R01": 1.0, "DEV-R02": 0.5, "DEV-H01": 0.25, "DEV-H02": 1.0,
}
EXPECTED_PER_CASE_RECALL_K3 = {
    "DEV-R01": 1.0, "DEV-R02": 1.0, "DEV-H01": 0.0, "DEV-H02": 0.5,
}


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


def make_chunks(count=100):
    return [{"filename": f"f{i}.md", "chunk_id": str(i),
             "text": f"chunk text {i} about finops cost allocation"}
            for i in range(count)]


def items_for(order, limit=None):
    selected = order if limit is None else order[:limit]
    return [{"doc_id": doc_id, "rank": rank, "score": 1.0 / rank}
            for rank, doc_id in enumerate(selected, start=1)]


def make_artifact(dataset=None):
    dataset = dataset or load_dataset()
    queries = {case.case_id: case.question for case in dataset.cases}
    stage_results = []
    telemetry = []
    for case_id, order in RERANK_ORDERS.items():
        stage_results.append({
            "stage": "bm25", "case_id": case_id,
            "items": items_for(order, limit=5),
            "params": {"top_k": 5},
        })
        stage_results.append({
            "stage": "semantic", "case_id": case_id,
            "items": items_for(order, limit=5),
            "params": {"top_k": 5},
        })
        stage_results.append({
            "stage": "reranking", "case_id": case_id,
            "items": items_for(order),
            "params": {"candidates": len(order)},
        })
        telemetry.extend([
            {"stage": "bm25", "case_id": case_id, "latency_ms": 2.0,
             "candidate_count": 5, "engine": "BM25Okapi"},
            {"stage": "semantic", "case_id": case_id, "latency_ms": 8.0,
             "candidate_count": 65, "engine": "all-MiniLM-L6-v2"},
            {"stage": "reranking", "case_id": case_id, "latency_ms": 4.0,
             "candidate_count": len(order),
             "engine": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
        ])
    return {
        "artifact_kind": "retrieval_context_k",
        "generated_at": "2026-12-22T00:00:00+00:00",
        "dataset_file": "evaluations/golden_dataset_v1_1.json",
        "dataset_sha256": "placeholder",
        "chunks_file": "data/chunks_general_questions.json",
        "chunks_sha256": "placeholder",
        "config": {
            "bm25_top_k": 5,
            "semantic_top_k": 5,
            "final_context_k": [3, 4, 5, 6],
            "bm25_engine": "rank_bm25.BM25Okapi",
            "embedding_model": "all-MiniLM-L6-v2",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "fusion": "semantic-first rank union, cross-encoder rerank",
        },
        "cases": [{"case_id": case_id, "query": queries[case_id]}
                  for case_id in TARGET_IDS],
        "stage_results": stage_results,
        "telemetry": telemetry,
    }


class ModuleImportTests(unittest.TestCase):
    def test_module_import_is_model_and_llm_free(self):
        # Isolated subprocess: other test modules in the full suite may
        # legitimately import the legacy pipeline (which pulls openai),
        # so import hygiene must be verified in a clean interpreter.
        import subprocess

        code = (
            "import sys\n"
            "import evaluations.retrieval_experiment\n"
            "banned = ['sentence_transformers', 'transformers', 'openai',\n"
            "          'optuna', 'boto3']\n"
            "found = [name for name in banned if name in sys.modules]\n"
            "sys.exit(1 if found else 0)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
        self.assertEqual(
            completed.returncode, 0,
            f"banned modules imported: {completed.stdout} "
            f"{completed.stderr}")

    def test_legacy_configuration_constants_unchanged(self):
        self.assertEqual(rx.BM25_TOP_K, 5)
        self.assertEqual(rx.SEMANTIC_TOP_K, 5)
        self.assertEqual(rx.FINAL_CONTEXT_KS, (3, 4, 5, 6))
        self.assertEqual(rx.EMBEDDING_MODEL, "all-MiniLM-L6-v2")
        self.assertEqual(rx.RERANKER_MODEL,
                         "cross-encoder/ms-marco-MiniLM-L-6-v2")

    @unittest.skipIf(
        importlib.util.find_spec("sentence_transformers") is not None,
        "engine available in this environment")
    def test_retrieve_phase_fails_cleanly_without_engine(self):
        with self.assertRaises(RuntimeError):
            rx.load_retrieval_engines()


class CandidateMergeTests(unittest.TestCase):
    def test_merge_candidates_is_semantic_first_deduplicated(self):
        self.assertEqual(rx.merge_candidates([3, 1, 2], [2, 4]),
                         [3, 1, 2, 4])

    def test_merge_candidates_keeps_all_when_disjoint(self):
        self.assertEqual(rx.merge_candidates([0, 1], [2, 3]),
                         [0, 1, 2, 3])


class StageResultTests(unittest.TestCase):
    def test_stage_result_is_a_valid_contract(self):
        chunks = make_chunks(100)
        result = rx.stage_result(
            RetrievalStage.RERANKING, "DEV-R01", [8, 10, 31], chunks,
            [3.5, 2.5, 1.5])
        self.assertIs(result.stage, RetrievalStage.RERANKING)
        self.assertEqual(result.case_id, "DEV-R01")
        self.assertEqual([i.doc_id for i in result.items],
                         ["8", "10", "31"])
        self.assertEqual([i.rank for i in result.items], [1, 2, 3])
        self.assertEqual([i.corpus_index for i in result.items],
                         [8, 10, 31])
        self.assertEqual([i.score for i in result.items],
                         [3.5, 2.5, 1.5])

    def test_stage_result_rejects_duplicate_documents(self):
        chunks = make_chunks(100)
        with self.assertRaises(Exception):
            rx.stage_result(RetrievalStage.BM25, "DEV-R01", [8, 8], chunks,
                            [1.0, 0.5])


class ContextAndTokenTests(unittest.TestCase):
    def test_build_context_matches_legacy_format_and_k(self):
        chunks = make_chunks(100)
        context = rx.build_context(chunks, [8, 10, 31], 2)
        self.assertTrue(context.startswith(
            "[Source 1] File: f8.md | Chunk: 8\nchunk text 8"))
        self.assertIn("[Source 2] File: f10.md | Chunk: 10", context)
        self.assertNotIn("f31.md", context)
        self.assertEqual(rx.build_context(chunks, [8, 10], 0), "")

    def test_count_context_tokens_available(self):
        tokens = rx.count_context_tokens(
            "Total product actual cost was $16,514.51.")
        self.assertIsNotNone(tokens)
        self.assertGreater(tokens, 5)

    def test_count_context_tokens_unavailable_without_encoding(self):
        self.assertIsNone(
            rx.count_context_tokens("anything", encoding_name=None))


class TargetCaseTests(unittest.TestCase):
    def test_target_cases_are_the_four_development_retrieval_cases(self):
        dataset = load_dataset()
        cases = rx.select_target_cases(dataset)
        self.assertEqual([c.case_id for c in cases], TARGET_IDS)
        for case in cases:
            self.assertIs(case.split.value, "development")
            self.assertTrue(case.question)

    def test_select_target_cases_rejects_missing_targets(self):
        dataset = load_dataset()
        trimmed = dataset.model_copy(update={
            "cases": [c for c in dataset.cases if c.case_id != "DEV-H02"]})
        with self.assertRaises(ValueError):
            rx.select_target_cases(trimmed)


class ReportPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.chunks = make_chunks(100)
        cls.report = rx.evaluate_artifact(
            artifact=make_artifact(cls.dataset),
            dataset=cls.dataset,
            chunks=cls.chunks)

    def test_report_runs_one_experiment_per_k_value(self):
        self.assertEqual(self.report["k_values"], [3, 4, 5, 6])
        self.assertEqual(len(self.report["runs"]), 4)
        for run, k in zip(self.report["runs"], [3, 4, 5, 6]):
            self.assertEqual(run["k"], k)
            experiment = run["experiment"]
            self.assertEqual(experiment["status"], "completed")
            self.assertEqual(experiment["objective_metric"], "recall_at_k")
            self.assertEqual(experiment["objective_value"],
                             EXPECTED_RECALL_MEAN[k])
            self.assertFalse(experiment["parameters"]["generative_enabled"])
            self.assertFalse(experiment["metadata"]["optuna_used"])
            self.assertEqual(experiment["metadata"]["split"], "development")
            self.assertEqual(len(experiment["stage_metrics"]), 4)
            self.assertTrue(all(m["stage"] == "reranking"
                                for m in experiment["stage_metrics"]))
            self.assertEqual(len(experiment["stage_telemetry"]), 12)

    def test_per_case_recall_at_k(self):
        k3 = next(run for run in self.report["runs"] if run["k"] == 3)
        rows = {row["case_id"]: row for row in k3["per_case"]}
        for case_id, expected in EXPECTED_PER_CASE_RECALL_K3.items():
            self.assertEqual(rows[case_id]["recall_at_k"], expected,
                             case_id)

    def test_per_case_and_aggregate_mrr(self):
        k6 = next(run for run in self.report["runs"] if run["k"] == 6)
        rows = {row["case_id"]: row for row in k6["per_case"]}
        for case_id, expected in EXPECTED_PER_CASE_MRR.items():
            self.assertEqual(rows[case_id]["mrr"], expected, case_id)
        self.assertEqual(k6["aggregate"]["mrr_mean"], EXPECTED_MRR_MEAN)
        # MRR is computed over the full reranked list: identical at every k.
        for run in self.report["runs"]:
            self.assertEqual(run["aggregate"]["mrr_mean"],
                             EXPECTED_MRR_MEAN)

    def test_aggregate_recall_matches_hand_computed_values(self):
        for run in self.report["runs"]:
            self.assertEqual(run["aggregate"]["recall_at_k_mean"],
                             EXPECTED_RECALL_MEAN[run["k"]])

    def test_context_tokens_increase_with_k(self):
        per_case = {k: {row["case_id"]: row["context_tokens"]
                        for row in run["per_case"]}
                    for k, run in zip([3, 4, 5, 6], self.report["runs"])}
        for case_id in TARGET_IDS:
            self.assertIsNotNone(per_case[3][case_id])
            self.assertGreater(per_case[3][case_id], 0)
            self.assertGreaterEqual(per_case[6][case_id],
                                    per_case[3][case_id])
        totals = {k: run["aggregate"]["context_tokens_total"]
                  for k, run in zip([3, 4, 5, 6], self.report["runs"])}
        self.assertGreater(totals[6], totals[3])

    def test_latency_reported_from_stage_telemetry(self):
        latency = self.report["latency_ms"]
        self.assertEqual(latency["per_case_total"],
                         {case_id: 14.0 for case_id in TARGET_IDS})
        self.assertEqual(latency["per_stage_mean"],
                         {"bm25": 2.0, "semantic": 8.0, "reranking": 4.0})
        self.assertEqual(latency["retrieval_total"], 56.0)

    def test_report_records_queries_and_partial_judgment_note(self):
        queries = self.report["queries"]
        self.assertEqual(set(queries), set(TARGET_IDS))
        dataset_queries = {c.case_id: c.question for c in self.dataset.cases}
        for case_id, query in queries.items():
            self.assertEqual(query, dataset_queries[case_id])
        self.assertTrue(any("lower bound" in note
                            for note in self.report["notes"]))


class ReportPhaseProtectionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset()
        self.chunks = make_chunks(100)

    def test_held_out_case_in_artifact_is_rejected(self):
        artifact = make_artifact(self.dataset)
        artifact["stage_results"][-1]["case_id"] = "HELD-R01"
        artifact["telemetry"][-1]["case_id"] = "HELD-R01"
        with self.assertRaises(ExperimentError):
            rx.evaluate_artifact(artifact=artifact, dataset=self.dataset,
                                 chunks=self.chunks)

    def test_unknown_case_in_artifact_is_rejected(self):
        artifact = make_artifact(self.dataset)
        artifact["stage_results"][-1]["case_id"] = "DEV-Z99"
        with self.assertRaises(ExperimentError):
            rx.evaluate_artifact(artifact=artifact, dataset=self.dataset,
                                 chunks=self.chunks)


class CliReportPhaseTests(unittest.TestCase):
    def test_main_report_phase_writes_results_json(self):
        dataset = load_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            artifact_path = Path(tmp) / "artifact.json"
            results_path = Path(tmp) / "results.json"
            chunks_path = Path(tmp) / "chunks.json"
            artifact_path.write_text(
                json.dumps(make_artifact(dataset)), encoding="utf-8")
            chunks_path.write_text(
                json.dumps(make_chunks(100)), encoding="utf-8")
            exit_code = rx.main([
                "--phase", "report",
                "--artifact", str(artifact_path),
                "--chunks", str(chunks_path),
                "--results", str(results_path),
            ])
            self.assertEqual(exit_code, 0)
            results = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(results["k_values"], [3, 4, 5, 6])
            self.assertEqual(results["runs"][0]["aggregate"][
                "recall_at_k_mean"], 0.625)
            self.assertEqual(results["case_ids"], TARGET_IDS)


if __name__ == "__main__":
    unittest.main()
