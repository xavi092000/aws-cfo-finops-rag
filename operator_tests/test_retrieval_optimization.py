"""Focused tests; dependency adapters use fakes, not benchmark results."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evaluations.retrieval_optimization import (
    Params, SearchWorkspace, TARGETS, choose_best, development_queries,
    exact_order, fuse, neighbor_recall, select_context, suggest, tokenize,
)


class PrimitiveTests(unittest.TestCase):
    def test_tokenizers(self):
        self.assertEqual(tokenize("Cost, AWS!", "legacy"), ["cost,", "aws!"])
        self.assertEqual(tokenize("Cost, AWS!", "words"), ["cost", "aws"])

    def test_union(self):
        self.assertEqual(fuse([2, 3], [3, 1]), [2, 3, 1])

    def test_rrf(self):
        self.assertEqual(fuse([2, 3], [1, 3], "rrf", 10), [3, 2, 1])

    def test_rrf_stable_tie_and_dedup(self):
        self.assertEqual(fuse([2, 2], [1], "rrf", 10), [2, 1])

    def test_hnsw_parameter_constraints(self):
        with self.assertRaises(ValueError):
            Params(backend="hnsw", semantic_top_k=20, ef_search=10)
        with self.assertRaises(ValueError):
            Params(M=32, ef_construction=16)

    def test_exact_order_and_recall(self):
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        self.assertEqual(exact_order(np.array([1., 0.]), vectors, 2), [0, 1])
        self.assertEqual(neighbor_recall([0, 2], [0, 1]), .5)

    def test_context_hard_budget_and_prefix(self):
        chunks = [{"filename": "doc", "chunk_id": str(i), "text": text}
                  for i, text in enumerate(["one", "very long text " * 100, "two"])]
        got, n = select_context(chunks, [0, 1, 2], 3, 20, lambda s: len(s.split()))
        self.assertEqual(got, [0])
        self.assertLessEqual(n, 20)
        self.assertEqual(select_context(chunks, [0], 3, 1, lambda s: len(s.split())), ([], 0))

    def test_target_scope(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dataset.json"
            path.write_text(json.dumps({"cases": [
                *[{"case_id": cid, "split": "development", "question": cid} for cid in TARGETS],
                {"case_id": "other", "split": "held_out", "question": "not a target"}]}))
            self.assertEqual(tuple(development_queries(path)), TARGETS)
            path.write_text('{"cases":[]}')
            with self.assertRaises(ValueError):
                development_queries(path)

    def test_selection_prefers_recall_then_tokens(self):
        rows = [{"mean_recall": r, "total_tokens": n, "rows": []}
                for r, n in [(0.5, 10), (.8, 100), (.8, 50)]]
        self.assertIs(choose_best(rows), rows[2])

    def test_trial_suggestion_constraints(self):
        class Trial:
            def suggest_categorical(self, key, values): return values[-1]
            def suggest_int(self, key, lo, hi): return hi
            def suggest_float(self, key, lo, hi): return hi
        p = suggest(Trial(), "both")
        self.assertEqual(p.backend, "hnsw")
        self.assertEqual(p.fusion, "rrf")
        self.assertGreaterEqual(p.ef_search, p.semantic_top_k)


class FakeEmbedding:
    def __init__(self): self.calls = 0
    def encode(self, x, normalize_embeddings=True):
        self.calls += 1
        if isinstance(x, list): return np.eye(len(x), dtype=np.float32)
        return np.array([1., 0., 0.])


class FakeRerank:
    def __init__(self): self.calls = 0
    def predict(self, pairs):
        self.calls += 1
        return [float("evidence" in text) for _, text in pairs]


class FakeBM25:
    def __init__(self, texts, k1, b): self.texts = texts
    def get_scores(self, q): return np.array([len(set(q) & set(t)) for t in self.texts])


class FakeIndex:
    def __init__(self, space, dim): self.ef = None
    def init_index(self, **kwargs): self.kwargs = kwargs
    def add_items(self, vectors, labels, num_threads): self.vectors = vectors
    def set_ef(self, ef): self.ef = ef
    def knn_query(self, v, k, num_threads):
        return np.array([exact_order(v, self.vectors, k)]), np.zeros((1, k))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.embed, self.rerank = FakeEmbedding(), FakeRerank()
        chunks = [{"filename": "doc", "chunk_id": str(i), "text": t} for i, t in enumerate(
            ["wrong", "evidence", "other"])]
        self.workspace = SearchWorkspace(
            chunks, {"DEV-R01": "evidence"}, self.embed, self.rerank,
            lambda s: len(s.split()),
            lambda cid, selected: {"coverage": float(any(c["text"] == "evidence" for c in selected)),
                                   "unmatched_chunks": 0})

    def test_cached_pipeline_and_uncached_replay(self):
        p = Params(bm25_top_k=2, semantic_top_k=2, final_context_k=1)
        with patch.dict(sys.modules, {"rank_bm25": types.SimpleNamespace(BM25Okapi=FakeBM25)}):
            a = self.workspace.evaluate(p, {"DEV-R01": 100})
            b = self.workspace.evaluate(p, {"DEV-R01": 100})
            self.assertEqual(self.rerank.calls, 1)
            self.assertEqual(self.embed.calls, 2)
            self.assertEqual(a["rows"][0]["context"], [1])
            self.assertEqual(a["mean_recall"], b["mean_recall"])
            c = self.workspace.evaluate(p, {"DEV-R01": 100}, use_cache=False)
            self.assertEqual(self.rerank.calls, 2)
            self.assertEqual(c["mean_recall"], 1.)

    def test_hnsw_adapter_reuses_index_and_sets_ef(self):
        with patch.dict(sys.modules, {"hnswlib": types.SimpleNamespace(Index=FakeIndex)}):
            p = Params(backend="hnsw", ef_search=20)
            idx = self.workspace.hnsw(p)
            self.assertEqual(idx.kwargs["M"], 16)
            self.assertEqual(idx.kwargs["ef_construction"], 128)
            self.assertEqual(self.workspace.semantic("DEV-R01", p)[0], 0)
            p2 = Params(backend="hnsw", ef_search=80)
            self.assertIs(self.workspace.hnsw(p2), idx)
            self.assertEqual(idx.ef, 80)
            self.assertEqual(len(self.workspace.hnsw_sweep()), 24)


if __name__ == "__main__":
    unittest.main()
