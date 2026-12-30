"""Targeted tests for the isolated GEO retrieval/context-assembly harness.

These tests never load models, call a network/API, modify the corpus or
golden dataset, or invoke Query Understanding. Cached experiment outputs are
not required.
"""
import math
import tempfile
import unittest
from pathlib import Path

from evaluations import geo_retrieval_harness as h
from operator_runtime.geo_candidate import format_context


class FakeEncoding:
    def encode(self, text):
        return text.split()


def tiny_case(case_id, matched, expected, tokens, selected=None):
    return {
        "case_id": case_id,
        "evidence_matched": matched,
        "evidence_expected": expected,
        "evidence_recall": matched / expected,
        "complete_coverage": matched == expected,
        "context_tokens": tokens,
        "proof_lost_by_truncation": False,
        "selected_indices": selected or [0],
        "chunk_selected_metrics": {"mrr": 1.0 if matched else 0.0,
                                   "ndcg_at_6": 1.0 if matched else 0.0},
        "reranked_metrics": {
            "evidence_recall_at_4": {"matched": matched, "expected": expected},
            "evidence_recall_at_6": {"matched": matched, "expected": expected},
            "chunk_recall_at_4": 1.0 if matched else 0.0,
            "chunk_mrr": 1.0 if matched else 0.0,
            "chunk_ndcg_at_4": 1.0 if matched else 0.0,
            "chunk_ndcg_at_6": 1.0 if matched else 0.0,
        },
    }


class HarnessTests(unittest.TestCase):
    def test_freeze_cohort_counts_hashes_and_h08_exclusion(self):
        config = h.freeze_cohort()
        self.assertEqual(config["inputs_sha256"], h.EXPECTED_FILE_SHA256)
        self.assertEqual(config["corpus"]["canonical_sha256"],
                         h.EXPECTED_CORPUS_CANONICAL_SHA256)
        rows = config["rows"]
        self.assertEqual(len(rows), 32)
        self.assertEqual(sum(1 for r in rows if r["evaluable"]), 31)
        h08 = next(r for r in rows if r["case_id"] == "GEO2-DEV-H08")
        self.assertFalse(h08["evaluable"])
        self.assertEqual(h08["non_evaluable_reason"],
                         "query_understanding_blocked_no_saved_plan")
        self.assertEqual(h08["expected_passage_count"], 6)
        self.assertEqual(h08["n_knowledge_questions"], 0)
        for row in rows:
            if row["evaluable"]:
                self.assertEqual(row["n_knowledge_questions"], 1)
                self.assertEqual(row["plan_route"] is not None, True)
                self.assertIsNotNone(row["plan_sha256"])
        summary = config["cohort"]
        self.assertEqual(summary["n_all"], 32)
        self.assertEqual(summary["n_evaluable"], 31)
        self.assertEqual(summary["expected_passages_evaluable"], 94)
        self.assertEqual(summary["stored_report_32_case_baseline"]["matched"], 86)
        self.assertEqual(summary["stored_report_32_case_baseline"]["expected"], 100)

    def test_document_titles_and_section_hierarchy_from_corpus(self):
        chunks = [
            {"filename": "a.md", "chunk_id": "1",
             "text": "# Alpha Guide\n\nIntro\n\n## Section\n### Sub\nBody\n\n#### Deep\nx"},
            {"filename": "a.md", "chunk_id": "2",
             "text": "## Second\nfoo\n## Third\nbar"},
            {"filename": "b.md", "chunk_id": "1", "text": "# Beta\n"},
        ]
        self.assertEqual(h.document_titles(chunks),
                         {"a.md": "Alpha Guide", "b.md": "Beta"})
        metadata = h.build_chunk_metadata(chunks)
        self.assertEqual(metadata[0]["section_hierarchy"], [
            "H2: Section",
            "H2: Section > H3: Sub",
            "H2: Section > H3: Sub > H4: Deep",
        ])
        self.assertEqual(metadata[1]["section_hierarchy"],
                         ["H2: Second", "H2: Third"])
        with self.assertRaises(ValueError):
            h.document_titles([{"filename": "missing.md", "chunk_id": "1",
                                "text": "no title"}])

    def test_metadata_prefix_variants_and_reranker_only_text(self):
        meta = {"doc_title": "Alpha Guide",
                "section_hierarchy": ["H2: Section", "H2: Section > H3: Sub"]}
        original = "# Original evidence\nExact body."
        self.assertEqual(h.metadata_prefix(meta, "current"), "")
        self.assertEqual(h.reranker_input_text(meta, original, "current"), original)
        title_text = h.reranker_input_text(meta, original, "title")
        heading_text = h.reranker_input_text(meta, original, "headings")
        both_text = h.reranker_input_text(meta, original, "title+headings")
        self.assertTrue(title_text.startswith("Document title: Alpha Guide\n\n"))
        self.assertNotIn("Section hierarchy:", title_text)
        self.assertTrue(heading_text.startswith(
            "Section hierarchy: H2: Section | H2: Section > H3: Sub\n\n"))
        self.assertNotIn("Document title:", heading_text)
        self.assertIn("Document title: Alpha Guide", both_text)
        self.assertIn("Section hierarchy:", both_text)
        self.assertTrue(both_text.endswith("\n\n" + original))
        self.assertEqual(original, "# Original evidence\nExact body.")
        empty = {"doc_title": "Empty", "section_hierarchy": []}
        self.assertIn("Section hierarchy: (none)",
                      h.metadata_prefix(empty, "headings"))
        with self.assertRaises(ValueError):
            h.metadata_prefix(meta, "unknown")

    def test_context_coverage_uses_transmitted_original_evidence_only(self):
        rows = [
            {"filename": "docs/a.md", "chunk_id": "1",
             "text": "Exact   evidence in A."},
            {"filename": "b.md", "chunk_id": "2",
             "text": "Document title: Exact evidence in A.\n\nother body"},
        ]
        context = format_context(rows)
        blocks = h.parse_context_blocks(context)
        self.assertEqual([b["filename"] for b in blocks], ["a.md", "b.md"])
        self.assertEqual([b["chunk_id"] for b in blocks], ["1", "2"])
        self.assertEqual(blocks[0]["text"], "Exact   evidence in A.")
        expected = [{"source_file": "data/docs/a.md",
                     "required_passages": ["exact evidence in A"]}]
        found = h.context_coverage(expected, context)
        self.assertEqual(found["matched"], 1)
        # A requirement present only in b.md's prefix/body cannot validate a.md.
        wrong_file = [{"source_file": "data/a.md",
                       "required_passages": ["Document title: Exact evidence"]}]
        self.assertEqual(h.context_coverage(wrong_file, context)["matched"], 0)
        cross_chunk = [{"source_file": "data/docs/a.md",
                        "required_passages": ["in A. [Source 1]"]}]
        self.assertEqual(h.context_coverage(cross_chunk, context)["matched"], 0)
        missing = [{"source_file": "data/docs/a.md",
                    "required_passages": ["absent passage"]}]
        self.assertEqual(h.context_coverage(missing, context)["recall"], 0.0)

    def test_relevant_chunks_and_partial_judgment_rank_metrics(self):
        chunks = [
            {"filename": "a.md", "chunk_id": "1", "text": "foo"},
            {"filename": "a.md", "chunk_id": "2", "text": "bar foo"},
            {"filename": "a.md", "chunk_id": "3", "text": "baz"},
            {"filename": "b.md", "chunk_id": "1", "text": "foo bar"},
        ]
        expected = [{"source_file": "docs/a.md",
                     "required_passages": ["foo", "bar"]}]
        relevant = h.relevant_chunk_indices(expected, chunks)
        self.assertEqual(relevant, {0, 1})
        metrics = h.rank_metrics("X", [2, 1, 0], relevant, k=3)
        self.assertAlmostEqual(metrics["mrr"], 1 / 2)
        self.assertAlmostEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        dcg = 1 / math.log2(3) + 1 / math.log2(4)
        idcg = 1 + 1 / math.log2(3)
        self.assertAlmostEqual(metrics["ndcg_at_k"], dcg / idcg)
        self.assertEqual(metrics["judgments"], "partial")
        with self.assertRaises(ValueError):
            h.relevant_chunk_indices(
                [{"source_file": "a.md", "required_passages": ["absent"]}],
                chunks)

    def test_aggregate_and_compare_enforce_same_cohort(self):
        base = [tiny_case("A", 2, 2, 100), tiny_case("B", 1, 2, 200)]
        cand = [tiny_case("A", 2, 2, 100), tiny_case("B", 2, 2, 190)]
        aggregate = h.aggregate_case_results(base)
        self.assertEqual(aggregate["cases"], 2)
        self.assertEqual(aggregate["evidence_matched"], 3)
        self.assertEqual(aggregate["expected_passages"], 4)
        self.assertAlmostEqual(aggregate["evidence_recall_micro"], 0.75)
        self.assertAlmostEqual(aggregate["evidence_recall_macro"], 0.75)
        self.assertEqual(aggregate["complete_coverage_cases"], 1)
        self.assertAlmostEqual(aggregate["complete_coverage_rate"], 0.5)
        self.assertEqual(aggregate["context_tokens_total"], 300)
        comparison = h.compare_to_baseline(base, cand)
        self.assertEqual(comparison["counts"],
                         {"improved": 1, "regressed": 0, "unchanged": 1,
                          "total": 2})
        self.assertEqual(comparison["improved_cases"][0]["case_id"], "B")
        with self.assertRaises(ValueError):
            h.compare_to_baseline(base, list(reversed(cand)))
        with self.assertRaises(ValueError):
            h.compare_to_baseline(base, cand[:1])

    def test_selection_skips_oversized_and_respects_budget_and_k(self):
        chunks = [
            {"filename": "d.md", "chunk_id": "0", "text": "# D\n\n" + "x" * 200},
            {"filename": "d.md", "chunk_id": "1", "text": "y" * 10},
            {"filename": "d.md", "chunk_id": "2", "text": "z" * 10},
            {"filename": "d.md", "chunk_id": "3", "text": "w" * 30},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cache = h.ArtifactCache(Path(tmp), enabled=False)
            artifacts = h.RetrievalArtifacts(
                chunks, cache, encoding=FakeEncoding())
            artifact = {
                "semantic_scores": [0.0] * 4,
                "bm25_scores": [0.0] * 4,
            }
            ranked = [(0, 4.0), (1, 3.0), (2, 2.0), (3, 1.0)]
            count = lambda text: len(text)
            selected = artifacts.select(
                artifact, ranked, budget=130, final_context_k=4,
                count_fn=count, collect_decisions=True)
            self.assertEqual(selected["selected_indices"], [1, 2])
            self.assertLessEqual(selected["context_tokens"], 130)
            self.assertEqual([s["index"] for s in selected["skipped"]], [0, 3])
            self.assertEqual(
                [d["decision"] for d in selected["decisions"]],
                ["skipped_budget", "selected", "selected",
                 "skipped_budget"])
            limited = artifacts.select(
                artifact, ranked, budget=1000, final_context_k=2,
                count_fn=count)
            self.assertEqual(limited["selected_indices"], [0, 1])
            self.assertEqual(limited["skipped"], [])

    def test_cache_hit_and_representation_keys_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = h.ArtifactCache(Path(tmp), enabled=True)
            payload = {"kind": "example"}
            cache.put("ns", payload, {"value": 3})
            self.assertEqual(cache.get("ns", payload), {"value": 3})
            self.assertEqual(cache.stats["ns"]["hit"], 1)
            self.assertIsNone(cache.get("ns", {"kind": "other"}))
            disabled = h.ArtifactCache(Path(tmp), enabled=False)
            self.assertIsNone(disabled.get("ns", payload))
            base = h.rerank_key_payload("q", [2, 1], ["text"], "current")
            title = h.rerank_key_payload("q", [2, 1],
                                         ["Document title: D\n\ntext"], "title")
            changed_order = h.rerank_key_payload("q", [1, 2], ["text"], "current")
            self.assertNotEqual(base, title)
            self.assertNotEqual(base, changed_order)
            self.assertNotEqual(
                h.embedding_key_payload(["a", "b"]),
                h.embedding_key_payload(["b", "a"]))

    def test_grid_a_reuses_one_candidate_and_score_artifact_per_case(self):
        class FakeArtifacts(h.RetrievalArtifacts):
            def __init__(self, root):
                chunks = [
                    {"filename": "d.md", "chunk_id": "0",
                     "text": "# D\n\nthe needle passage"},
                    {"filename": "d.md", "chunk_id": "1", "text": "other"},
                    {"filename": "d.md", "chunk_id": "2", "text": "more"},
                ]
                super().__init__(
                    chunks, h.ArtifactCache(root, enabled=False),
                    encoding=FakeEncoding())
                self.candidate_calls = 0
                self.rerank_calls = 0

            def candidates(self, query):
                self.candidate_calls += 1
                return {
                    "candidate_indices": [0, 1, 2],
                    "semantic_scores": [0.5, 0.2, 0.1],
                    "bm25_scores": [0.5, 0.2, 0.1],
                }

            def rerank_scores(self, query, candidate_indices, variant="current"):
                self.rerank_calls += 1
                self.asserted = (list(candidate_indices), variant)
                return [0.9, 0.4, 0.1]

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = FakeArtifacts(Path(tmp))
            cohort = {"rows": [{
                "case_id": "SYN-1",
                "evaluable": True,
                "knowledge_questions": ["what is the needle?"],
                "expected_passages": [
                    {"source_file": "d.md",
                     "required_passages": ["needle passage"]}
                ],
            }]}
            grid = h.run_grid_a(artifacts, cohort,
                                require_baseline_reproduction=False)
            self.assertEqual(len(grid["cells"]),
                             len(h.BUDGETS) * len(h.K_VALUES))
            self.assertEqual(artifacts.candidate_calls, 1)
            self.assertEqual(artifacts.rerank_calls, 1)
            self.assertEqual(artifacts.asserted, ([0, 1, 2], "current"))
            for cell in grid["cells"]:
                self.assertTrue(cell["reuses_baseline_candidates"])
                self.assertTrue(cell["reuses_baseline_rerank_scores"])
                self.assertEqual(cell["aggregate"]["evidence_matched"], 1)
                self.assertEqual(cell["aggregate"]["expected_passages"], 1)

    def test_metadata_ablation_keeps_candidates_constant_and_changes_scores(self):
        word_pad = " ".join(["word"] * 230)

        class FakeArtifacts(h.RetrievalArtifacts):
            def __init__(self, root):
                chunks = [
                    {"filename": "d.md", "chunk_id": "0",
                     "text": "# Guide\n\nneedle passage " + word_pad},
                    {"filename": "d.md", "chunk_id": "1",
                     "text": "filler " + word_pad},
                    {"filename": "d.md", "chunk_id": "2",
                     "text": "other " + word_pad},
                ]
                super().__init__(
                    chunks, h.ArtifactCache(root, enabled=False),
                    encoding=FakeEncoding())
                self.candidate_calls = 0
                self.score_calls = []

            def candidates(self, query):
                self.candidate_calls += 1
                return {
                    "candidate_indices": [0, 1, 2],
                    "semantic_scores": [0.5, 0.2, 0.1],
                    "bm25_scores": [0.5, 0.2, 0.1],
                }

            def rerank_scores(self, query, candidate_indices, variant="current"):
                self.score_calls.append((variant, list(candidate_indices)))
                if variant in ("title", "title+headings"):
                    return [0.9, 0.1, 0.2]
                if variant == "headings":
                    return [0.2, 0.9, 0.1]
                return [0.1, 0.9, 0.2]

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = FakeArtifacts(Path(tmp))
            cohort = {"rows": [{
                "case_id": "SYN-META",
                "evaluable": True,
                "knowledge_questions": ["needle?"],
                "expected_passages": [
                    {"source_file": "d.md",
                     "required_passages": ["needle passage"]}
                ],
            }]}
            out = h.run_metadata_ablation(artifacts, cohort, [(404, 4)])
            configs = out["configs"]
            self.assertEqual(set(configs), {
                "current_b404_k4", "title_b404_k4",
                "headings_b404_k4", "title+headings_b404_k4"})
            self.assertEqual(artifacts.candidate_calls, 4)
            self.assertEqual(sorted(v for v, _ in artifacts.score_calls),
                             sorted(h.METADATA_VARIANTS))
            self.assertTrue(all(cands == [0, 1, 2]
                                for _, cands in artifacts.score_calls))
            self.assertEqual(configs["current_b404_k4"]["per_case"][0][
                "selected_indices"], [1])
            self.assertEqual(configs["current_b404_k4"]["aggregate"][
                "evidence_matched"], 0)
            title_case = configs["title_b404_k4"]["per_case"][0]
            self.assertEqual(title_case["selected_indices"], [0])
            self.assertEqual(title_case["evidence_matched"], 1)
            self.assertEqual(configs["title_b404_k4"]["aggregate"][
                "evidence_matched"], 1)
            self.assertTrue(all(c["candidates_constant"]
                                for c in configs.values()))

    def test_pareto_frontier_uses_two_raw_dimensions_without_composite(self):
        configs = [
            {"config_id": "a", "quality": 0.90, "tokens": 100},
            {"config_id": "b", "quality": 0.90, "tokens": 120},
            {"config_id": "c", "quality": 0.95, "tokens": 150},
            {"config_id": "d", "quality": 0.95, "tokens": 180},
            {"config_id": "e", "quality": 0.92, "tokens": 130},
        ]
        frontier = h.pareto_frontier(
            configs, [("quality", "max"), ("tokens", "min")])
        self.assertEqual(set(frontier), {"a", "e", "c"})
        self.assertNotIn("b", frontier)
        self.assertNotIn("d", frontier)
        self.assertEqual(set(configs[0]), {"config_id", "quality", "tokens"})

    def test_percentiles_and_latency_summary_are_explicit(self):
        values = [40, 10, 30, 20]
        self.assertAlmostEqual(h.percentile(values, 50), 25.0)
        self.assertAlmostEqual(h.percentile(values, 95), 38.5)
        self.assertAlmostEqual(h.percentile([7.5], 95), 7.5)
        summary = h.latency_summary(values)
        self.assertEqual(summary["n"], 4)
        self.assertAlmostEqual(summary["p50"], 25.0)
        self.assertAlmostEqual(summary["p95"], 38.5)
        self.assertAlmostEqual(summary["mean"], 25.0)
        self.assertEqual((summary["min"], summary["max"]), (10.0, 40.0))
        with self.assertRaises(ValueError):
            h.percentile([], 50)


if __name__ == "__main__":
    unittest.main()
