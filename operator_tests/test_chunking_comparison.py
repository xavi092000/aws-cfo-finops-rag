"""E-014 offline chunking comparison tests (TDD red phase).

Compares three corpus configurations on the four development retrieval
cases with retrieval models/parameters unchanged:

* **A** — the existing 65-chunk baseline (identity with
  ``data/chunks_general_questions.json``);
* **B** — Markdown header-based chunking that preserves every
  substantive section, including sections below 200 characters;
* **C** — B enriched with document title and section hierarchy, where
  the added metadata is kept in a separate field, excluded from the
  evidence score view, and never credited as evidence.

Covered:

* builders are deterministic, A is byte-identical to the frozen corpus,
  B matches an independently written section splitter and is a strict
  superset of A, C == B + separate metadata;
* section paths agree with the E-013 framework heading hierarchy;
* source content coverage (non-whitespace substantive characters) with
  omitted sections exactly equal to A's ``MIN_CHARS_PER_CHUNK`` drop;
  B/C cover 100 %;
* evidence recall at k=3/4 via the E-013 scorer: rows recompute from
  the artifact, config A matches the E-013 results exactly, framework
  cross-check (config A only) matches span coverage, A's rerank orders
  reproduce E-012's recorded orders;
* comparable per-case token budgets (= A's formatted-context tokens at
  k): selection respects the budget, A is an exact anchor, budgets are
  monotone, rows recompute;
* context tokens (A rows match E-012), per-config retrieval latency,
  token size distributions, embedding truncation risk statistics
  (consistency with the recorded model-token counts);
* frozen artifacts preserved, no held-out ids, import hygiene, source
  scan, builders write nothing.

No file is modified by these tests; artifact and results are produced
by ``evaluations/chunking_comparison.py`` (retrieve phase in the model
environment, report phase offline).
"""
import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

from build_finops_rag_corpus import (
    INPUT_FILES,
    MAX_CHARS_PER_CHUNK,
    MIN_CHARS_PER_CHUNK,
    clean_text,
    split_by_headers,
    split_large_section,
)
from evaluation_framework.evidence_coverage import (
    EvidenceManifest,
    locate_text,
    parse_headings,
    read_source_text,
    score_case_coverage,
    section_path_at,
    validate_manifest_scope,
)
from evaluations.chunking_comparison import (
    CONFIGS,
    build_config_a,
    build_config_b,
    build_config_c,
    build_configs,
    chunk_list_sha256,
    score_view,
    section_paths_for,
    select_within_budget,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
CORPUS_PATH = REPO_ROOT / "data" / "chunks_general_questions.json"
MANIFEST_PATH = (REPO_ROOT / "evaluations"
                 / "evidence_manifest_development.json")
ARTIFACT_PATH = (REPO_ROOT / "evaluations" / "experiments"
                 / "chunking_comparison" / "artifact.json")
RESULTS_PATH = (REPO_ROOT / "evaluations" / "experiments"
                / "chunking_comparison" / "results.json")
E012_RESULTS = (REPO_ROOT / "evaluations" / "experiments"
                / "retrieval_context_k" / "results.json")
E012_ARTIFACT = (REPO_ROOT / "evaluations" / "experiments"
                 / "retrieval_context_k" / "artifact.json")
E013_RESULTS = (REPO_ROOT / "evaluations" / "experiments"
                / "evidence_coverage" / "results.json")

TARGET_IDS = ["DEV-R01", "DEV-R02", "DEV-H01", "DEV-H02"]
KS = [3, 4]

DATASET_SHA256 = ("48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc4"
                  "36e88723c9")
CORPUS_SHA256 = ("2fdf1a7f924c872df923041869d8c71456d3ffb28a8aaa4dc4fc2d9"
                 "efc3b214c")

#: sha256 prefixes of the 18 source documents (pre-work audit).
SOURCE_SHA_PREFIXES = {
    "01_finops_principles.md": "4d5eae7d3549f535",
    "02_finops_scopes.md": "73f1f8a17ad2a5ab",
    "03_finops_personas.md": "13ca8ddfc51f5ce9",
    "04_finops_domains_capabilities.md": "1819a35f82c8ca24",
    "05_finops_kpis_glossary.md": "1b73bda429145456",
    "06_aws_cost_allocation_policy.md": "e2af6c4710173271",
    "10_budget_forecast_unit_economics.md": "7a8187624499bd1d",
    "11_cfo_finops_best_practices.md": "2e0886e54dfc5449",
    "12_finops_governance_operating_model.md": "6f3c5b5a655caf55",
    "13_finops_cfo_faq.md": "e58ad8c138a993fd",
    "14_finops_kpi_decision_tree.md": "bc6d028d83cc67e0",
    "15_showback_chargeback_policy.md": "177437b8c590c5ac",
    "16_commitment_management_strategy.md": "f9f502d421033aa2",
    "17_finops_cfo_response_patterns.md": "6565c0c1763c7000",
    "18_finops_maturity_roadmap.md": "984f12415d9206f9",
    "24_finops_agent_response_policy.md": "36f7d4938eacecde",
    "25_finops_monthly_business_review.md": "36a7775d65c0d2ee",
    "26_finops_general_best_practices_master.md": "253cef3261a654f0",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def naive_sections(path):
    """Independent re-implementation of the A pipeline's section split
    (clean_text + header split), written here on purpose so the B
    builder is checked against something other than itself."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        raw = handle.read()
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    sections, current = [], []
    for line in text.split("\n"):
        if line.startswith("#") and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [section for section in sections if section.strip()]


def rerank_orders(artifact, config=None):
    """config -> case_id -> ranked corpus indices (from stage results)."""
    orders = {}
    for raw in artifact["stage_results"]:
        if raw["stage"] != "reranking":
            continue
        name = raw.get("params", {}).get("chunking_config")
        if config is not None and name != config:
            continue
        ranked = sorted(raw["items"], key=lambda item: item["rank"])
        orders.setdefault(name, {})[raw["case_id"]] = [
            int(item["doc_id"]) for item in ranked]
    return orders


def load_source_texts():
    return {
        f"data/general_questions/{name}": read_source_text(
            REPO_ROOT / "data" / "general_questions" / name)
        for name in INPUT_FILES
    }


class ConfigBuilderTests(unittest.TestCase):
    """A identity, B preservation, C metadata separation."""

    @classmethod
    def setUpClass(cls):
        cls.corpus = load_json(CORPUS_PATH)
        cls.configs = build_configs(CORPUS_PATH)
        cls.a = cls.configs["A"]
        cls.b = cls.configs["B"]
        cls.c = cls.configs["C"]

    def test_config_a_is_the_existing_corpus(self):
        self.assertEqual(self.a, self.corpus)
        self.assertEqual(len(self.a), 65)

    def test_config_b_matches_independent_section_split(self):
        total_naive = 0
        for name in INPUT_FILES:
            sections = naive_sections(
                REPO_ROOT / "data" / "general_questions" / name)
            total_naive += len(sections)
            # this corpus has no section above the 1200-char pack limit,
            # so B must equal the naive header split exactly
            self.assertLessEqual(
                max(len(s) for s in sections), MAX_CHARS_PER_CHUNK, name)
            b_texts = [chunk["text"] for chunk in self.b
                       if chunk["filename"] == name]
            self.assertEqual(b_texts, sections, name)
        self.assertEqual(len(self.b), total_naive)
        self.assertGreater(len(self.b), len(self.a))

    def test_config_b_preserves_every_section_a_drops(self):
        a_texts = [chunk["text"] for chunk in self.a]
        b_texts = [chunk["text"] for chunk in self.b]
        for text in a_texts:
            self.assertIn(text, b_texts)
        small = [section for name in INPUT_FILES
                 for section in naive_sections(
                     REPO_ROOT / "data" / "general_questions" / name)
                 if len(section) < MIN_CHARS_PER_CHUNK]
        self.assertTrue(small)
        for section in small:
            self.assertIn(section, b_texts)

    def test_config_c_is_b_plus_separate_metadata(self):
        self.assertEqual(len(self.c), len(self.b))
        for b_chunk, c_chunk in zip(self.b, self.c):
            self.assertEqual(b_chunk["filename"], c_chunk["filename"])
            self.assertEqual(b_chunk["chunk_id"], c_chunk["chunk_id"])
            self.assertEqual(c_chunk["source_text"], b_chunk["text"])
            self.assertEqual(
                c_chunk["text"],
                c_chunk["metadata"] + "\n\n" + c_chunk["source_text"])
            self.assertTrue(c_chunk["metadata"].startswith("Document: "))
        # A and B carry no metadata at all
        for chunk in self.a + self.b:
            self.assertNotIn("metadata", chunk)
            self.assertNotIn("source_text", chunk)

    def test_builders_are_deterministic_and_match_artifacts(self):
        again = build_configs(CORPUS_PATH)
        results = load_json(RESULTS_PATH)
        artifact = load_json(ARTIFACT_PATH)
        for name in CONFIGS:
            digest = chunk_list_sha256(self.configs[name])
            self.assertEqual(digest, chunk_list_sha256(again[name]), name)
            self.assertEqual(
                digest, results["configs"][name]["chunk_list_sha256"], name)
            self.assertEqual(
                digest, artifact["chunking"][name]["chunk_list_sha256"], name)
            self.assertEqual(len(self.configs[name]),
                             results["configs"][name]["chunk_count"], name)
            self.assertEqual(len(self.configs[name]),
                             artifact["chunking"][name]["chunk_count"], name)

    def test_chunk_ids_restart_per_file(self):
        for name in CONFIGS:
            by_file = {}
            for chunk in self.configs[name]:
                by_file.setdefault(chunk["filename"], []).append(
                    chunk["chunk_id"])
            self.assertTrue(by_file)
            for filename, ids in by_file.items():
                self.assertEqual(
                    ids, [str(i) for i in range(1, len(ids) + 1)],
                    (name, filename))

    def test_section_paths_match_framework_heading_hierarchy(self):
        for name in INPUT_FILES:
            cleaned = clean_text(
                (REPO_ROOT / "data" / "general_questions" / name).read_text(
                    encoding="utf-8"))
            sections = split_by_headers(cleaned)
            paths = section_paths_for(cleaned)
            self.assertEqual(len(paths), len(sections), name)
            headings = parse_headings(cleaned)
            for section, path in zip(sections, paths):
                offset = cleaned.index(section)
                # section_path_at is position-based: evaluating one
                # char into the heading includes the heading itself
                self.assertEqual(section_path_at(headings, offset + 1),
                                 path, (name, section.split("\n")[0]))


class MetadataSeparationTests(unittest.TestCase):
    """Added metadata is separate from source spans and never credited."""

    @classmethod
    def setUpClass(cls):
        cls.configs = build_configs(CORPUS_PATH)
        cls.manifest = EvidenceManifest.model_validate(load_json(MANIFEST_PATH))
        cls.sources = load_source_texts()

    def test_score_view_strips_metadata(self):
        for b_chunk, c_chunk in zip(self.configs["B"], self.configs["C"]):
            self.assertEqual(score_view(c_chunk), b_chunk["text"])
            self.assertNotIn(c_chunk["metadata"], score_view(c_chunk))

    def test_metadata_containing_evidence_phrase_is_not_credited(self):
        dataset = load_json(DATASET_PATH)
        all_entries = [entry for entry in self.manifest.entries
                       if entry.case_id == "DEV-R01"]
        self.assertTrue(all_entries)
        entries = [all_entries[0]]
        phrase = entries[0].required_text
        # control: passing the phrase as chunk text IS credited
        direct = score_case_coverage(
            case_id="DEV-R01", k=1,
            ranked_chunks=[{"filename": entries[0].source_file,
                            "text": phrase}],
            entries=entries, source_texts=self.sources)
        self.assertEqual(direct.coverage, 1.0)
        # the adapter's view of a metadata-only chunk excludes the phrase
        crafted = {"filename": entries[0].source_file,
                   "metadata": phrase, "source_text": "body without evidence"}
        view = score_view(crafted)
        self.assertNotIn(phrase, view)
        via_adapter = score_case_coverage(
            case_id="DEV-R01", k=1,
            ranked_chunks=[{"filename": entries[0].source_file,
                            "text": view}],
            entries=entries, source_texts=self.sources)
        self.assertEqual(via_adapter.coverage, 0.0)
        self.assertEqual(via_adapter.unmatched_chunks, 1)

    def test_metadata_only_chunk_is_unmatched(self):
        entries = [entry for entry in self.manifest.entries
                   if entry.case_id == "DEV-R01"]
        chunk = {"filename": entries[0].source_file,
                 "metadata": "Document: X | Section: Y", "source_text": ""}
        self.assertEqual(score_view(chunk), "")
        score = score_case_coverage(
            case_id="DEV-R01", k=1,
            ranked_chunks=[{"filename": entries[0].source_file,
                            "text": score_view(chunk)}],
            entries=entries, source_texts=self.sources)
        self.assertEqual(score.unmatched_chunks, 1)
        self.assertEqual(score.coverage, 0.0)


class SourceCoverageTests(unittest.TestCase):
    """Source content coverage and omitted sections per configuration."""

    @classmethod
    def setUpClass(cls):
        cls.results = load_json(RESULTS_PATH)

    def test_a_omissions_exactly_equal_the_min_size_drop(self):
        expected = set()
        for name in INPUT_FILES:
            cleaned = clean_text(
                (REPO_ROOT / "data" / "general_questions" / name).read_text(
                    encoding="utf-8"))
            raw = read_source_text(
                REPO_ROOT / "data" / "general_questions" / name)
            for section in split_by_headers(cleaned):
                for piece in split_large_section(section,
                                                 MAX_CHARS_PER_CHUNK):
                    piece = piece.strip()
                    if piece and len(piece) < MIN_CHARS_PER_CHUNK:
                        span = locate_text(raw, piece)
                        self.assertIsNotNone(span, (name, piece[:40]))
                        expected.add(
                            (f"data/general_questions/{name}", span[0]))
        self.assertTrue(expected)
        omitted = self.results["configs"]["A"]["source_coverage"][
            "omitted_sections"]
        got = {(row["file"], row["raw_start"]) for row in omitted}
        self.assertEqual(got, expected)

    def test_b_and_c_cover_all_substantive_content(self):
        for name in ("B", "C"):
            coverage = self.results["configs"][name]["source_coverage"]
            self.assertEqual(coverage["overall"]["coverage"], 1.0, name)
            self.assertEqual(coverage["omitted_sections"], [], name)
            for row in coverage["files"]:
                self.assertEqual(row["coverage"], 1.0, (name, row["file"]))
        a_coverage = self.results["configs"]["A"]["source_coverage"]
        self.assertLess(a_coverage["overall"]["coverage"], 1.0)
        self.assertTrue(a_coverage["omitted_sections"])

    def test_coverage_denominator_counts_non_whitespace(self):
        for name in CONFIGS:
            coverage = self.results["configs"][name]["source_coverage"]
            for row in coverage["files"]:
                raw = read_source_text(REPO_ROOT / row["file"])
                self.assertEqual(
                    row["total_chars"],
                    sum(1 for char in raw if not char.isspace()),
                    (name, row["file"]))
            self.assertEqual(
                coverage["overall"]["total_chars"],
                sum(row["total_chars"] for row in coverage["files"]), name)

    def test_every_scored_chunk_locates_in_its_source(self):
        for row in self.results["evidence_recall"]:
            self.assertEqual(row["unmatched_chunks"], 0,
                             (row["config"], row["case_id"], row["k"]))


class EvidenceRecallTests(unittest.TestCase):
    """Evidence recall at k=3/4 via the E-013 scorer, per config."""

    @classmethod
    def setUpClass(cls):
        cls.results = load_json(RESULTS_PATH)
        cls.artifact = load_json(ARTIFACT_PATH)
        cls.configs = build_configs(CORPUS_PATH)
        cls.manifest = EvidenceManifest.model_validate(load_json(MANIFEST_PATH))
        cls.sources = load_source_texts()
        cls.orders = rerank_orders(cls.artifact)
        cls.score_chunks = {
            name: [{"filename": chunk["filename"],
                    "text": score_view(chunk)} for chunk in chunks]
            for name, chunks in cls.configs.items()}

    def test_row_scope(self):
        rows = self.results["evidence_recall"]
        self.assertEqual(len(rows), len(CONFIGS) * len(TARGET_IDS) * len(KS))
        self.assertEqual({row["config"] for row in rows}, set(CONFIGS))
        self.assertEqual({row["case_id"] for row in rows}, set(TARGET_IDS))
        self.assertEqual({row["k"] for row in rows}, set(KS))
        for row in rows:
            self.assertIsNotNone(row["coverage"], row)
            self.assertIsNotNone(row["char_coverage"], row)

    def test_config_a_matches_e013_results(self):
        e013 = load_json(E013_RESULTS)
        reference = {(score["case_id"], score["k"]): score
                     for score in e013["scores"] if score["k"] in KS}
        for row in self.results["evidence_recall"]:
            if row["config"] != "A":
                continue
            ref = reference[(row["case_id"], row["k"])]
            for field in ("coverage", "char_coverage", "evidence_spans",
                          "covered_spans", "evidence_chars",
                          "covered_evidence_chars"):
                self.assertEqual(row[field], ref[field],
                                 (row["case_id"], row["k"], field))

    def test_rows_recompute_from_artifact_and_builders(self):
        for row in self.results["evidence_recall"]:
            name, case_id, k = (row["config"], row["case_id"], row["k"])
            order = self.orders[name][case_id][:k]
            ranked = [self.score_chunks[name][index] for index in order]
            score = score_case_coverage(
                case_id=case_id, k=k, ranked_chunks=ranked,
                entries=self.manifest.entries, source_texts=self.sources)
            for field in ("coverage", "char_coverage", "evidence_spans",
                          "covered_spans", "partial_spans", "evidence_chars",
                          "covered_evidence_chars", "selected_chunks",
                          "unmatched_chunks"):
                self.assertEqual(row[field], getattr(score, field),
                                 (name, case_id, k, field))

    def test_coverage_is_monotone_in_k(self):
        grouped = {}
        for row in self.results["evidence_recall"]:
            grouped.setdefault((row["config"], row["case_id"]), []).append(row)
        for key, rows in grouped.items():
            rows = sorted(rows, key=lambda row: row["k"])
            self.assertLessEqual(rows[0]["coverage"], rows[1]["coverage"], key)

    def test_framework_cross_check_matches_config_a(self):
        cross_check = self.results["framework_cross_check"]
        self.assertEqual(cross_check["valid_for"], "A")
        self.assertEqual(cross_check["not_applicable_for"], ["B", "C"])
        for k in KS:
            per_case = cross_check["runs"][str(k)]["per_case"]
            self.assertEqual(set(per_case), set(TARGET_IDS))
            for case_id, recall in per_case.items():
                row = next(row for row in self.results["evidence_recall"]
                           if row["config"] == "A"
                           and row["case_id"] == case_id and row["k"] == k)
                self.assertEqual(recall, row["coverage"], (case_id, k))

    def test_config_a_rerank_orders_reproduce_e012(self):
        e012 = load_json(E012_ARTIFACT)
        e012_orders = {
            result["case_id"]: [int(item["doc_id"]) for item in
                                sorted(result["items"],
                                       key=lambda item: item["rank"])]
            for result in e012["stage_results"]
            if result["stage"] == "reranking"}
        self.assertEqual(self.orders["A"], e012_orders)


class BudgetTests(unittest.TestCase):
    """Evidence recall under comparable per-case context token budgets."""

    @classmethod
    def setUpClass(cls):
        cls.results = load_json(RESULTS_PATH)
        cls.artifact = load_json(ARTIFACT_PATH)
        cls.configs = build_configs(CORPUS_PATH)
        cls.manifest = EvidenceManifest.model_validate(load_json(MANIFEST_PATH))
        cls.sources = load_source_texts()
        cls.orders = rerank_orders(cls.artifact)
        cls.score_chunks = {
            name: [{"filename": chunk["filename"],
                    "text": score_view(chunk)} for chunk in chunks]
            for name, chunks in cls.configs.items()}
        cls.context_lookup = {
            (row["config"], row["case_id"], row["k"]): row["context_tokens"]
            for row in cls.results["context_tokens"]}

    def test_budget_row_scope_and_budget_source(self):
        rows = self.results["budget_recall"]
        self.assertEqual(len(rows), len(CONFIGS) * len(TARGET_IDS) * len(KS))
        for row in rows:
            self.assertIn(row["config"], CONFIGS)
            self.assertIn(row["case_id"], TARGET_IDS)
            self.assertIn(row["budget_k"], KS)
            # budget == config A's formatted-context tokens at that k
            self.assertEqual(
                row["budget_tokens"],
                self.context_lookup[("A", row["case_id"], row["budget_k"])],
                (row["config"], row["case_id"], row["budget_k"]))

    def test_config_a_is_an_exact_anchor(self):
        for row in self.results["budget_recall"]:
            if row["config"] != "A":
                continue
            self.assertEqual(row["effective_k"], row["budget_k"],
                             (row["case_id"], row["budget_k"]))
            self.assertEqual(row["selected_context_tokens"],
                             row["budget_tokens"])
            recall_row = next(
                r for r in self.results["evidence_recall"]
                if r["config"] == "A" and r["case_id"] == row["case_id"]
                and r["k"] == row["budget_k"])
            self.assertEqual(row["coverage"], recall_row["coverage"])
            self.assertEqual(row["char_coverage"], recall_row["char_coverage"])

    def test_budgets_are_respected_and_monotone(self):
        grouped = {}
        for row in self.results["budget_recall"]:
            self.assertLessEqual(row["selected_context_tokens"],
                                 row["budget_tokens"], row)
            self.assertGreaterEqual(row["effective_k"], 0, row)
            grouped.setdefault((row["config"], row["case_id"]), []).append(row)
        for key, rows in grouped.items():
            rows = sorted(rows, key=lambda row: row["budget_k"])
            self.assertLessEqual(rows[0]["effective_k"], rows[1]["effective_k"],
                                 key)
            self.assertLessEqual(rows[0]["coverage"], rows[1]["coverage"], key)

    def test_budget_rows_recompute(self):
        for row in self.results["budget_recall"]:
            name, case_id = row["config"], row["case_id"]
            order = self.orders[name][case_id]
            effective, tokens = select_within_budget(
                self.configs[name], order, row["budget_tokens"])
            self.assertEqual(effective, row["effective_k"],
                             (name, case_id, row["budget_k"]))
            self.assertEqual(tokens, row["selected_context_tokens"],
                             (name, case_id, row["budget_k"]))
            ranked = [self.score_chunks[name][index]
                      for index in order[:effective]]
            score = score_case_coverage(
                case_id=case_id, k=max(effective, 1),
                ranked_chunks=ranked, entries=self.manifest.entries,
                source_texts=self.sources)
            self.assertEqual(row["coverage"], score.coverage,
                             (name, case_id, row["budget_k"]))
            self.assertEqual(row["char_coverage"], score.char_coverage,
                             (name, case_id, row["budget_k"]))


class ContextLatencyTruncationTests(unittest.TestCase):
    """Context tokens, retrieval latency, truncation risk statistics."""

    @classmethod
    def setUpClass(cls):
        cls.results = load_json(RESULTS_PATH)
        cls.artifact = load_json(ARTIFACT_PATH)

    def test_context_tokens_recorded_and_match_e012_for_a(self):
        rows = self.results["context_tokens"]
        self.assertEqual(len(rows), len(CONFIGS) * len(TARGET_IDS) * len(KS))
        e012 = load_json(E012_RESULTS)
        reference = {
            (run["k"], per_case["case_id"]): per_case["context_tokens"]
            for run in e012["runs"] for per_case in run["per_case"]}
        for row in rows:
            self.assertIsInstance(row["context_tokens"], int)
            self.assertGreater(row["context_tokens"], 0, row)
            if row["config"] == "A":
                self.assertEqual(
                    row["context_tokens"],
                    reference[(row["k"], row["case_id"])],
                    (row["case_id"], row["k"]))

    def test_latency_recorded_for_every_config_stage(self):
        latency = self.results["latency_ms"]
        self.assertEqual(set(latency), set(CONFIGS))
        for name in CONFIGS:
            entry = latency[name]
            self.assertEqual(set(entry["per_stage_mean"]),
                             {"bm25", "semantic", "reranking"}, name)
            for value in entry["per_stage_mean"].values():
                self.assertGreater(value, 0.0, (name, value))
            self.assertEqual(set(entry["per_case_total"]), set(TARGET_IDS))
            self.assertGreater(entry["total"], 0.0, name)

    def test_truncation_statistics_are_consistent(self):
        stats = self.artifact["model_stats"]
        self.assertGreater(stats["embedding_max_seq_length"], 0)
        self.assertGreater(stats["reranker_max_seq_length"], 0)
        max_query = max(stats["query_model_tokens"].values())
        for name in CONFIGS:
            counts = stats["chunk_model_token_counts"][name]
            truncation = self.results["configs"][name]["truncation"]
            self.assertEqual(len(counts),
                             self.results["configs"][name]["chunk_count"])
            self.assertEqual(truncation["model_token_max"], max(counts))
            over = [index for index, tokens in enumerate(counts)
                    if tokens > stats["embedding_max_seq_length"]]
            self.assertEqual(len(truncation["chunks_over_limit"]), len(over))
            for row in truncation["chunks_over_limit"]:
                self.assertGreater(
                    row["tokens"], stats["embedding_max_seq_length"], row)
                self.assertEqual(counts[row["index"]], row["tokens"])
            expected_risk = sum(
                1 for tokens in counts
                if max_query + tokens > stats["reranker_max_seq_length"])
            self.assertEqual(truncation["rerank_pair_risk_chunks"],
                             expected_risk, name)
        # C's metadata can only add model tokens relative to B
        b_counts = stats["chunk_model_token_counts"]["B"]
        c_counts = stats["chunk_model_token_counts"]["C"]
        self.assertEqual(len(b_counts), len(c_counts))
        self.assertTrue(all(c >= b for b, c in zip(b_counts, c_counts)))
        self.assertGreater(sum(c_counts), sum(b_counts))

    def test_token_distributions_are_sane(self):
        for name in CONFIGS:
            distribution = self.results["configs"][name]["token_distribution"]
            self.assertTrue(distribution["available"], name)
            self.assertEqual(distribution["count"],
                             self.results["configs"][name]["chunk_count"])
            self.assertLessEqual(distribution["min"], distribution["median"],
                                 name)
            self.assertLessEqual(distribution["median"], distribution["max"],
                                 name)
            self.assertLessEqual(distribution["min"], distribution["mean"],
                                 name)
            self.assertLessEqual(distribution["mean"], distribution["max"],
                                 name)
            self.assertGreaterEqual(distribution["total"],
                                    distribution["max"], name)


class PreservationAndHygieneTests(unittest.TestCase):
    """Frozen artifacts, scope, import and source hygiene."""

    @classmethod
    def setUpClass(cls):
        cls.results_raw = RESULTS_PATH.read_text(encoding="utf-8")
        cls.artifact_raw = ARTIFACT_PATH.read_text(encoding="utf-8")
        cls.results = json.loads(cls.results_raw)
        cls.artifact = json.loads(cls.artifact_raw)

    def test_frozen_hashes_are_preserved(self):
        self.assertEqual(sha256(DATASET_PATH), DATASET_SHA256)
        self.assertEqual(sha256(CORPUS_PATH), CORPUS_SHA256)
        for name, prefix in SOURCE_SHA_PREFIXES.items():
            digest = sha256(REPO_ROOT / "data" / "general_questions" / name)
            self.assertTrue(digest.startswith(prefix), name)
        self.assertEqual(
            self.results["dataset_sha256"], DATASET_SHA256)
        self.assertEqual(self.results["corpus_sha256"], CORPUS_SHA256)
        self.assertEqual(len(self.results["source_documents"]), 18)

    def test_manifest_scope_is_clean(self):
        dataset = load_json(DATASET_PATH)
        manifest = EvidenceManifest.model_validate(load_json(MANIFEST_PATH))
        self.assertEqual(validate_manifest_scope(manifest,
                                                 dataset_raw=dataset), [])

    def test_no_held_out_in_outputs(self):
        self.assertNotIn("HELD-", self.results_raw)
        self.assertNotIn("HELD-", self.artifact_raw)
        self.assertEqual(self.results["split"], "development")
        self.assertEqual(self.results["case_ids"], TARGET_IDS)

    def test_builders_write_nothing_and_leave_frozen_files_alone(self):
        before_corpus = sha256(CORPUS_PATH)
        before_dataset = sha256(DATASET_PATH)
        build_configs(CORPUS_PATH)
        self.assertEqual(sha256(CORPUS_PATH), before_corpus)
        self.assertEqual(sha256(DATASET_PATH), before_dataset)

    def test_import_pulls_no_model_or_paid_stack(self):
        code = (
            "import sys\n"
            "import evaluations.chunking_comparison\n"
            "banned = ['openai', 'sentence_transformers', 'transformers',\n"
            "          'optuna', 'boto3', 'requests', 'anthropic', 'torch']\n"
            "found = [n for n in banned if n in sys.modules]\n"
            "sys.exit(1 if found else 0)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0,
                         completed.stdout + completed.stderr)

    def test_module_source_has_no_network_paid_or_legacy_imports(self):
        source = (REPO_ROOT / "evaluations"
                  / "chunking_comparison.py").read_text(encoding="utf-8")
        for banned in ("import openai", "from openai", "import requests",
                       "boto3", "sentence_transformers", "import optuna",
                       "from optuna", "urllib.request", "http.client",
                       "socket.", "cfo_finops_athena_rag_final",
                       "operator_runtime"):
            self.assertNotIn(banned, source, banned)

    def test_notes_document_the_key_limits(self):
        notes = " ".join(self.results["notes"])
        self.assertIn("partial", notes)
        self.assertIn("corpus_index", notes)
        self.assertIn("metadata", notes)
        self.assertIn("non-whitespace", notes)


if __name__ == "__main__":
    unittest.main()
