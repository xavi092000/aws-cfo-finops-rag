"""Chunking-independent evidence coverage tests (TDD red phase).

Covers Evaluation Framework v2's new ``evidence_coverage`` capability:

* development-only evidence manifest referencing original document
  passages (character offsets), never chunk ids or corpus indices;
* stable evidence ids, section hierarchy, declared-section cross-check,
  deterministic rebuild;
* two-tier source location (exact, then whitespace-insensitive) because
  source documents are CRLF while corpus chunks carry LF-cleaned text;
* deterministic coverage scoring that handles split evidence, overlapping
  chunks and duplicate evidence without double counting;
* partition invariance: the metric depends only on the selected source
  text union, not on how it is partitioned into chunks (chunking-
  configuration independence) — demonstrated on the real 65-chunk corpus;
* validation against DEV-R01, DEV-R02, DEV-H01, DEV-H02 using the
  existing corpus and the recorded E-012 retrieval orders;
* comparison fields against E-012 recall recorded in results.json;
* frozen artifacts preserved (dataset v1.1.0, corpus, source documents);
* no held-out ids anywhere, no legacy/paid/network imports.

No file is modified by these tests; the manifest and results files are
produced by ``evaluations/evidence_coverage_validation.py``.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation_framework.evidence_coverage import (
    EvidenceManifest,
    EvidenceManifestEntry,
    LocateStatus,
    aggregate_coverage,
    build_evidence_manifest,
    covered_length,
    locate_text,
    merge_intervals,
    parse_headings,
    read_source_text,
    score_case_coverage,
    section_path_at,
    validate_manifest_scope,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
CORPUS_PATH = REPO_ROOT / "data" / "chunks_general_questions.json"
MANIFEST_PATH = (REPO_ROOT / "evaluations"
                 / "evidence_manifest_development.json")
E012_RESULTS = (REPO_ROOT / "evaluations" / "experiments"
                / "retrieval_context_k" / "results.json")
E012_ARTIFACT = (REPO_ROOT / "evaluations" / "experiments"
                 / "retrieval_context_k" / "artifact.json")
RESULTS_PATH = (REPO_ROOT / "evaluations" / "experiments"
                / "evidence_coverage" / "results.json")

TARGET_IDS = ["DEV-R01", "DEV-R02", "DEV-H01", "DEV-H02"]
K_VALUES = [3, 4, 5, 6]

# Frozen hashes (must not change during this work).
DATASET_SHA256 = ("48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc4"
                  "36e88723c9")
CORPUS_SHA256 = ("2fdf1a7f924c872df923041869d8c71456d3ffb28a8aaa4dc4fc2d9"
                 "efc3b214c")

# Expected E-012 recall (for comparison assertions).
E012_RECALL = {
    3: {"DEV-R01": 0.5, "DEV-R02": 1.0, "DEV-H01": 0.0, "DEV-H02": 1.0},
    4: {"DEV-R01": 1.0, "DEV-R02": 1.0, "DEV-H01": 0.0, "DEV-H02": 1.0},
    5: {"DEV-R01": 1.0, "DEV-R02": 1.0, "DEV-H01": 0.0, "DEV-H02": 1.0},
    6: {"DEV-R01": 1.0, "DEV-R02": 1.0, "DEV-H01": 0.0, "DEV-H02": 1.0},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_entry(evidence_id="EVID-DEV-R01-01", case_id="DEV-R01",
               source_file="data/general_questions/synthetic.md",
               section_path=("Synthetic Doc", "Section"),
               required_text="alpha beta", char_start=0, char_end=10,
               locate_status="exact", declared_section="Section"):
    return {
        "evidence_id": evidence_id, "case_id": case_id,
        "source_file": source_file, "section_path": list(section_path),
        "required_text": required_text, "char_start": char_start,
        "char_end": char_end, "locate_status": locate_status,
        "declared_section": declared_section,
    }


def make_manifest(entries):
    return EvidenceManifest.model_validate({
        "manifest_kind": "evidence_manifest_development",
        "manifest_version": "1.0.0",
        "split": "development",
        "dataset_file": "evaluations/golden_dataset_v1_1.json",
        "dataset_sha256": "0" * 64,
        "source_basis": "synthetic test manifest",
        "entries": entries,
    })


class ManifestFileTests(unittest.TestCase):
    """The generated manifest on disk."""

    @classmethod
    def setUpClass(cls):
        cls.raw = MANIFEST_PATH.read_text(encoding="utf-8")
        cls.manifest = EvidenceManifest.model_validate(
            json.loads(cls.raw))

    def test_manifest_exists_parses_and_is_development_only(self):
        self.assertEqual(self.manifest.manifest_kind,
                         "evidence_manifest_development")
        self.assertEqual(self.manifest.split.value, "development")
        self.assertEqual(self.manifest.dataset_sha256, DATASET_SHA256)
        self.assertEqual(self.manifest.dataset_file,
                         "evaluations/golden_dataset_v1_1.json")

    def test_manifest_contains_no_held_out_or_chunk_references(self):
        self.assertNotIn("HELD-", self.raw)
        self.assertNotIn("chunk_id", self.raw)
        self.assertNotIn("corpus_index", self.raw)
        dataset = load_json(DATASET_PATH)
        splits = {c["case_id"]: c["split"] for c in dataset["cases"]}
        for entry in self.manifest.entries:
            self.assertEqual(splits[entry.case_id], "development",
                             entry.evidence_id)

    def test_manifest_covers_the_four_target_cases(self):
        present = {e.case_id for e in self.manifest.entries}
        for case_id in TARGET_IDS:
            self.assertIn(case_id, present)

    def test_every_entry_locates_in_its_source_document(self):
        cache = {}
        for entry in self.manifest.entries:
            if entry.source_file not in cache:
                cache[entry.source_file] = read_source_text(
                    REPO_ROOT / entry.source_file)
            source = cache[entry.source_file]
            span = source[entry.char_start:entry.char_end]
            if entry.locate_status is LocateStatus.EXACT:
                self.assertEqual(span, entry.required_text,
                                 entry.evidence_id)
            else:
                squished_span = "".join(span.split())
                squished_text = "".join(entry.required_text.split())
                self.assertEqual(squished_span, squished_text,
                                 entry.evidence_id)
            # dataset section labels are heading prefixes without the
            # document's numbering/quotes: substring containment
            self.assertTrue(
                any(entry.declared_section in part
                    for part in entry.section_path),
                f"{entry.evidence_id}: {entry.declared_section!r} not in "
                f"{entry.section_path}")
            self.assertGreater(entry.char_end, entry.char_start)
            self.assertTrue(entry.section_path)

    def test_evidence_ids_are_unique_and_stable(self):
        ids = [e.evidence_id for e in self.manifest.entries]
        self.assertEqual(len(ids), len(set(ids)))
        dataset = load_json(DATASET_PATH)
        rebuilt = build_evidence_manifest(
            dataset_raw=dataset, dataset_path=DATASET_PATH,
            repo_root=REPO_ROOT)
        self.assertEqual(
            [(e.evidence_id, e.char_start, e.char_end)
             for e in rebuilt.entries],
            [(e.evidence_id, e.char_start, e.char_end)
             for e in self.manifest.entries])
        self.assertEqual(len(self.manifest.entries), 24)

    def test_manifest_scope_validation_reports_no_errors(self):
        dataset = load_json(DATASET_PATH)
        self.assertEqual(
            validate_manifest_scope(self.manifest, dataset_raw=dataset), [])

    def test_frozen_artifacts_are_preserved(self):
        self.assertEqual(sha256(DATASET_PATH), DATASET_SHA256)
        self.assertEqual(sha256(CORPUS_PATH), CORPUS_SHA256)


class ScopeValidationTests(unittest.TestCase):
    def test_held_out_case_in_manifest_is_reported(self):
        dataset = load_json(DATASET_PATH)
        bad = EvidenceManifest.model_validate({
            **make_manifest([make_entry()]).model_dump(mode="json"),
            "entries": [make_entry(case_id="HELD-R01")],
        })
        errors = validate_manifest_scope(bad, dataset_raw=dataset)
        self.assertTrue(errors)
        self.assertTrue(any("HELD-R01" in e for e in errors))

    def test_unknown_case_is_reported(self):
        dataset = load_json(DATASET_PATH)
        bad = EvidenceManifest.model_validate({
            **make_manifest([make_entry()]).model_dump(mode="json"),
            "entries": [make_entry(case_id="DEV-Z99")],
        })
        errors = validate_manifest_scope(bad, dataset_raw=dataset)
        self.assertTrue(any("DEV-Z99" in e for e in errors))

    def test_contract_rejects_non_development_split(self):
        with self.assertRaises(Exception):
            EvidenceManifest.model_validate({
                "manifest_kind": "evidence_manifest_development",
                "split": "held_out",
                "dataset_file": "x", "dataset_sha256": "0" * 64,
                "source_basis": "x",
                "entries": [make_entry()],
            })

    def test_contract_rejects_inverted_offsets(self):
        with self.assertRaises(Exception):
            EvidenceManifestEntry.model_validate(
                make_entry(char_start=10, char_end=10))


class LocatorTests(unittest.TestCase):
    def test_exact_location(self):
        source = "alpha beta gamma"
        self.assertEqual(locate_text(source, "beta gamma"), (6, 16))

    def test_normalized_location_across_crlf(self):
        source = "line one\r\nline two\r\nline three"
        found = locate_text(source, "line one\nline two")
        self.assertIsNotNone(found)
        start, end = found
        squished_source = "".join(source.split())
        squished_needle = "".join("line one\nline two".split())
        self.assertEqual(
            "".join(source[start:end].split()), squished_needle)
        self.assertIn(squished_needle, squished_source)

    def test_missing_text_returns_none(self):
        self.assertIsNone(locate_text("abc", "zzz"))

    def test_empty_needle_returns_none(self):
        self.assertIsNone(locate_text("abc", ""))

    def test_normalized_location_never_spans_non_whitespace_gap(self):
        # two occurrences: first one must be returned deterministically
        source = "dup here\r\nand dup here"
        start, end = locate_text(source, "dup here")
        self.assertEqual((start, end), (0, 8))


class IntervalTests(unittest.TestCase):
    def test_merge_overlapping_and_duplicate_intervals(self):
        merged = merge_intervals([(5, 10), (0, 6), (5, 10), (20, 25)])
        self.assertEqual(merged, [(0, 10), (20, 25)])

    def test_covered_length_partial_and_full(self):
        merged = [(0, 10), (20, 30)]
        # [5,25) intersects [0,10) by 5 and [20,30) by 5
        self.assertEqual(covered_length(merged, 5, 25), 10)
        self.assertEqual(covered_length(merged, 0, 10), 10)
        self.assertEqual(covered_length(merged, 11, 19), 0)


class SyntheticCoverageTests(unittest.TestCase):
    """Split evidence, overlaps, duplicates, truncation, unmatched."""

    SOURCE = ("# Synthetic Doc\n## Section\n"
              "Evidence text that is quite long and spans two chunks ok.\n"
              "Tail content follows here for partial coverage tests.\n")
    FILE = "data/general_questions/synthetic.md"

    def setUp(self):
        self.source = self.SOURCE
        evidence = "Evidence text that is quite long and spans two chunks ok."
        start = self.source.index(evidence)
        self.span = (start, start + len(evidence))
        self.entry = EvidenceManifestEntry.model_validate(make_entry(
            required_text=evidence, char_start=self.span[0],
            char_end=self.span[1]))
        self.entries = [self.entry]
        self.sources = {self.FILE: self.source}

    def score(self, chunks, k, entries=None):
        return score_case_coverage(
            case_id="DEV-R01", k=k, ranked_chunks=chunks,
            entries=entries if entries is not None else self.entries,
            source_texts=self.sources)

    def test_split_evidence_across_two_chunks_counts_once(self):
        start, end = self.span
        mid = start + (end - start) // 2
        chunks = [
            {"filename": "synthetic.md", "text": self.source[start:mid]},
            {"filename": "synthetic.md", "text": self.source[mid:end]},
        ]
        score = self.score(chunks, k=2)
        self.assertEqual(score.evidence_spans, 1)
        self.assertEqual(score.covered_spans, 1)
        self.assertEqual(score.coverage, 1.0)
        # no double counting: covered chars cannot exceed the span
        self.assertEqual(score.evidence_chars, end - start)
        self.assertEqual(score.covered_evidence_chars, end - start)
        self.assertEqual(score.char_coverage, 1.0)

    def test_overlapping_chunks_are_not_double_counted(self):
        start, end = self.span
        first = start + 8
        second = first + 8  # overlap of 8 chars inside the evidence
        chunks = [
            {"filename": "synthetic.md", "text": self.source[start:first]},
            {"filename": "synthetic.md",
             "text": self.source[first - 8:end]},
            {"filename": "synthetic.md", "text": self.source[second:end]},
        ]
        score = self.score(chunks, k=3)
        self.assertEqual(score.char_coverage, 1.0)
        self.assertEqual(score.covered_evidence_chars, end - start)

    def test_duplicate_evidence_entries_are_deduplicated(self):
        duplicate = EvidenceManifestEntry.model_validate({
            **self.entry.model_dump(mode="json"),
            "evidence_id": "EVID-DEV-R01-02",
        })
        start, end = self.span
        chunk = {"filename": "synthetic.md", "text": self.source}
        score = self.score([chunk], k=1,
                           entries=[self.entry, duplicate])
        self.assertEqual(score.evidence_entries, 2)
        self.assertEqual(score.evidence_spans, 1)
        self.assertEqual(score.coverage, 1.0)

    def test_partial_coverage_reports_span_and_char_granularity(self):
        start, _ = self.span
        half = start + 10
        chunks = [{"filename": "synthetic.md",
                   "text": self.source[start:half]}]
        score = self.score(chunks, k=1)
        self.assertEqual(score.covered_spans, 0)
        self.assertEqual(score.partial_spans, 1)
        self.assertEqual(score.coverage, 0.0)
        self.assertAlmostEqual(score.char_coverage,
                               10 / (self.span[1] - self.span[0]))

    def test_top_k_truncation_changes_the_score(self):
        start, end = self.span
        filler = {"filename": "synthetic.md", "text": "Tail content"}
        evidence_chunk = {"filename": "synthetic.md",
                          "text": self.source[start:end]}
        self.assertEqual(self.score([filler, evidence_chunk], k=1).coverage,
                         0.0)
        self.assertEqual(self.score([filler, evidence_chunk], k=2).coverage,
                         1.0)

    def test_unlocatable_chunk_is_counted_and_not_credited(self):
        chunks = [{"filename": "synthetic.md", "text": "not in any source"}]
        score = self.score(chunks, k=1)
        self.assertEqual(score.selected_chunks, 1)
        self.assertEqual(score.matched_chunks, 0)
        self.assertEqual(score.unmatched_chunks, 1)
        self.assertEqual(score.coverage, 0.0)

    def test_unknown_source_file_is_counted_unmatched(self):
        chunks = [{"filename": "missing.md", "text": "whatever"}]
        score = self.score(chunks, k=1)
        self.assertEqual(score.unmatched_chunks, 1)
        self.assertEqual(score.coverage, 0.0)

    def test_rank_reordering_does_not_change_the_score(self):
        start, end = self.span
        a = {"filename": "synthetic.md", "text": self.source[start:end]}
        b = {"filename": "synthetic.md", "text": "Tail content"}
        s1 = self.score([a, b], k=2)
        s2 = self.score([b, a], k=2)
        self.assertEqual(s1.coverage, s2.coverage)
        self.assertEqual(s1.covered_evidence_chars,
                         s2.covered_evidence_chars)

    def test_case_without_evidence_is_unavailable_with_reason(self):
        score = score_case_coverage(
            case_id="DEV-Z99", k=3,
            ranked_chunks=[{"filename": "synthetic.md",
                            "text": self.source}],
            entries=[], source_texts=self.sources)
        self.assertIsNone(score.coverage)
        self.assertTrue(score.coverage_reason)
        self.assertIsNone(score.char_coverage)
        self.assertTrue(score.char_coverage_reason)

    def test_aggregate_spans_cases(self):
        start, end = self.span
        chunk = {"filename": "synthetic.md", "text": self.source[start:end]}
        other = {"filename": "synthetic.md", "text": "Tail content"}
        scores = [self.score([chunk], k=1),
                  self.score([other], k=1)]
        agg = aggregate_coverage(scores)
        self.assertEqual(agg["cases"], 2)
        self.assertAlmostEqual(agg["coverage_mean"], 0.5)


class HeadingsTests(unittest.TestCase):
    def test_section_path_uses_heading_hierarchy(self):
        text = ("# Top\nbody\n## Alpha\na\n### Beta\nb\n## Gamma\ng\n")
        headings = parse_headings(text)
        pos = text.index("b\n")
        path = section_path_at(headings, pos)
        self.assertEqual(path, ["Top", "Alpha", "Beta"])
        pos_gamma = text.index("g\n")
        self.assertEqual(section_path_at(headings, pos_gamma),
                         ["Top", "Gamma"])

    def test_position_before_any_heading_has_empty_path(self):
        headings = parse_headings("# Only\n")
        self.assertEqual(section_path_at(headings, 0), [])


class PartitionInvarianceTests(unittest.TestCase):
    """Chunking-configuration independence on the real corpus."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_json(DATASET_PATH)
        cls.manifest = EvidenceManifest.model_validate(
            load_json(MANIFEST_PATH))
        cls.corpus = load_json(CORPUS_PATH)
        cls.sources = {}
        for entry in cls.manifest.entries:
            if entry.source_file not in cls.sources:
                cls.sources[entry.source_file] = read_source_text(
                    REPO_ROOT / entry.source_file)
        artifact = load_json(E012_ARTIFACT)
        cls.reranked = {}
        for result in artifact["stage_results"]:
            if result["stage"] == "reranking":
                ids = [int(item["doc_id"]) for item in
                       sorted(result["items"], key=lambda i: i["rank"])]
                cls.reranked[result["case_id"]] = ids

    def ranked_chunks(self, case_id):
        return [self.corpus[i] for i in self.reranked[case_id]]

    def entries_for(self, case_id):
        return [e for e in self.manifest.entries if e.case_id == case_id]

    def test_splitting_every_chunk_in_half_preserves_scores(self):
        for case_id in TARGET_IDS:
            ranked = self.ranked_chunks(case_id)
            entries = self.entries_for(case_id)
            base = score_case_coverage(
                case_id=case_id, k=len(ranked), ranked_chunks=ranked,
                entries=entries, source_texts=self.sources)
            split_chunks = []
            for chunk in ranked:
                text = chunk["text"]
                mid = len(text) // 2
                split_chunks.append(
                    {"filename": chunk["filename"], "text": text[:mid]})
                split_chunks.append(
                    {"filename": chunk["filename"], "text": text[mid:]})
            refined = score_case_coverage(
                case_id=case_id, k=len(split_chunks),
                ranked_chunks=split_chunks, entries=entries,
                source_texts=self.sources)
            self.assertEqual(base.coverage, refined.coverage, case_id)
            self.assertEqual(base.covered_evidence_chars,
                             refined.covered_evidence_chars, case_id)
            self.assertEqual(base.evidence_chars, refined.evidence_chars,
                             case_id)

    def test_overlap_extension_never_exceeds_one(self):
        for case_id in TARGET_IDS:
            ranked = self.ranked_chunks(case_id)
            entries = self.entries_for(case_id)
            overlapped = []
            for chunk in ranked:
                overlapped.append(chunk)
                overlapped.append(chunk)  # exact duplicate = maximal overlap
            score = score_case_coverage(
                case_id=case_id, k=len(overlapped),
                ranked_chunks=overlapped, entries=entries,
                source_texts=self.sources)
            self.assertLessEqual(score.coverage, 1.0)
            self.assertLessEqual(score.char_coverage, 1.0)
            self.assertEqual(score.char_coverage,
                             score.covered_evidence_chars
                             / score.evidence_chars)


class CorpusValidationTests(unittest.TestCase):
    """Requirement 5: validate the four cases against the existing corpus."""

    @classmethod
    def setUpClass(cls):
        cls.results = load_json(RESULTS_PATH)

    def test_results_cover_four_cases_and_four_k_values(self):
        self.assertEqual(self.results["case_ids"], TARGET_IDS)
        self.assertEqual(self.results["k_values"], K_VALUES)
        scores = self.results["scores"]
        self.assertEqual(len(scores), len(TARGET_IDS) * len(K_VALUES))
        for score in scores:
            self.assertIn(score["case_id"], TARGET_IDS)
            self.assertIn(score["k"], K_VALUES)

    def test_coverage_is_monotone_non_decreasing_in_k(self):
        by_case = {}
        for score in self.results["scores"]:
            by_case.setdefault(score["case_id"], []).append(score)
        for case_id, rows in by_case.items():
            rows = sorted(rows, key=lambda r: r["k"])
            values = [r["coverage"] for r in rows]
            for earlier, later in zip(values, values[1:]):
                self.assertLessEqual(earlier, later, case_id)

    def test_expected_coverage_values_on_existing_corpus(self):
        lookup = {(s["case_id"], s["k"]): s
                  for s in self.results["scores"]}
        for k in K_VALUES:
            # R01: second evidence entry enters at k=4 (4+4 phrases)
            self.assertEqual(lookup[("DEV-R01", k)]["coverage"],
                             E012_RECALL[k]["DEV-R01"])
            self.assertEqual(lookup[("DEV-R02", k)]["coverage"], 1.0)
            self.assertEqual(lookup[("DEV-H01", k)]["coverage"], 0.0)
            self.assertEqual(lookup[("DEV-H02", k)]["coverage"], 1.0)

    def test_all_selected_chunks_locate_in_sources(self):
        for score in self.results["scores"]:
            self.assertEqual(score["unmatched_chunks"], 0,
                             (score["case_id"], score["k"]))

    def test_comparison_against_e012_is_recorded(self):
        comparison = self.results["comparison"]
        self.assertEqual(len(comparison), len(TARGET_IDS) * len(K_VALUES))
        for row in comparison:
            expected = E012_RECALL[row["k"]][row["case_id"]]
            self.assertEqual(row["e012_recall"], expected)
            self.assertIn(row["classification"],
                          ("equal", "coverage_higher", "coverage_lower"))
            self.assertAlmostEqual(row["delta"],
                                   row["coverage"] - row["e012_recall"],
                                   places=9)
        self.assertTrue(all(r["classification"] == "equal"
                            for r in comparison),
                        "expected numeric agreement with E-012 recall on "
                        "this corpus: "
                        + str([r for r in comparison
                               if r["classification"] != "equal"]))

    def test_aggregate_matches_e012_means(self):
        aggregate = self.results["aggregate"]
        for k in K_VALUES:
            row = aggregate[str(k)] if str(k) in aggregate else aggregate[k]
            expected = sum(E012_RECALL[k].values()) / 4
            self.assertAlmostEqual(row["coverage_mean"], expected, places=9)
            self.assertAlmostEqual(row["e012_recall_mean"], expected,
                                   places=9)

    def test_results_record_hashes_and_no_held_out(self):
        raw = RESULTS_PATH.read_text(encoding="utf-8")
        self.assertNotIn("HELD-", raw)
        self.assertEqual(self.results["dataset_sha256"], DATASET_SHA256)
        self.assertEqual(self.results["corpus_sha256"], CORPUS_SHA256)
        loaded = {doc["file"]
                  for doc in self.results["source_documents"]}
        manifest = load_json(MANIFEST_PATH)
        manifest_files = {e["source_file"] for e in manifest["entries"]}
        target_files = {"data/general_questions/06_aws_cost_allocation_policy.md",
                        "data/general_questions/12_finops_governance_operating_model.md",
                        "data/general_questions/11_cfo_finops_best_practices.md",
                        "data/general_questions/15_showback_chargeback_policy.md"}
        self.assertTrue(manifest_files <= loaded, loaded)
        self.assertTrue(target_files <= loaded, loaded)
        for doc in self.results["source_documents"]:
            self.assertRegex(doc["sha256"], r"^[0-9a-f]{64}$")


class HygieneTests(unittest.TestCase):
    def test_module_import_pulls_no_llm_or_paid_stack(self):
        code = (
            "import sys\n"
            "import evaluation_framework.evidence_coverage\n"
            "banned = ['openai', 'sentence_transformers', 'transformers',\n"
            "          'optuna', 'boto3', 'requests', 'anthropic']\n"
            "found = [n for n in banned if n in sys.modules]\n"
            "sys.exit(1 if found else 0)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0,
                         completed.stdout + completed.stderr)

    def test_sources_contain_no_network_or_paid_calls(self):
        for rel in ("evaluation_framework/evidence_coverage.py",
                    "evaluations/evidence_coverage_validation.py"):
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for banned in ("import openai", "from openai", "import requests",
                           "boto3", "sentence_transformers", "import optuna",
                           "from optuna", "urllib.request", "http.client",
                           "socket."):
                self.assertNotIn(banned, source, rel)

    def test_no_legacy_runtime_import(self):
        for rel in ("evaluation_framework/evidence_coverage.py",
                    "evaluations/evidence_coverage_validation.py"):
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("cfo_finops_athena_rag_final", source, rel)
            self.assertNotIn("operator_runtime", source, rel)


if __name__ == "__main__":
    unittest.main()
