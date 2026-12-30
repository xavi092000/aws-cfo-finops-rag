"""Chunking-independent evidence coverage for Evaluation Framework v2.

Motivation
----------
Recall measured over corpus chunk ids (as in E-012) is bound to one
chunking configuration: it changes whenever the corpus is re-chunked,
because the judgment unit is ``corpus_index``/``chunk_id``. This module
scores evidence coverage against the **original source documents**
instead: every required evidence phrase is pinned to character offsets
in its source file, and a configuration's ranked output is mapped back
to those offsets. The score then depends only on *which source text was
selected*, never on how it was partitioned (chunking independence).

Contracts
---------
* ``EvidenceManifest`` / ``EvidenceManifestEntry`` — a development-only
  manifest of evidence spans: stable ``evidence_id``, source document,
  section hierarchy (heading chain), required evidence text, character
  offsets into the source text (newlines as stored — files are CRLF),
  and the associated development case. The manifest never references
  chunk ids or corpus indices. ``split`` is fixed to development and
  ``validate_manifest_scope`` rejects any held-out or unknown case.
* ``CoverageScore`` — deterministic per-case coverage result.

Location (two tiers, deterministic)
-----------------------------------
1. exact substring match;
2. whitespace-insensitive match (all whitespace removed, position map
   retained), needed because the corpus was built from CRLF sources
   after newline normalization, so chunk text never exact-matches the
   raw file. Tier-2 matches extend the end over trailing whitespace so
   that partitions of one chunk remain contiguous after mapping.

Coverage semantics (no double counting)
---------------------------------------
* Evidence spans are deduplicated by ``(source_file, start, end)``:
  duplicate manifest entries count once.
* Chunk spans are merged into disjoint unions per document before any
  measurement: overlapping or repeated chunks cannot inflate coverage.
* A span is *covered* only when the union of selected chunk spans fully
  covers it; partially covered spans are reported separately.
* Character coverage uses the union of all evidence spans as the
  denominator and the intersection with the union of chunk spans as the
  numerator, so split evidence credited by several chunks still counts
  its characters exactly once and the ratio can never exceed 1.

This module performs no network access, imports no LLM/paid/Optuna
code, never imports the legacy runtime, and modifies no file (the
validation CLI writes only new artifacts).
"""
from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evaluation_framework.contracts import Split, StrictIntGE0, StrictIntGE1

#: Directory (relative to the repository root) holding the original
#: Markdown source documents referenced by the manifest.
SOURCE_DIR = "data/general_questions"

MANIFEST_KIND = "evidence_manifest_development"
MANIFEST_VERSION = "1.0.0"

SOURCE_BASIS = (
    "character offsets into the UTF-8 decoded source document with "
    "newlines as stored (CRLF preserved); references original document "
    "passages only — no chunk ids, no corpus indices"
)

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*\r?$", re.MULTILINE)


class LocateStatus(str, Enum):
    """How an evidence phrase was located in its source document."""
    EXACT = "exact"
    NORMALIZED = "normalized"


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------

class EvidenceManifestEntry(BaseModel):
    """One required evidence passage pinned to its source document."""
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1,
                             pattern=r"^EVID-[A-Za-z0-9-]+-\d{2}$")
    case_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section_path: list[str] = Field(min_length=1)
    required_text: str = Field(min_length=1)
    char_start: StrictIntGE0
    char_end: StrictIntGE1
    locate_status: LocateStatus
    declared_section: str | None = None

    @model_validator(mode="after")
    def _coherent(self) -> "EvidenceManifestEntry":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if any(not part.strip() for part in self.section_path):
            raise ValueError("section_path parts must be non-empty")
        return self


class EvidenceManifest(BaseModel):
    """Development-only evidence manifest (original passages, no chunks)."""
    model_config = ConfigDict(extra="forbid")

    manifest_kind: str = Field(default=MANIFEST_KIND, min_length=1)
    manifest_version: str = Field(default=MANIFEST_VERSION, min_length=1)
    split: Split = Split.DEVELOPMENT
    dataset_file: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_basis: str = Field(min_length=1)
    entries: list[EvidenceManifestEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _development_only_and_unique(self) -> "EvidenceManifest":
        if self.manifest_kind != MANIFEST_KIND:
            raise ValueError(
                f"manifest_kind must be {MANIFEST_KIND!r}")
        if self.split is not Split.DEVELOPMENT:
            raise ValueError(
                "evidence manifests are development-only; held-out "
                "evidence must never be pinned here")
        ids = [entry.evidence_id for entry in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence_id values must be unique")
        return self


class CoverageScore(BaseModel):
    """Deterministic evidence coverage for one case at one context size."""
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    k: StrictIntGE1
    selected_chunks: int = Field(ge=0)
    matched_chunks: int = Field(ge=0)
    unmatched_chunks: int = Field(ge=0)
    evidence_entries: int = Field(ge=0)
    evidence_spans: int = Field(ge=0)
    covered_spans: int = Field(ge=0)
    partial_spans: int = Field(ge=0)
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage_reason: str | None = None
    evidence_chars: int = Field(ge=0)
    covered_evidence_chars: int = Field(ge=0)
    char_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    char_coverage_reason: str | None = None

    @model_validator(mode="after")
    def _reasons(self) -> "CoverageScore":
        if self.coverage is None and not self.coverage_reason:
            raise ValueError("coverage_reason required when coverage is None")
        if self.coverage is not None and self.coverage_reason is not None:
            raise ValueError("coverage_reason must be None when computed")
        if self.char_coverage is None and not self.char_coverage_reason:
            raise ValueError(
                "char_coverage_reason required when char_coverage is None")
        if self.char_coverage is not None and \
                self.char_coverage_reason is not None:
            raise ValueError(
                "char_coverage_reason must be None when computed")
        if self.matched_chunks + self.unmatched_chunks != \
                self.selected_chunks:
            raise ValueError(
                "matched_chunks + unmatched_chunks must equal "
                "selected_chunks")
        if self.covered_spans + self.partial_spans > self.evidence_spans:
            raise ValueError("covered+partial cannot exceed evidence_spans")
        return self


# ---------------------------------------------------------------------------
# Source text and location helpers
# ---------------------------------------------------------------------------

def read_source_text(path: Path | str) -> str:
    """Read a source document with newlines as stored (CRLF preserved)."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _squish_with_map(text: str) -> tuple[str, list[int]]:
    """Remove all whitespace, keeping the original position of each
    retained character."""
    squished: list[str] = []
    index_map: list[int] = []
    for position, char in enumerate(text):
        if not char.isspace():
            squished.append(char)
            index_map.append(position)
    return "".join(squished), index_map


def locate_text(haystack: str, needle: str) -> tuple[int, int] | None:
    """Locate ``needle`` inside ``haystack`` as ``(start, end)``.

    Tier 1: exact substring. Tier 2: whitespace-insensitive match with
    position mapping; the mapped end extends over trailing whitespace so
    that adjacent partitions of one passage stay contiguous. Returns
    ``None`` when the needle cannot be located (never guessed).
    """
    if not needle or not haystack:
        return None
    position = haystack.find(needle)
    if position >= 0:
        return position, position + len(needle)

    squished_haystack, index_map = _squish_with_map(haystack)
    squished_needle, _ = _squish_with_map(needle)
    if not squished_needle:
        return None
    match = squished_haystack.find(squished_needle)
    if match < 0 or not index_map:
        return None
    start = index_map[match]
    end = index_map[match + len(squished_needle) - 1] + 1
    while end < len(haystack) and haystack[end].isspace():
        end += 1
    return start, end


# ---------------------------------------------------------------------------
# Interval utilities (union semantics: overlaps/duplicates count once)
# ---------------------------------------------------------------------------

def merge_intervals(
        intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Disjoint, sorted union of ``[start, end)`` intervals."""
    ordered = sorted((s, e) for s, e in intervals if e > s)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def covered_length(merged: Sequence[tuple[int, int]],
                   start: int, end: int) -> int:
    """Length of ``[start, end)`` covered by the merged intervals."""
    if end <= start:
        return 0
    total = 0
    for interval_start, interval_end in merged:
        if interval_end <= start:
            continue
        if interval_start >= end:
            break
        total += min(interval_end, end) - max(interval_start, start)
    return total


def intersect_length(first: Sequence[tuple[int, int]],
                     second: Sequence[tuple[int, int]]) -> int:
    """Length of the intersection of two merged interval lists."""
    total = 0
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])
        if end > start:
            total += end - start
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return total


# ---------------------------------------------------------------------------
# Section hierarchy
# ---------------------------------------------------------------------------

def parse_headings(text: str) -> list[tuple[int, int, str]]:
    """All markdown headings as ``(char_offset, level, title)``."""
    return [(match.start(), len(match.group(1)), match.group(2).strip())
            for match in _HEADING_RE.finditer(text)]


def section_path_at(headings: Sequence[tuple[int, int, str]],
                    position: int) -> list[str]:
    """Heading chain enclosing ``position`` (outermost first)."""
    stack: list[tuple[int, str]] = []
    for offset, level, title in headings:
        if offset >= position:
            break
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    return [title for _, title in stack]


# ---------------------------------------------------------------------------
# Manifest construction (deterministic)
# ---------------------------------------------------------------------------

def build_evidence_manifest(*, dataset_raw: dict[str, Any],
                            dataset_path: Path,
                            repo_root: Path) -> EvidenceManifest:
    """Pin every development knowledge-evidence phrase to its source.

    One entry per required phrase, in dataset order. Offsets are located
    in the raw source (newlines as stored). A phrase that cannot be
    located raises — offsets are never guessed.
    """
    entries: list[EvidenceManifestEntry] = []
    for case in dataset_raw.get("cases", []):
        if case.get("split") != Split.DEVELOPMENT.value:
            continue
        case_id = case["case_id"]
        sequence = 0
        for evidence in case.get("expected_evidence", []):
            if evidence.get("type") != "knowledge_corpus":
                continue
            source_file = evidence["source_file"]
            source = read_source_text(repo_root / source_file)
            headings = parse_headings(source)
            declared_section = evidence.get("section")
            for phrase in evidence.get("required_phrases", []):
                span = locate_text(source, phrase)
                if span is None:
                    raise ValueError(
                        f"{case_id}: required phrase not located in "
                        f"{source_file}: {phrase!r}")
                sequence += 1
                path = section_path_at(headings, span[0])
                if not path:
                    raise ValueError(
                        f"{case_id}: no section hierarchy for phrase at "
                        f"{span[0]} in {source_file}")
                status = (LocateStatus.EXACT
                          if source[span[0]:span[1]] == phrase
                          else LocateStatus.NORMALIZED)
                entries.append(EvidenceManifestEntry.model_validate({
                    "evidence_id": f"EVID-{case_id}-{sequence:02d}",
                    "case_id": case_id,
                    "source_file": source_file,
                    "section_path": path,
                    "required_text": phrase,
                    "char_start": span[0],
                    "char_end": span[1],
                    "locate_status": status.value,
                    "declared_section": declared_section,
                }))
    if not entries:
        raise ValueError(
            "no development knowledge evidence found in dataset")
    return EvidenceManifest.model_validate({
        "manifest_kind": MANIFEST_KIND,
        "manifest_version": MANIFEST_VERSION,
        "split": Split.DEVELOPMENT.value,
        "dataset_file": str(dataset_path.relative_to(repo_root)
                            ).replace("\\", "/"),
        "dataset_sha256": sha256_file(dataset_path),
        "source_basis": SOURCE_BASIS,
        "entries": [entry.model_dump(mode="json") for entry in entries],
    })


def validate_manifest_scope(manifest: EvidenceManifest,
                            *, dataset_raw: dict[str, Any]) -> list[str]:
    """Errors when the manifest references held-out or unknown cases."""
    splits = {case["case_id"]: case.get("split")
              for case in dataset_raw.get("cases", [])}
    errors: list[str] = []
    for entry in manifest.entries:
        split = splits.get(entry.case_id)
        if split is None:
            errors.append(
                f"{entry.evidence_id}: unknown case {entry.case_id}")
        elif split != Split.DEVELOPMENT.value:
            errors.append(
                f"{entry.evidence_id}: non-development case "
                f"{entry.case_id} (split={split})")
    return errors


# ---------------------------------------------------------------------------
# Coverage scoring
# ---------------------------------------------------------------------------

def _resolve_source_file(filename: str,
                         source_texts: dict[str, str]) -> str | None:
    """Match a chunk's filename against the loaded source keys."""
    if filename in source_texts:
        return filename
    matches = sorted(key for key in source_texts
                     if Path(key).name == filename)
    return matches[0] if len(matches) == 1 else None


def score_case_coverage(*, case_id: str, k: int,
                        ranked_chunks: Sequence[dict[str, Any]],
                        entries: Sequence[EvidenceManifestEntry],
                        source_texts: dict[str, str]) -> CoverageScore:
    """Evidence coverage for one case over the top-``k`` chunks.

    ``ranked_chunks`` is any configuration's ordered output (dicts with
    ``filename`` and ``text``); the score depends only on the source
    spans the selected chunks map to, so different chunkings of the
    same selected text score identically. Unmatched chunks (unknown
    source or unlocatable text) are counted and never credited.
    """
    case_entries = [entry for entry in entries
                    if entry.case_id == case_id]
    distinct_spans = sorted({
        (entry.source_file, entry.char_start, entry.char_end)
        for entry in case_entries})

    selected = list(ranked_chunks[:k])
    matched = 0
    unmatched = 0
    chunk_spans: dict[str, list[tuple[int, int]]] = {}
    for chunk in selected:
        filename = str(chunk.get("filename") or chunk.get("source_file")
                       or "")
        text = str(chunk.get("text") or "")
        source_file = _resolve_source_file(filename, source_texts)
        if source_file is None or not text:
            unmatched += 1
            continue
        span = locate_text(source_texts[source_file], text)
        if span is None:
            unmatched += 1
            continue
        matched += 1
        chunk_spans.setdefault(source_file, []).append(span)
    merged_chunks = {source_file: merge_intervals(spans)
                     for source_file, spans in chunk_spans.items()}

    evidence_by_file: dict[str, list[tuple[int, int]]] = {}
    for source_file, start, end in distinct_spans:
        evidence_by_file.setdefault(source_file, []).append((start, end))
    merged_evidence = {source_file: merge_intervals(spans)
                       for source_file, spans in evidence_by_file.items()}

    covered_spans = 0
    partial_spans = 0
    for source_file, start, end in distinct_spans:
        covered = covered_length(merged_chunks.get(source_file, []),
                                 start, end)
        length = end - start
        if covered >= length:
            covered_spans += 1
        elif covered > 0:
            partial_spans += 1

    evidence_chars = sum(end - start
                         for spans in merged_evidence.values()
                         for start, end in spans)
    covered_evidence_chars = sum(
        intersect_length(spans,
                         merged_chunks.get(source_file, []))
        for source_file, spans in merged_evidence.items())

    if distinct_spans:
        coverage: float | None = covered_spans / len(distinct_spans)
        coverage_reason: str | None = None
    else:
        coverage = None
        coverage_reason = ("no evidence spans recorded for case "
                           f"{case_id} in manifest")
    if evidence_chars:
        char_coverage: float | None = covered_evidence_chars / evidence_chars
        char_reason: str | None = None
    else:
        char_coverage = None
        char_reason = ("no evidence characters recorded for case "
                       f"{case_id} in manifest")

    return CoverageScore.model_validate({
        "case_id": case_id,
        "k": k,
        "selected_chunks": len(selected),
        "matched_chunks": matched,
        "unmatched_chunks": unmatched,
        "evidence_entries": len(case_entries),
        "evidence_spans": len(distinct_spans),
        "covered_spans": covered_spans,
        "partial_spans": partial_spans,
        "coverage": coverage,
        "coverage_reason": coverage_reason,
        "evidence_chars": evidence_chars,
        "covered_evidence_chars": covered_evidence_chars,
        "char_coverage": char_coverage,
        "char_coverage_reason": char_reason,
    })


def aggregate_coverage(scores: Sequence[CoverageScore]) -> dict[str, Any]:
    """Mean coverage over the cases with computed values."""
    computed = [score for score in scores if score.coverage is not None]
    char_computed = [score for score in scores
                     if score.char_coverage is not None]
    return {
        "cases": len(scores),
        "cases_scored": len(computed),
        "coverage_mean": (sum(score.coverage for score in computed)
                          / len(computed)) if computed else None,
        "char_coverage_mean": (
            sum(score.char_coverage for score in char_computed)
            / len(char_computed)) if char_computed else None,
        "evidence_spans_total": sum(score.evidence_spans
                                    for score in scores),
        "covered_spans_total": sum(score.covered_spans
                                   for score in scores),
        "evidence_chars_total": sum(score.evidence_chars
                                    for score in scores),
        "covered_evidence_chars_total": sum(
            score.covered_evidence_chars for score in scores),
        "unmatched_chunks_total": sum(score.unmatched_chunks
                                      for score in scores),
    }
