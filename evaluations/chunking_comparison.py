"""E-014 offline chunking comparison (configurations A / B / C).

Compares three corpus configurations on the four development retrieval
cases (DEV-R01, DEV-R02, DEV-H01, DEV-H02) with the retrieval models
and parameters **unchanged** (BM25 top-5, semantic top-5, semantic-first
rank union, cross-encoder rerank — the legacy configuration
reimplemented in ``evaluations.retrieval_experiment``, never imported
from the legacy pipeline):

* **A** — the existing 65-chunk baseline, byte-identical to
  ``data/chunks_general_questions.json`` (header split, greedy pack at
  1200 chars, sections below 200 chars dropped);
* **B** — Markdown header-based chunking that preserves every
  substantive section, **including sections below 200 characters**;
* **C** — B enriched with document title and section hierarchy. The
  added metadata lives in a separate ``metadata`` field; the evidence
  scorer only ever sees ``score_view()`` (the original source body),
  so **metadata is never credited as evidence**.

Evidence recall uses the E-013 chunking-independent span scorer
(``evaluation_framework.evidence_coverage.score_case_coverage``), the
only measure that is comparable across configurations: the dataset's
``corpus_index`` judgments are bound to configuration A's corpus, so
framework recall is cross-checked for A only.

Two phases (offline, no network, models from the local cache):

* ``retrieve`` — run the unchanged retrieval stages per configuration
  and case, record stage results, telemetry, chunk-list hashes and
  model-token statistics (embedding/reranker tokenizer vs max sequence
  length, for truncation risk). Requires ``sentence-transformers``
  (e.g. ``..\\.venv-finops``); models are imported lazily.
* ``report`` — rebuild the configurations deterministically (hash
  checked against the artifact), then report per configuration: chunk
  count, token size distribution, source content coverage with omitted
  sections, evidence recall at k=3/4 per case, evidence recall under
  comparable per-case token budgets (= A's formatted-context tokens at
  k), context tokens, retrieval latency and embedding truncation
  risks; plus the framework recall cross-check for A.

Preserved untouched: Golden Dataset v1.1.0, the 65-chunk corpus file,
all 18 source documents. Configurations B and C exist only in memory
during this experiment; no file outside the two new artifacts is
written. No held-out access, no paid API, no AWS, no Optuna, no
dependency installation, no legacy runtime change, no commit/push.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from build_finops_rag_corpus import (
    INPUT_FILES,
    MAX_CHARS_PER_CHUNK,
    MIN_CHARS_PER_CHUNK,
    clean_text,
    split_by_headers,
    split_large_section,
)
from evaluation_framework.contracts import (
    ExperimentConfig,
    GoldenDataset,
    ObjectiveMetric,
    ParameterConfiguration,
    RetrievalResult,
    RetrievalStage,
    RetrievalTuningParameters,
    Split,
    StageTelemetry,
)
from evaluation_framework.evidence_coverage import (
    EvidenceManifest,
    locate_text,
    merge_intervals,
    parse_headings,
    read_source_text,
    score_case_coverage,
    section_path_at,
    sha256_file,
    validate_manifest_scope,
)
from evaluation_framework.experiment import run_experiment
from evaluations.retrieval_experiment import (
    BM25_TOP_K,
    EMBEDDING_MODEL,
    FINAL_CONTEXT_KS,
    RERANKER_MODEL,
    SEMANTIC_TOP_K,
    TOKEN_ENCODING,
    build_bm25,
    build_context,
    count_context_tokens,
    lexical_search,
    load_chunks,
    load_retrieval_engines,
    merge_candidates,
    rerank_results,
    select_target_cases,
    semantic_search,
    stage_result,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "data" / "general_questions"
DEFAULT_DATASET = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
DEFAULT_CHUNKS = REPO_ROOT / "data" / "chunks_general_questions.json"
DEFAULT_MANIFEST = (REPO_ROOT / "evaluations"
                    / "evidence_manifest_development.json")
DEFAULT_OUTPUT_DIR = (REPO_ROOT / "evaluations" / "experiments"
                      / "chunking_comparison")

#: Compared corpus configurations (fixed order).
CONFIGS = ("A", "B", "C")

CONFIG_LABELS = {
    "A": ("existing 65-chunk baseline: header split, greedy paragraph "
          "pack <=1200 chars, sections below 200 chars dropped "
          "(build_finops_rag_corpus.py)"),
    "B": ("markdown header-based chunking: every substantive section "
          "preserved, including sections below 200 characters "
          "(no min-size drop)"),
    "C": ("B enriched with document title and section hierarchy; the "
          "added metadata is kept in a separate field and excluded "
          "from evidence scoring"),
}

#: Context sizes reported for evidence recall and token budgets.
K_VALUES = (3, 4)

ARTIFACT_KIND = "chunking_comparison"

NOTES = [
    ("relevance judgments are partial: evidence recall (E-013 span "
     "coverage over original document passages) is a lower bound"),
    ("the dataset's corpus_index judgments are bound to configuration "
     "A's corpus: framework recall is cross-checked for A only; "
     "configurations B and C carry config-local indices, so "
     "chunking-independent span coverage is the comparable measure"),
    ("configuration C keeps its added metadata (document title and "
     "section hierarchy) in a separate field that is excluded from "
     "the score view: metadata is never credited as evidence"),
    ("source content coverage counts non-whitespace substantive "
     "characters; CRLF and blank-line normalization is whitespace, "
     "not content"),
    ("retrieval configuration unchanged across A/B/C: BM25 top-5, "
     "semantic top-5, semantic-first rank union, cross-encoder "
     "rerank; only the corpus configuration varies"),
    ("latency is steady-state (models warmed up once before timing); "
     "the semantic stage encodes the whole configuration corpus per "
     "case, exactly as the legacy configuration does"),
    ("token budgets are per case: budget_k is configuration A's "
     "formatted-context token count at k (tiktoken cl100k_base); "
     "each configuration selects the longest reranked prefix whose "
     "formatted context fits the budget"),
    ("embedding truncation risk is measured with the embedding "
     "model's own tokenizer against its max sequence length; longer "
     "chunks are embedded prefix-only"),
    ("configurations B and C exist only for this experiment: the "
     "production corpus file and the golden dataset are unchanged"),
]


# ---------------------------------------------------------------------------
# Configuration builders (deterministic, in-memory, write nothing)
# ---------------------------------------------------------------------------

def build_config_a(chunks_path: Path | str = DEFAULT_CHUNKS) -> list[dict]:
    """Configuration A: the existing corpus, byte-identical (identity)."""
    return load_chunks(chunks_path)


def build_config_b() -> list[dict]:
    """Configuration B: header-based chunks keeping every substantive
    section — the A pipeline without the ``MIN_CHARS_PER_CHUNK`` drop.
    """
    chunks: list[dict] = []
    for name in INPUT_FILES:
        cleaned = clean_text((SOURCE_DIR / name).read_text(encoding="utf-8"))
        counter = 0
        for section in split_by_headers(cleaned):
            for piece in split_large_section(section, MAX_CHARS_PER_CHUNK):
                piece = piece.strip()
                if not piece:
                    continue
                counter += 1
                chunks.append({"filename": name,
                               "chunk_id": str(counter),
                               "text": piece})
    return chunks


def section_paths_for(cleaned_text: str) -> list[list[str]]:
    """Heading chain enclosing each section (aligned with
    ``split_by_headers``; outermost first, like E-013's section_path)."""
    stack: list[tuple[int, str]] = []
    paths: list[list[str]] = []
    for section in split_by_headers(cleaned_text):
        first_line = section.split("\n", 1)[0]
        match = re.match(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", first_line)
        if match:
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        paths.append([title for _, title in stack])
    return paths


def build_config_c() -> list[dict]:
    """Configuration C: B plus document title and section hierarchy.

    The metadata is stored in its own field and prepended to ``text``
    (the retrieval string); ``source_text`` keeps the original section
    body so the evidence scorer never sees the added metadata.
    """
    chunks: list[dict] = []
    for name in INPUT_FILES:
        cleaned = clean_text((SOURCE_DIR / name).read_text(encoding="utf-8"))
        sections = split_by_headers(cleaned)
        paths = section_paths_for(cleaned)
        counter = 0
        for section, path in zip(sections, paths):
            section_path = path or [Path(name).stem]
            for piece in split_large_section(section, MAX_CHARS_PER_CHUNK):
                piece = piece.strip()
                if not piece:
                    continue
                counter += 1
                metadata = f"Document: {section_path[0]}"
                if len(section_path) > 1:
                    metadata += " | Section: " + " > ".join(section_path[1:])
                chunks.append({
                    "filename": name,
                    "chunk_id": str(counter),
                    "metadata": metadata,
                    "source_text": piece,
                    "text": f"{metadata}\n\n{piece}",
                })
    return chunks


def build_configs(chunks_path: Path | str = DEFAULT_CHUNKS) -> dict:
    """All three configurations in fixed order (deterministic)."""
    return {"A": build_config_a(chunks_path),
            "B": build_config_b(),
            "C": build_config_c()}


def chunk_list_sha256(chunks: Sequence[dict]) -> str:
    """Canonical hash of a configuration's chunk list."""
    payload = json.dumps(chunks, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def score_view(chunk: dict) -> str:
    """The original source body of a chunk — metadata excluded.

    This is the only text the E-013 evidence scorer ever sees, which is
    what keeps configuration C's added metadata from being credited as
    evidence (metadata is derived context, not an original source span
    selected by retrieval).
    """
    if "source_text" in chunk:
        return str(chunk.get("source_text") or "")
    return str(chunk.get("text") or "")


# ---------------------------------------------------------------------------
# Source content coverage (substantive = non-whitespace characters)
# ---------------------------------------------------------------------------

def squish_with_map(text: str) -> tuple[str, list[int]]:
    """Remove all whitespace, keeping each retained char's position."""
    squished: list[str] = []
    index_map: list[int] = []
    for position, char in enumerate(text):
        if not char.isspace():
            squished.append(char)
            index_map.append(position)
    return "".join(squished), index_map


def _resolve_source_file(filename: str, source_texts: dict) -> str | None:
    if filename in source_texts:
        return filename
    matches = sorted(key for key in source_texts
                     if Path(key).name == filename)
    return matches[0] if len(matches) == 1 else None


def source_content_coverage(chunks: Sequence[dict],
                            source_texts: dict) -> dict:
    """Coverage of each source document's substantive content.

    Every chunk's score view (original body) is mapped back to source
    offsets with the E-013 two-tier locator; coverage is measured in
    whitespace-free space so CRLF/blank-line normalization never counts
    as content. Uncovered runs are attributed to their enclosing
    heading chain (the omitted sections).
    """
    spans_by_file: dict[str, list[tuple[int, int]]] = {}
    unlocated = 0
    for chunk in chunks:
        source_file = _resolve_source_file(str(chunk.get("filename") or ""),
                                           source_texts)
        text = score_view(chunk)
        if source_file is None or not text:
            unlocated += 1
            continue
        span = locate_text(source_texts[source_file], text)
        if span is None:
            unlocated += 1
            continue
        source = source_texts[source_file]
        squished_prefix = sum(1 for char in source[:span[0]]
                              if not char.isspace())
        squished_span = sum(1 for char in source[span[0]:span[1]]
                            if not char.isspace())
        if squished_span:
            spans_by_file.setdefault(source_file, []).append(
                (squished_prefix, squished_prefix + squished_span))

    files: list[dict] = []
    omitted: list[dict] = []
    for source_file in sorted(source_texts):
        source = source_texts[source_file]
        squished, index_map = squish_with_map(source)
        total = len(squished)
        merged = merge_intervals(spans_by_file.get(source_file, []))
        covered = sum(end - start for start, end in merged)
        gaps: list[tuple[int, int]] = []
        cursor = 0
        for start, end in merged:
            if start > cursor:
                gaps.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < total:
            gaps.append((cursor, total))
        headings = parse_headings(source)
        for gap_start, gap_end in gaps:
            raw_start = index_map[gap_start]
            raw_end = index_map[gap_end - 1] + 1
            # attribute the gap to every section it touches: adjacent
            # dropped sections must be reported individually, not as
            # one merged gap
            section_starts = [offset for offset, _, _ in headings
                              if raw_start <= offset < raw_end]
            rows: list[tuple[int, int, list[str] | None]] = []
            if not section_starts or section_starts[0] > raw_start:
                pre_end = (section_starts[0] if section_starts
                           else raw_end)
                rows.append((raw_start, min(pre_end, raw_end), []))
            for position, start in enumerate(section_starts):
                next_start = (section_starts[position + 1]
                              if position + 1 < len(section_starts)
                              else len(source))
                rows.append((start, min(next_start, raw_end), None))
            for start, end, fixed_path in rows:
                if end <= start:
                    continue
                uncovered = sum(1 for char in source[start:end]
                                if not char.isspace())
                if not uncovered:
                    continue
                omitted.append({
                    "file": source_file,
                    "section_path": (fixed_path if fixed_path is not None
                                     else section_path_at(headings,
                                                          start + 1)),
                    "uncovered_chars": uncovered,
                    "raw_start": start,
                    "raw_end": end,
                })
        files.append({
            "file": source_file,
            "covered_chars": covered,
            "total_chars": total,
            "coverage": (covered / total) if total else 1.0,
        })
    overall_chars = sum(row["total_chars"] for row in files)
    overall_covered = sum(row["covered_chars"] for row in files)
    return {
        "files": files,
        "overall": {
            "covered_chars": overall_covered,
            "total_chars": overall_chars,
            "coverage": (overall_covered / overall_chars
                         if overall_chars else 1.0),
        },
        "omitted_sections": omitted,
        "unlocated_chunks": unlocated,
    }


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def token_distribution(texts: Sequence[str],
                       encoding_name: str | None = TOKEN_ENCODING) -> dict:
    """Token size distribution of a configuration's retrieval texts."""
    counts: list[int] = []
    for text in texts:
        count = count_context_tokens(text, encoding_name=encoding_name)
        if count is None:
            return {"available": False, "count": len(texts)}
        counts.append(count)
    if not counts:
        return {"available": False, "count": 0}
    ordered = sorted(counts)
    return {
        "available": True,
        "count": len(ordered),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": round(sum(ordered) / len(ordered), 3),
        "p90": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "max": ordered[-1],
        "total": sum(ordered),
    }


def select_within_budget(chunks: Sequence[dict],
                         ordered_indices: Sequence[int],
                         budget_tokens: int,
                         encoding_name: str | None = TOKEN_ENCODING
                         ) -> tuple[int, int]:
    """Longest reranked prefix whose formatted context fits the budget.

    Returns ``(effective_k, selected_context_tokens)``; ``effective_k``
    is 0 when even the top-ranked chunk exceeds the budget. The prefix
    is rank-ordered (no chunk is skipped), so the selection is a
    deterministic function of the ranking and the budget.
    """
    if budget_tokens <= 0:
        return 0, 0
    best_n = 0
    best_tokens = 0
    for n in range(1, len(ordered_indices) + 1):
        context = build_context(chunks, list(ordered_indices[:n]), n)
        tokens = count_context_tokens(context, encoding_name=encoding_name)
        if tokens is None:
            raise RuntimeError(
                "token budgets require a working tokenizer (tiktoken); "
                "run the report phase with an environment that has it")
        if tokens > budget_tokens:
            break
        best_n, best_tokens = n, tokens
    return best_n, best_tokens


# ---------------------------------------------------------------------------
# Phase 1: retrieval execution (requires sentence-transformers)
# ---------------------------------------------------------------------------

def rerank_orders(artifact: dict) -> dict:
    """config -> case_id -> ranked (config-local) indices."""
    orders: dict[str, dict[str, list[int]]] = {}
    for raw in artifact.get("stage_results", []):
        if raw.get("stage") != "reranking":
            continue
        name = raw.get("params", {}).get("chunking_config")
        ranked = sorted(raw.get("items", []), key=lambda item: item["rank"])
        orders.setdefault(name, {})[raw["case_id"]] = [
            int(item["doc_id"]) for item in ranked]
    return orders


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_retrieval_phase(*, dataset: GoldenDataset, dataset_file: Path,
                        chunks_path: Path, output_path: Path,
                        generated_at: str | None = None) -> dict:
    """Run the unchanged retrieval stages for every configuration and
    write the stage-level artifact (results, telemetry, chunk hashes,
    model-token statistics)."""
    cases = select_target_cases(dataset)
    configs = build_configs(chunks_path)
    indexes = {name: build_bm25(configs[name]) for name in CONFIGS}

    embedding_model, reranker = load_retrieval_engines()
    # Warm-up outside the timed sections so latency reflects
    # steady-state retrieval, not first-call model initialization.
    embedding_model.encode("warmup", normalize_embeddings=True)
    reranker.predict([("warmup", "warmup")])

    tokenizer = embedding_model.tokenizer
    model_stats = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_max_seq_length": int(embedding_model.get_max_seq_length()),
        "reranker_model": RERANKER_MODEL,
        "reranker_max_seq_length": int(reranker.max_seq_length),
        "chunk_model_token_counts": {
            name: [len(tokenizer(chunk["text"])["input_ids"])
                   for chunk in configs[name]]
            for name in CONFIGS},
        "query_model_tokens": {
            case.case_id: len(tokenizer(case.question)["input_ids"])
            for case in cases},
    }

    stage_results: list[RetrievalResult] = []
    telemetry: list[StageTelemetry] = []
    for name in CONFIGS:
        chunks = configs[name]
        bm25, chunk_texts = indexes[name]
        for case in cases:
            question = case.question

            started = _now()
            similarities, semantic_top = semantic_search(
                question, chunk_texts, embedding_model)
            semantic_ms = (_now() - started) * 1000.0

            started = _now()
            bm25_scores, lexical_top = lexical_search(question, bm25)
            bm25_ms = (_now() - started) * 1000.0

            candidates = merge_candidates(semantic_top, lexical_top)

            started = _now()
            reranked = rerank_results(question, candidates, chunks,
                                      similarities, bm25_scores, reranker)
            rerank_ms = (_now() - started) * 1000.0

            semantic_indices = [int(i) for i in semantic_top]
            lexical_indices = [int(i) for i in lexical_top]
            reranked_indices = [entry["index"] for entry in reranked]

            stage_results.append(stage_result(
                RetrievalStage.BM25, case.case_id, lexical_indices, chunks,
                [float(bm25_scores[i]) for i in lexical_indices],
                params={"top_k": BM25_TOP_K, "chunking_config": name}))
            stage_results.append(stage_result(
                RetrievalStage.SEMANTIC, case.case_id, semantic_indices,
                chunks, [float(similarities[i]) for i in semantic_indices],
                params={"top_k": SEMANTIC_TOP_K,
                        "normalize_embeddings": True,
                        "chunking_config": name}))
            stage_results.append(stage_result(
                RetrievalStage.RERANKING, case.case_id, reranked_indices,
                chunks, [entry["rerank_score"] for entry in reranked],
                params={"candidates": len(candidates),
                        "fusion": "semantic_first_rank_union",
                        "chunking_config": name}))

            telemetry.extend([
                StageTelemetry(
                    stage=RetrievalStage.BM25, case_id=case.case_id,
                    latency_ms=bm25_ms, candidate_count=len(lexical_indices),
                    params={"top_k": BM25_TOP_K,
                            "chunking_config": name},
                    engine="rank_bm25.BM25Okapi"),
                StageTelemetry(
                    stage=RetrievalStage.SEMANTIC, case_id=case.case_id,
                    latency_ms=semantic_ms, candidate_count=len(chunk_texts),
                    params={"top_k": SEMANTIC_TOP_K,
                            "normalize_embeddings": True,
                            "chunking_config": name},
                    engine=EMBEDDING_MODEL),
                StageTelemetry(
                    stage=RetrievalStage.RERANKING, case_id=case.case_id,
                    latency_ms=rerank_ms, candidate_count=len(candidates),
                    params={"rerank_all_candidates": True,
                            "chunking_config": name},
                    engine=RERANKER_MODEL),
            ])

    artifact = {
        "artifact_kind": ARTIFACT_KIND,
        "generated_at": generated_at or _utc_now(),
        "dataset_file": str(dataset_file.relative_to(REPO_ROOT)
                            ).replace("\\", "/"),
        "dataset_sha256": sha256_file(dataset_file),
        "corpus_file": str(chunks_path.relative_to(REPO_ROOT)
                           ).replace("\\", "/"),
        "corpus_sha256": sha256_file(chunks_path),
        "source_documents": [
            {"file": f"data/general_questions/{name}",
             "sha256": sha256_file(SOURCE_DIR / name)}
            for name in INPUT_FILES],
        "config": {
            "bm25_top_k": BM25_TOP_K,
            "semantic_top_k": SEMANTIC_TOP_K,
            "final_context_k": list(FINAL_CONTEXT_KS),
            "bm25_engine": "rank_bm25.BM25Okapi",
            "bm25_tokenization": "text.lower().split()",
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL,
            "fusion": "semantic-first rank union, cross-encoder rerank",
            "timed_after_warmup": True,
            "chunking_configs": {name: CONFIG_LABELS[name]
                                 for name in CONFIGS},
            "corpus_index_scope": {
                "A": ("golden dataset corpus index: dataset judgments "
                      "valid"),
                "B": "config-local index: dataset corpus_index "
                     "judgments NOT applicable",
                "C": "config-local index: dataset corpus_index "
                     "judgments NOT applicable",
            },
        },
        "chunking": {name: {"chunk_count": len(configs[name]),
                            "chunk_list_sha256": chunk_list_sha256(
                                configs[name])}
                     for name in CONFIGS},
        "model_stats": model_stats,
        "cases": [{"case_id": case.case_id, "query": case.question}
                  for case in cases],
        "stage_results": [result.model_dump(mode="json")
                          for result in stage_results],
        "telemetry": [entry.model_dump(mode="json")
                      for entry in telemetry],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2,
                                      ensure_ascii=False) + "\n",
                           encoding="utf-8")
    return artifact


def _now() -> float:
    import time
    return time.perf_counter()


# ---------------------------------------------------------------------------
# Phase 2: report (offline; needs tiktoken for token budgets)
# ---------------------------------------------------------------------------

def load_source_texts() -> dict:
    """Raw source text (newlines as stored) for all 18 documents."""
    return {f"data/general_questions/{name}":
            read_source_text(SOURCE_DIR / name) for name in INPUT_FILES}


def build_report(*, artifact: dict, artifact_path: Path, dataset,
                 dataset_raw: dict, configs: dict, manifest: EvidenceManifest,
                 manifest_path: Path, source_texts: dict,
                 encoding_name: str | None = TOKEN_ENCODING) -> dict:
    """Compute the full E-014 comparison from a recorded artifact."""
    if count_context_tokens("probe", encoding_name=encoding_name) is None:
        raise RuntimeError(
            "the report phase requires a working tokenizer (tiktoken); "
            "run it with the environment that provides it")

    for name in CONFIGS:
        recorded = artifact["chunking"][name]["chunk_list_sha256"]
        rebuilt = chunk_list_sha256(configs[name])
        if rebuilt != recorded:
            raise ValueError(
                f"rebuilt configuration {name} does not match the "
                f"artifact (rebuilt {rebuilt}, artifact {recorded})")

    scope_errors = validate_manifest_scope(manifest, dataset_raw=dataset_raw)
    if scope_errors:
        raise ValueError("manifest scope errors: "
                         + "; ".join(scope_errors))

    cases = select_target_cases(dataset)
    orders = rerank_orders(artifact)
    score_chunks = {
        name: [{"filename": chunk["filename"],
                "text": score_view(chunk)} for chunk in chunks]
        for name, chunks in configs.items()}

    # -- per-configuration statics -----------------------------------------
    stats = artifact["model_stats"]
    embedding_max = stats["embedding_max_seq_length"]
    rerank_max = stats["reranker_max_seq_length"]
    max_query_tokens = max(stats["query_model_tokens"].values())
    configs_payload: dict[str, dict] = {}
    for name in CONFIGS:
        chunks = configs[name]
        counts = stats["chunk_model_token_counts"][name]
        over_limit = [
            {"index": index, "filename": chunk["filename"],
             "chunk_id": chunk["chunk_id"], "tokens": tokens}
            for index, (chunk, tokens) in enumerate(zip(chunks, counts))
            if tokens > embedding_max]
        configs_payload[name] = {
            "label": CONFIG_LABELS[name],
            "chunk_count": len(chunks),
            "chunk_list_sha256": artifact["chunking"][name][
                "chunk_list_sha256"],
            "token_distribution": token_distribution(
                [chunk["text"] for chunk in chunks], encoding_name),
            "source_coverage": source_content_coverage(chunks, source_texts),
            "truncation": {
                "embedding_model": stats["embedding_model"],
                "model_max_seq_length": embedding_max,
                "model_token_max": max(counts),
                "model_token_mean": round(sum(counts) / len(counts), 3),
                "chunks_over_limit": over_limit,
                "reranker_max_seq_length": rerank_max,
                "rerank_pair_risk_chunks": sum(
                    1 for tokens in counts
                    if max_query_tokens + tokens > rerank_max),
            },
        }

    # -- evidence recall at k=3/4 (E-013 scorer) ---------------------------
    evidence_recall: list[dict] = []
    for name in CONFIGS:
        for case in cases:
            order = orders[name][case.case_id]
            for k in K_VALUES:
                ranked = [score_chunks[name][index]
                          for index in order[:k]]
                score = score_case_coverage(
                    case_id=case.case_id, k=k, ranked_chunks=ranked,
                    entries=manifest.entries, source_texts=source_texts)
                evidence_recall.append(
                    {"config": name, **score.model_dump(mode="json")})

    # -- context tokens ----------------------------------------------------
    context_rows: list[dict] = []
    for name in CONFIGS:
        for case in cases:
            for k in K_VALUES:
                context = build_context(configs[name],
                                        orders[name][case.case_id], k)
                tokens = count_context_tokens(context,
                                              encoding_name=encoding_name)
                context_rows.append({"config": name,
                                     "case_id": case.case_id,
                                     "k": k, "context_tokens": tokens})
    context_lookup = {(row["config"], row["case_id"], row["k"]):
                      row["context_tokens"] for row in context_rows}

    # -- evidence recall under comparable token budgets --------------------
    budget_rows: list[dict] = []
    for case in cases:
        for k in K_VALUES:
            budget = context_lookup[("A", case.case_id, k)]
            for name in CONFIGS:
                order = orders[name][case.case_id]
                effective, selected_tokens = select_within_budget(
                    configs[name], order, budget, encoding_name)
                ranked = [score_chunks[name][index]
                          for index in order[:effective]]
                score = score_case_coverage(
                    case_id=case.case_id, k=max(effective, 1),
                    ranked_chunks=ranked, entries=manifest.entries,
                    source_texts=source_texts)
                budget_rows.append({
                    "config": name, "case_id": case.case_id,
                    "budget_k": k, "budget_tokens": budget,
                    "effective_k": effective,
                    "selected_context_tokens": selected_tokens,
                    "coverage": score.coverage,
                    "char_coverage": score.char_coverage,
                    "evidence_spans": score.evidence_spans,
                    "covered_spans": score.covered_spans,
                })

    # -- latency per configuration ----------------------------------------
    latency: dict[str, dict] = {}
    for name in CONFIGS:
        entries = [raw for raw in artifact.get("telemetry", [])
                   if raw.get("params", {}).get("chunking_config") == name]
        per_stage: dict[str, list[float]] = {}
        per_case_total: dict[str, float] = {}
        total = 0.0
        for raw in entries:
            stage = str(raw["stage"])
            value = float(raw["latency_ms"])
            per_stage.setdefault(stage, []).append(value)
            case_id = raw["case_id"]
            per_case_total[case_id] = round(
                per_case_total.get(case_id, 0.0) + value, 6)
            total += value
        latency[name] = {
            "per_stage_mean": {stage: round(sum(values) / len(values), 6)
                               for stage, values in
                               sorted(per_stage.items())},
            "per_case_total": per_case_total,
            "total": round(total, 6),
        }

    # -- framework recall cross-check (configuration A only) ---------------
    a_rerank = [
        RetrievalResult.model_validate(raw)
        for raw in artifact.get("stage_results", [])
        if raw.get("stage") == "reranking"
        and raw.get("params", {}).get("chunking_config") == "A"]
    a_telemetry = [
        StageTelemetry.model_validate(raw)
        for raw in artifact.get("telemetry", [])
        if raw.get("params", {}).get("chunking_config") == "A"]
    parameters = ParameterConfiguration(
        config_id="unchanged-bm25-semantic-rerank",
        retrieval=RetrievalTuningParameters(
            bm25_weight=0.5, semantic_weight=0.5, top_k=10,
            rerank_enabled=True, rerank_top_k=10),
        generative_enabled=False)
    cross_runs: dict[str, dict] = {}
    for k in K_VALUES:
        experiment = ExperimentConfig(
            experiment_id=f"chunking-comparison-a-k{k}",
            split=Split.DEVELOPMENT,
            objective=ObjectiveMetric.RECALL_AT_K,
            k=k,
            stages=[RetrievalStage.RERANKING],
            notes=("E-014 cross-check: dataset corpus_index judgments "
                   "are valid for configuration A only"))
        result = run_experiment(experiment, parameters, a_rerank,
                                dataset=dataset, telemetry=a_telemetry)
        if result.status != "completed":
            raise ValueError(
                f"framework cross-check at k={k} failed: {result.error}")
        cross_runs[str(k)] = {
            "per_case": {metrics.case_id: metrics.recall_at_k.value
                         for metrics in result.stage_metrics},
            "mean": result.objective_value,
        }
    cross_check = {
        "valid_for": "A",
        "not_applicable_for": ["B", "C"],
        "reason": ("dataset corpus_index judgments are bound to the "
                   "baseline corpus; B and C use config-local indices, "
                   "so chunking-independent span coverage is the "
                   "comparable measure"),
        "runs": cross_runs,
    }

    # -- comparison means --------------------------------------------------
    def _mean(rows: list[dict], key: str):
        values = [row[key] for row in rows if row[key] is not None]
        if not values:
            return None
        return round(sum(values) / len(values), 6)

    comparison: dict[str, dict] = {"evidence_recall_mean": {},
                                   "budget_mean": {}}
    for k in K_VALUES:
        entry = {name: _mean([row for row in evidence_recall
                              if row["config"] == name and row["k"] == k],
                             "coverage")
                 for name in CONFIGS}
        entry["delta_vs_A"] = {name: round(entry[name] - entry["A"], 6)
                               for name in ("B", "C")}
        comparison["evidence_recall_mean"][str(k)] = entry
    for k in K_VALUES:
        entry = {name: _mean([row for row in budget_rows
                              if row["config"] == name
                              and row["budget_k"] == k], "coverage")
                 for name in CONFIGS}
        entry["delta_vs_A"] = {name: round(entry[name] - entry["A"], 6)
                               for name in ("B", "C")}
        comparison["budget_mean"][f"k{k}"] = entry

    return {
        "experiment_kind": ARTIFACT_KIND,
        "generated_at": _utc_now(),
        "dataset_file": artifact.get("dataset_file"),
        "dataset_sha256": artifact.get("dataset_sha256"),
        "corpus_file": artifact.get("corpus_file"),
        "corpus_sha256": artifact.get("corpus_sha256"),
        "manifest_file": str(manifest_path.relative_to(REPO_ROOT)
                             ).replace("\\", "/"),
        "manifest_sha256": sha256_file(manifest_path),
        "artifact_file": str(artifact_path.relative_to(REPO_ROOT)
                             ).replace("\\", "/"),
        "artifact_sha256": sha256_file(artifact_path),
        "source_documents": artifact.get("source_documents", []),
        "split": "development",
        "case_ids": [case.case_id for case in cases],
        "k_values": list(K_VALUES),
        "token_encoding": encoding_name,
        "configs": configs_payload,
        "evidence_recall": evidence_recall,
        "budget_recall": budget_rows,
        "context_tokens": context_rows,
        "latency_ms": latency,
        "framework_cross_check": cross_check,
        "comparison": comparison,
        "notes": NOTES,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _print_tables(results: dict) -> None:
    print(f"{'cfg':>3} {'chunks':>6} {'coverage':>9} {'omitted':>8} "
          f"{'maxtok':>7} {'over':>5} {'recall@3':>9} {'recall@4':>9} "
          f"{'budget@3':>9} {'budget@4':>9} {'latency ms':>11}")
    for name in CONFIGS:
        entry = results["configs"][name]
        truncation = entry["truncation"]
        print(f"{name:>3} {entry['chunk_count']:>6} "
              f"{entry['source_coverage']['overall']['coverage']:>9.4f} "
              f"{len(entry['source_coverage']['omitted_sections']):>8} "
              f"{truncation['model_token_max']:>7} "
              f"{len(truncation['chunks_over_limit']):>5} "
              f"{results['comparison']['evidence_recall_mean']['3'][name]:>9.4f} "
              f"{results['comparison']['evidence_recall_mean']['4'][name]:>9.4f} "
              f"{results['comparison']['budget_mean']['k3'][name]:>9.4f} "
              f"{results['comparison']['budget_mean']['k4'][name]:>9.4f} "
              f"{results['latency_ms'][name]['total']:>11.3f}")
    print()
    print(f"{'case':<9} {'k':>2} " + " ".join(f"{n:>8}" for n in CONFIGS))
    for case_id in results["case_ids"]:
        for k in results["k_values"]:
            values = []
            for name in CONFIGS:
                row = next(row for row in results["evidence_recall"]
                           if row["config"] == name
                           and row["case_id"] == case_id and row["k"] == k)
                values.append(f"{row['coverage']:>8.4f}")
            print(f"{case_id:<9} {k:>2} " + " ".join(values))
    print()
    print(f"{'case':<9} {'budget':>6} " + " ".join(f"{n:>8}"
                                                   for n in CONFIGS))
    for case_id in results["case_ids"]:
        for k in results["k_values"]:
            values = []
            for name in CONFIGS:
                row = next(row for row in results["budget_recall"]
                           if row["config"] == name
                           and row["case_id"] == case_id
                           and row["budget_k"] == k)
                values.append(f"{row['coverage']:>8.4f}")
            print(f"{case_id:<9} {'k=' + str(k):>6} " + " ".join(values))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E-014 offline chunking comparison A/B/C "
                    "(development split only; no LLM, no paid API)")
    parser.add_argument("--phase", choices=("retrieve", "report", "all"),
                        default="all")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--artifact", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "artifact.json")
    parser.add_argument("--results", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "results.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    dataset_raw = _load_json(args.dataset)
    dataset = GoldenDataset.model_validate(dataset_raw)

    if args.phase in ("retrieve", "all"):
        artifact = run_retrieval_phase(
            dataset=dataset, dataset_file=args.dataset,
            chunks_path=args.chunks, output_path=args.artifact)
        counts = ", ".join(
            f"{name}={artifact['chunking'][name]['chunk_count']}"
            for name in CONFIGS)
        print(f"artifact: {args.artifact} "
              f"({len(artifact['stage_results'])} stage results, "
              f"{len(artifact['telemetry'])} telemetry entries, "
              f"chunks {counts})")

    if args.phase in ("report", "all"):
        artifact = _load_json(args.artifact)
        manifest = EvidenceManifest.model_validate(_load_json(args.manifest))
        results = build_report(
            artifact=artifact, artifact_path=args.artifact,
            dataset=dataset, dataset_raw=dataset_raw,
            configs=build_configs(args.chunks), manifest=manifest,
            manifest_path=args.manifest,
            source_texts=load_source_texts())
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=2,
                                           ensure_ascii=False) + "\n",
                                encoding="utf-8")
        print(f"results: {args.results}")
        _print_tables(results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
