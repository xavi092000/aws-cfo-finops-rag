"""Offline retrieval-only experiment: final_context_k = 3, 4, 5, 6.

Compares the size of the final reranked context on the four development
cases that require knowledge retrieval (DEV-R01, DEV-R02, DEV-H01,
DEV-H02), using the original dataset questions as queries and the
legacy retrieval configuration **unchanged**:

* BM25 (``rank_bm25.BM25Okapi``, ``text.lower().split()``) top-5;
* semantic search (``all-MiniLM-L6-v2``, cosine via normalized dot
  product) top-5;
* candidate pool = semantic-first rank union (``dict.fromkeys``);
* cross-encoder rerank (``cross-encoder/ms-marco-MiniLM-L-6-v2``)
  sorted by score descending;
* final context = first ``final_context_k`` reranked chunks, formatted
  exactly like the legacy ``build_context_from_results``.

The legacy pipeline is **reimplemented here, never imported** (its
module loads models at import time); no legacy file is modified.

Two phases, both offline (no network: Hugging Face offline mode is
forced, models come from the local cache):

* ``retrieve`` — run the three retrieval stages per case, record
  stage-level ``RetrievalResult`` and ``StageTelemetry`` into an
  artifact JSON. Requires an environment with ``sentence-transformers``
  (e.g. ``..\\.venv-finops``); it is imported lazily so that merely
  importing this module never pulls model code.
* ``report`` — reuse the Evaluation Framework v2 ``run_experiment``
  interface to compute per-case and aggregate evidence recall@k, MRR
  (and precision/nDCG) at each k, plus context token counts (tiktoken,
  when available) and retrieval latency from the recorded telemetry.

No generative LLM, no paid API, no AWS, no Optuna, no held-out case:
``ExperimentConfig`` and ``run_experiment`` enforce the development
split at contract and runner level.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from evaluation_framework.contracts import (
    ExperimentConfig,
    GoldenCase,
    GoldenDataset,
    ObjectiveMetric,
    ParameterConfiguration,
    RetrievalResult,
    RetrievalStage,
    RetrievalTuningParameters,
    Split,
    StageTelemetry,
)
from evaluation_framework.experiment import run_experiment

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
DEFAULT_CHUNKS_PATH = REPO_ROOT / "data" / "chunks_general_questions.json"
DEFAULT_OUTPUT_DIR = (REPO_ROOT / "evaluations" / "experiments"
                      / "retrieval_context_k")

#: Legacy configuration — unchanged (see cfo_finops_athena_rag_final
#: handle_general_question / semantic_search / lexical_search).
BM25_TOP_K = 5
SEMANTIC_TOP_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

#: Experimented final context sizes.
FINAL_CONTEXT_KS = (3, 4, 5, 6)

#: The four development cases requiring knowledge retrieval. Held-out
#: cases are deliberately absent: never tune on held-out.
TARGET_CASE_IDS = ("DEV-R01", "DEV-R02", "DEV-H01", "DEV-H02")

#: Tokenizer for context token counts (reported as unavailable when the
#: tiktoken package or the encoding is not loadable).
TOKEN_ENCODING = "cl100k_base"

ARTIFACT_KIND = "retrieval_context_k"


# ---------------------------------------------------------------------------
# Legacy-identical retrieval primitives (reimplemented, never imported
# from the legacy pipeline)
# ---------------------------------------------------------------------------

def load_chunks(path: Path | str) -> list[dict]:
    """Load the knowledge chunks file (legacy-identical behaviour)."""
    with open(path, "r", encoding="utf-8") as handle:
        chunks = json.load(handle)
    if not isinstance(chunks, list):
        raise ValueError(
            "chunks_general_questions.json must contain a list of chunk "
            "objects.")
    return chunks


def build_bm25(chunks: list[dict]) -> tuple[BM25Okapi, list[str]]:
    """Build the BM25 index exactly like the legacy ``build_bm25``."""
    chunk_texts = [str(chunk.get("text", "")) for chunk in chunks]
    tokenized_chunks = [text.lower().split() for text in chunk_texts]
    return BM25Okapi(tokenized_chunks), chunk_texts


def lexical_search(question: str, bm25: BM25Okapi,
                   top_k: int = BM25_TOP_K) -> tuple[np.ndarray, np.ndarray]:
    """Legacy-identical BM25 query (top_k=5)."""
    tokenized_query = question.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(bm25_scores)[::-1][:top_k]
    return bm25_scores, top_indices


def semantic_search(question: str, chunk_texts: list[str],
                    embedding_model,
                    top_k: int = SEMANTIC_TOP_K
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Legacy-identical semantic search (top_k=5, normalized embeddings)."""
    question_embedding = embedding_model.encode(
        question, normalize_embeddings=True)
    chunk_embeddings = embedding_model.encode(
        chunk_texts, normalize_embeddings=True)
    semantic_similarities = np.dot(chunk_embeddings, question_embedding)
    top_indices = np.argsort(semantic_similarities)[-top_k:][::-1]
    return semantic_similarities, top_indices


def merge_candidates(semantic_top, lexical_top) -> list[int]:
    """Semantic-first rank union, deduplicated, order preserved — exactly
    the legacy ``list(dict.fromkeys(list(semantic_top) + list(lexical_top)))``.
    """
    return [int(index)
            for index in dict.fromkeys(
                [int(i) for i in semantic_top] + [int(i) for i in lexical_top])]


def rerank_results(question: str,
                   candidate_indices: list[int],
                   chunks: list[dict],
                   semantic_similarities: np.ndarray,
                   bm25_scores: np.ndarray,
                   reranker) -> list[dict]:
    """Legacy-identical cross-encoder rerank (sorted by score desc)."""
    if not candidate_indices:
        return []
    pairs = [(question, str(chunks[i].get("text", "")))
             for i in candidate_indices]
    rerank_scores = reranker.predict(pairs)

    reranked_results = []
    for index, rerank_score in zip(candidate_indices, rerank_scores):
        reranked_results.append({
            "index": int(index),
            "filename": str(chunks[index].get("filename",
                                              "DATA_NOT_AVAILABLE")),
            "chunk_id": str(chunks[index].get("chunk_id",
                                              "DATA_NOT_AVAILABLE")),
            "semantic_score": float(semantic_similarities[index]),
            "bm25_score": float(bm25_scores[index]),
            "rerank_score": float(rerank_score),
        })
    reranked_results.sort(key=lambda item: item["rerank_score"],
                          reverse=True)
    return reranked_results


# ---------------------------------------------------------------------------
# Stage-level recording and context assembly
# ---------------------------------------------------------------------------

def stage_result(stage: RetrievalStage,
                 case_id: str,
                 ordered_indices: list[int],
                 chunks: list[dict],
                 scores: list[float] | None = None,
                 params: dict[str, Any] | None = None) -> RetrievalResult:
    """Build a validated stage-level ``RetrievalResult``.

    ``doc_id`` and ``corpus_index`` both carry the canonical corpus
    index (the identity used by the dataset's relevance judgments);
    ``chunk_id`` mirrors the chunk's own id.
    """
    items = []
    for position, index in enumerate(ordered_indices, start=1):
        index = int(index)
        chunk = chunks[index]
        raw_chunk_id = str(chunk.get("chunk_id", ""))
        items.append({
            "doc_id": str(index),
            "rank": position,
            "score": (float(scores[position - 1])
                      if scores is not None else None),
            "corpus_index": index,
            "chunk_id": int(raw_chunk_id) if raw_chunk_id.isdigit() else None,
        })
    return RetrievalResult(stage=stage, case_id=case_id, items=items,
                           params=params)


def build_context(chunks: list[dict], ordered_indices: list[int],
                  max_chunks: int) -> str:
    """Final context in the exact legacy ``build_context_from_results``
    format, limited to the first ``max_chunks`` ranked chunks."""
    blocks = []
    for position, index in enumerate(ordered_indices[:max_chunks], start=1):
        chunk = chunks[index]
        blocks.append(
            f"[Source {position}] File: "
            f"{chunk.get('filename', 'DATA_NOT_AVAILABLE')} | "
            f"Chunk: {chunk.get('chunk_id', 'DATA_NOT_AVAILABLE')}\n"
            f"{str(chunk.get('text', ''))}"
        )
    return "\n\n".join(blocks)


def count_context_tokens(text: str,
                         *,
                         encoding_name: str | None = TOKEN_ENCODING
                         ) -> int | None:
    """Token count of the final context, or ``None`` when no tokenizer
    is available (the report then says so explicitly — never a guess)."""
    if not encoding_name:
        return None
    try:
        import tiktoken
        encoding = tiktoken.get_encoding(encoding_name)
    except Exception:
        return None
    return len(encoding.encode(text))


def select_target_cases(dataset: GoldenDataset) -> list[GoldenCase]:
    """The four development retrieval cases, in fixed order.

    Raises ``ValueError`` when a target is missing or belongs to any
    split other than development (never tune on held-out).
    """
    by_id = {case.case_id: case for case in dataset.cases}
    missing = [case_id for case_id in TARGET_CASE_IDS
               if case_id not in by_id]
    if missing:
        raise ValueError(f"missing target cases: {missing}")
    cases = [by_id[case_id] for case_id in TARGET_CASE_IDS]
    wrong_split = [case.case_id for case in cases
                   if case.split is not Split.DEVELOPMENT]
    if wrong_split:
        raise ValueError(
            f"target cases must belong to the development split: "
            f"{wrong_split}")
    return cases


def load_retrieval_engines():
    """Load the two cached models (lazy import, offline-forced).

    ``sentence-transformers`` is imported only here so that importing
    this module never pulls model code, and Hugging Face offline mode is
    forced so the models resolve from the local cache without network.
    """
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for the retrieve phase; "
            "run it with the environment that provides it "
            "(..\\.venv-finops\\Scripts\\python.exe). The report phase "
            "needs no model.") from exc
    return SentenceTransformer(EMBEDDING_MODEL), CrossEncoder(RERANKER_MODEL)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Phase A: retrieval execution (requires sentence-transformers)
# ---------------------------------------------------------------------------

def run_retrieval_phase(*,
                        dataset: GoldenDataset,
                        dataset_file: Path,
                        chunks_path: Path,
                        output_path: Path,
                        generated_at: str | None = None) -> dict:
    """Run BM25 + semantic + rerank for the four target cases and write
    the stage-level artifact (results + telemetry) as JSON."""
    cases = select_target_cases(dataset)
    chunks = load_chunks(chunks_path)
    bm25, chunk_texts = build_bm25(chunks)
    embedding_model, reranker = load_retrieval_engines()

    # Warm-up outside the timed sections so per-case latency reflects
    # steady-state retrieval, not first-call model initialization.
    embedding_model.encode("warmup", normalize_embeddings=True)
    reranker.predict([("warmup", "warmup")])

    stage_results: list[RetrievalResult] = []
    telemetry: list[StageTelemetry] = []
    case_entries: list[dict[str, Any]] = []

    for case in cases:
        question = case.question

        started = time.perf_counter()
        similarities, semantic_top = semantic_search(
            question, chunk_texts, embedding_model)
        semantic_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        bm25_scores, lexical_top = lexical_search(question, bm25)
        bm25_ms = (time.perf_counter() - started) * 1000.0

        candidates = merge_candidates(semantic_top, lexical_top)

        started = time.perf_counter()
        reranked = rerank_results(question, candidates, chunks,
                                  similarities, bm25_scores, reranker)
        rerank_ms = (time.perf_counter() - started) * 1000.0

        semantic_indices = [int(i) for i in semantic_top]
        lexical_indices = [int(i) for i in lexical_top]
        reranked_indices = [entry["index"] for entry in reranked]

        stage_results.append(stage_result(
            RetrievalStage.BM25, case.case_id, lexical_indices, chunks,
            [float(bm25_scores[i]) for i in lexical_indices],
            params={"top_k": BM25_TOP_K}))
        stage_results.append(stage_result(
            RetrievalStage.SEMANTIC, case.case_id, semantic_indices, chunks,
            [float(similarities[i]) for i in semantic_indices],
            params={"top_k": SEMANTIC_TOP_K,
                    "normalize_embeddings": True}))
        stage_results.append(stage_result(
            RetrievalStage.RERANKING, case.case_id, reranked_indices,
            chunks,
            [entry["rerank_score"] for entry in reranked],
            params={"candidates": len(candidates),
                    "fusion": "semantic_first_rank_union"}))

        telemetry.extend([
            StageTelemetry(
                stage=RetrievalStage.BM25, case_id=case.case_id,
                latency_ms=bm25_ms, candidate_count=len(lexical_indices),
                params={"top_k": BM25_TOP_K},
                engine="rank_bm25.BM25Okapi"),
            StageTelemetry(
                stage=RetrievalStage.SEMANTIC, case_id=case.case_id,
                latency_ms=semantic_ms, candidate_count=len(chunk_texts),
                params={"top_k": SEMANTIC_TOP_K,
                        "normalize_embeddings": True},
                engine=EMBEDDING_MODEL),
            StageTelemetry(
                stage=RetrievalStage.RERANKING, case_id=case.case_id,
                latency_ms=rerank_ms, candidate_count=len(candidates),
                params={"rerank_all_candidates": True},
                engine=RERANKER_MODEL),
        ])

        case_entries.append({
            "case_id": case.case_id,
            "query": question,
            "candidate_count": len(candidates),
            "reranked_count": len(reranked),
        })

    artifact = {
        "artifact_kind": ARTIFACT_KIND,
        "generated_at": generated_at or _utc_now(),
        "dataset_file": str(dataset_file.relative_to(REPO_ROOT)),
        "dataset_sha256": _sha256(dataset_file),
        "chunks_file": str(chunks_path.relative_to(REPO_ROOT)),
        "chunks_sha256": _sha256(chunks_path),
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
        },
        "cases": case_entries,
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


# ---------------------------------------------------------------------------
# Phase B: report through the Evaluation Framework v2 interface
# ---------------------------------------------------------------------------

def evaluate_artifact(*,
                      artifact: dict,
                      dataset: GoldenDataset,
                      chunks: list[dict],
                      token_encoding: str | None = TOKEN_ENCODING
                      ) -> dict:
    """Compare final_context_k values from a recorded artifact.

    For each k, runs ``run_experiment`` (objective: evidence recall@k on
    the reranking stage, development split only) and attaches per-case
    rows (recall, precision, MRR, nDCG, context tokens) plus the
    retrieval latency summarized from the recorded stage telemetry.
    """
    stage_results = [RetrievalResult.model_validate(raw)
                     for raw in artifact["stage_results"]]
    telemetry = [StageTelemetry.model_validate(raw)
                 for raw in artifact["telemetry"]]
    reranked_only = [result for result in stage_results
                     if result.stage is RetrievalStage.RERANKING]
    if not reranked_only:
        raise ValueError(
            "artifact contains no reranking stage results to evaluate")

    k_values = [int(k) for k in
                artifact.get("config", {}).get("final_context_k",
                                               FINAL_CONTEXT_KS)]
    ordered_by_case = {
        result.case_id: [int(item.doc_id) for item in result.items]
        for result in reranked_only}

    parameters = ParameterConfiguration(
        config_id="unchanged-bm25-semantic-rerank",
        retrieval=RetrievalTuningParameters(
            bm25_weight=0.5, semantic_weight=0.5, top_k=10,
            rerank_enabled=True, rerank_top_k=10),
        generative_enabled=False)

    # Resolve the tokenizer once so the report states honestly whether
    # token counts are available.
    resolved_encoding = token_encoding
    if resolved_encoding is not None and \
            count_context_tokens("probe",
                                 encoding_name=resolved_encoding) is None:
        resolved_encoding = None

    runs: list[dict[str, Any]] = []
    for k in k_values:
        config = ExperimentConfig(
            experiment_id=f"retrieval-context-k-{k}",
            split=Split.DEVELOPMENT,
            objective=ObjectiveMetric.RECALL_AT_K,
            k=k,
            stages=[RetrievalStage.RERANKING],
            notes=("offline retrieval-only; final context is the top-k "
                   "of the unchanged cross-encoder rerank order"))
        result = run_experiment(config, parameters, reranked_only,
                                dataset=dataset, telemetry=telemetry)
        if result.status != "completed":
            raise ValueError(
                f"experiment at k={k} failed: {result.error}")

        per_case: list[dict[str, Any]] = []
        for metrics in result.stage_metrics:
            ordered = ordered_by_case[metrics.case_id]
            context = build_context(chunks, ordered, k)
            per_case.append({
                "case_id": metrics.case_id,
                "k": metrics.k,
                "recall_at_k": metrics.recall_at_k.value,
                "precision_at_k": metrics.precision_at_k.value,
                "mrr": metrics.mrr.value,
                "ndcg_at_k": metrics.ndcg_at_k.value,
                "judgments": metrics.judgments.value,
                "context_chars": len(context),
                "context_tokens": count_context_tokens(
                    context, encoding_name=resolved_encoding),
            })

        token_values = [row["context_tokens"] for row in per_case
                        if row["context_tokens"] is not None]
        aggregate = {
            "cases": len(per_case),
            "recall_at_k_mean": result.objective_value,
            "mrr_mean": result.metrics.get("mrr"),
            "precision_at_k_mean": result.metrics.get("precision_at_k"),
            "ndcg_at_k_mean": result.metrics.get("ndcg_at_k"),
            "context_tokens_total": (sum(token_values)
                                     if token_values else None),
            "context_tokens_mean": (round(sum(token_values)
                                          / len(token_values), 3)
                                    if token_values else None),
        }
        runs.append({
            "k": k,
            "experiment": result.model_dump(mode="json"),
            "per_case": per_case,
            "aggregate": aggregate,
        })

    # Retrieval latency from the recorded stage telemetry.
    per_case_total: dict[str, float] = {}
    per_stage_values: dict[str, list[float]] = {}
    for entry in telemetry:
        per_case_total[entry.case_id] = round(
            per_case_total.get(entry.case_id, 0.0) + entry.latency_ms, 6)
        per_stage_values.setdefault(entry.stage.value, []).append(
            entry.latency_ms)
    latency = {
        "per_case_total": per_case_total,
        "per_stage_mean": {
            stage: round(sum(values) / len(values), 6)
            for stage, values in sorted(per_stage_values.items())},
        "retrieval_total": round(sum(per_case_total.values()), 6),
    }

    queries = {entry["case_id"]: entry.get("query", "")
               for entry in artifact.get("cases", [])}
    notes = [
        "relevance judgments are partial: recall@k and nDCG@k are "
        "lower bounds",
        "MRR is computed over the full reranked candidate list and "
        "does not depend on final_context_k",
        ("context token counts use tiktoken encoding "
         f"'{resolved_encoding}'" if resolved_encoding else
         "context token counts unavailable: no tokenizer loadable"),
        ("BM25/semantic/rerank configuration unchanged from the legacy "
         "general-question path: top-5 each, semantic-first rank union, "
         "cross-encoder rerank"),
        ("latency is steady-state (models warmed up before timing); the "
         "semantic stage encodes all corpus chunks per case, exactly as "
         "the legacy configuration does"),
    ]

    return {
        "experiment_kind": ARTIFACT_KIND,
        "generated_at": _utc_now(),
        "dataset_file": artifact.get("dataset_file"),
        "dataset_sha256": artifact.get("dataset_sha256"),
        "chunks_file": artifact.get("chunks_file"),
        "case_ids": [entry["case_id"] for entry in
                     artifact.get("cases", [])],
        "queries": queries,
        "config": artifact.get("config", {}),
        "k_values": k_values,
        "token_encoding": resolved_encoding,
        "runs": runs,
        "latency_ms": latency,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_dataset(path: Path) -> GoldenDataset:
    return GoldenDataset.model_validate(
        json.loads(path.read_text(encoding="utf-8")))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline retrieval-only final_context_k experiment "
                    "(no LLM, no paid API, development split only)")
    parser.add_argument("--phase", choices=("retrieve", "report", "all"),
                        default="all")
    parser.add_argument("--dataset", type=Path,
                        default=DEFAULT_DATASET_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--artifact", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "artifact.json")
    parser.add_argument("--results", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "results.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    dataset = _load_dataset(args.dataset)

    if args.phase in ("retrieve", "all"):
        artifact = run_retrieval_phase(
            dataset=dataset, dataset_file=args.dataset,
            chunks_path=args.chunks, output_path=args.artifact)
        print(f"artifact: {args.artifact} "
              f"({len(artifact['stage_results'])} stage results, "
              f"{len(artifact['telemetry'])} telemetry entries)")

    if args.phase in ("report", "all"):
        artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
        report = evaluate_artifact(
            artifact=artifact, dataset=dataset,
            chunks=load_chunks(args.chunks))
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(report, indent=2,
                                           ensure_ascii=False) + "\n",
                                encoding="utf-8")
        print(f"results: {args.results}")
        print(f"{'k':>3} {'recall@k':>10} {'MRR':>8} {'tokens':>8}")
        for run in report["runs"]:
            tokens = run["aggregate"]["context_tokens_total"]
            print(f"{run['k']:>3} "
                  f"{run['aggregate']['recall_at_k_mean']:>10.4f} "
                  f"{run['aggregate']['mrr_mean']:>8.4f} "
                  f"{str(tokens):>8}")
        latency = report["latency_ms"]
        print(f"retrieval latency total: "
              f"{latency['retrieval_total']:.3f} ms "
              f"(per-stage mean: {latency['per_stage_mean']})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
