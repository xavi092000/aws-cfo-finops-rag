"""Isolated GEO retrieval / context-assembly experiment harness.

This module is deliberately separate from production retrieval. It reuses
read-only definitions (corpus, saved plans, tokenizer, local models, context
format, project coverage and retrieval-metric formulas) and never calls
Query Understanding, a generative LLM, AWS, or a paid API.

Only new files are written under ``outputs/geo_retrieval_harness``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import platform
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CORPUS_PATH = ROOT / "data" / "chunks_geo_d.json"
DEV_PATH = ROOT / "evaluations" / "geo2_benchmark" / "development.json"
V1_REPORT = ROOT / "outputs" / "finops_e2e" / "v1" / "results.json"
V2_REPORT = ROOT / "outputs" / "finops_e2e" / "repair-expanded-v2" / "results.json"
ABLATION_V2 = ROOT / "outputs" / "finops_e2e" / "retrieval-ablation-v2.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "geo_retrieval_harness"

# Frozen input fingerprints (recorded before running experiments).
EXPECTED_FILE_SHA256 = {
    "data/chunks_geo_d.json":
        "2d9ddd8ef6624ad802cb20d7cdfcd927a32d701ae9b9aaeaeb65dcd81a70f64d",
    "evaluations/geo2_benchmark/development.json":
        "fdaeb1dc9ea10ba735ba4a4fe6cd3511f85e941ba33549b4d4d12a33336f0ba5",
    "outputs/finops_e2e/v1/results.json":
        "608fcf9467219f33fc326868427885d7c1174dcf3c9cfe3e2d81c4838936450f",
    "outputs/finops_e2e/repair-expanded-v2/results.json":
        "691f9bd375208e533f48cd1aa38d79ef2f3f3859afb23fe40a070054389e1984",
    "outputs/finops_e2e/retrieval-ablation-v2.json":
        "bd6b6557b919cb8620e690304eb330db92fa6d7ec743b8b049ee4a30756d2a9f",
}
EXPECTED_CORPUS_CANONICAL_SHA256 = (
    "66cfc2cebd8c62d4e22b1ab3b6d2e28de7d9c4444d0babcc9ac00b4092af7268")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOKEN_ENCODING = "cl100k_base"
BM25_TOP_K = 10
SEMANTIC_TOP_K = 10
HEADING_TOP_K = 6
BM25_K1 = 1.5
BM25_B = 0.75

BASELINE_BUDGET = 404
BASELINE_K = 4
BUDGETS = (404, 512, 768, 1024)
K_VALUES = (3, 4, 5, 6)
METADATA_VARIANTS = ("current", "title", "headings", "title+headings")
DEFAULT_RETAINED_SPECS = "404x4,512x4,768x4,768x5"
DEFAULT_FINALIST_SPECS = "404x4:current,404x4:title,768x5:current"
DEFAULT_REPEATS = 5
DEFAULT_WARMUPS = 3

METRIC_DEFINITIONS = {
    "unit_evidence": "required literal passage (normalized casefold whitespace)",
    "evidence_recall_context": (
        "matched required passages / expected required passages, checked in "
        "the actual transmitted formatted context text, same source filename; "
        "micro = sum(matched)/sum(expected), macro = mean per-question recall"),
    "complete_coverage": (
        "question-level indicator = all required passages present in actual "
        "final context; rate = count/length of fixed evaluable cohort"),
    "relevance_for_ranking": (
        "binary chunk relevance derived without golden chunk ids: a corpus "
        "chunk is relevant iff its original text (same source filename) "
        "contains at least one required literal passage for the question; "
        "partial/unannotated relevance is acknowledged"),
    "chunk_metrics": (
        "Evaluation Framework v2 binary Recall@K, MRR (full list), nDCG@K "
        "via compute_retrieval_metrics; reranked list cutoffs K=4 and K=6; "
        "final selected list cutoff K=6, MRR over selected list"),
    "reranked_evidence_recall_at_k": (
        "required passages present among the original texts of top-K chunks "
        "of the reranked list, K=4 and K=6; micro and macro"),
    "tokens": (
        "len(tiktoken cl100k_base encode(final formatted context)); includes "
        "[Source n] File: ... | Chunk: ... headers and \\n\\n separators; "
        "metadata used only in reranker input is never added to context"),
    "latency": (
        "wall-clock per query, single-threaded harness, models/index already "
        "loaded; includes query embedding, BM25/heading scoring, candidate "
        "union, cross-encoder rerank, budgeted selection and final token "
        "count; excludes one-off load/index build and never reads cache"),
    "percentile_method": (
        "linear interpolation on sorted observations: rank=(n-1)*q/100, "
        "value=v[floor(rank)]*(1-frac)+v[ceil(rank)]*frac"),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def sha256_canonical(value: Any) -> str:
    return _sha256_bytes(canonical_json(value).encode("utf-8"))


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def package_versions() -> dict[str, str]:
    names = ("sentence-transformers", "transformers", "torch", "rank-bm25",
             "numpy", "tiktoken", "scipy")
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = "NOT_INSTALLED"
    return out


def model_signature() -> str:
    """Key material tied to model ids and local runtime package versions."""
    return sha256_canonical({
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "packages": package_versions(),
    })


def verify_frozen_inputs(paths: dict[str, Path] | None = None) -> dict[str, str]:
    mapping = paths or {
        "data/chunks_geo_d.json": CORPUS_PATH,
        "evaluations/geo2_benchmark/development.json": DEV_PATH,
        "outputs/finops_e2e/v1/results.json": V1_REPORT,
        "outputs/finops_e2e/repair-expanded-v2/results.json": V2_REPORT,
        "outputs/finops_e2e/retrieval-ablation-v2.json": ABLATION_V2,
    }
    observed: dict[str, str] = {}
    for relative, path in mapping.items():
        digest = sha256_file(path)
        observed[relative] = digest
        expected = EXPECTED_FILE_SHA256.get(relative)
        if expected is not None and digest != expected:
            raise ValueError(
                f"frozen input drift for {relative}: {digest} != {expected}")
    chunks = load_json(CORPUS_PATH)
    canonical = sha256_canonical(chunks)
    if canonical != EXPECTED_CORPUS_CANONICAL_SHA256:
        raise ValueError(f"corpus canonical hash drift: {canonical}")
    return observed


# ---------------------------------------------------------------------------
# Frozen cohort (saved plans/queries only; never regenerate a plan)
# ---------------------------------------------------------------------------

def freeze_cohort() -> dict[str, Any]:
    """Build the frozen 32-case GEO RAG/hybrid cohort from saved reports."""
    hashes = verify_frozen_inputs()
    dev = load_json(DEV_PATH)["cases"]
    v1 = {r["case_id"]: r for r in load_json(V1_REPORT)["cases"]}
    v2 = {r["case_id"]: r for r in load_json(V2_REPORT)["cases"]}

    rows: list[dict[str, Any]] = []
    for case in dev:
        if case["category"] not in ("knowledge_rag", "hybrid"):
            continue
        cid = case["case_id"]
        source = "repair-expanded-v2" if cid in v2 else "v1"
        report_row = v2.get(cid) or v1[cid]
        if report_row["question"] != case["question"]:
            raise ValueError(f"question mismatch between report and golden: {cid}")
        trace = report_row.get("trace", {})
        gate = trace.get("gate") or {}
        plan = gate.get("plan")
        queries = list((plan or {}).get("knowledge_questions") or [])
        evaluable = bool(
            gate.get("status") == "validated"
            and gate.get("executable") is True
            and gate.get("behavior") == "answer"
            and isinstance(plan, dict)
            and plan.get("behavior") == "answer"
            and len(queries) == 1)
        if evaluable:
            reason = None
        elif gate.get("status") == "blocked" and not plan:
            reason = "query_understanding_blocked_no_saved_plan"
        elif len(queries) != 1:
            reason = f"unsupported_saved_knowledge_question_count:{len(queries)}"
        else:
            reason = "saved_gate_not_executable_answer"
        stored_knowledge = trace.get("knowledge") or {}
        stored_top = stored_knowledge.get("top_results") or []
        stored_cov = report_row.get("retrieval_coverage")
        expected_passages = case.get("expected_passages") or []
        rows.append({
            "case_id": cid,
            "category": case["category"],
            "question": case["question"],
            "question_matches_golden": True,
            "source_report": source,
            "report_row_sha256": sha256_canonical(report_row),
            "gate_status": gate.get("status"),
            "gate_executable": gate.get("executable"),
            "gate_behavior": gate.get("behavior"),
            "plan_present": isinstance(plan, dict),
            "plan_sha256": sha256_canonical(plan) if isinstance(plan, dict) else None,
            "plan_route": (plan or {}).get("route") if isinstance(plan, dict) else None,
            "knowledge_questions": queries,
            "n_knowledge_questions": len(queries),
            "evaluable": evaluable,
            "non_evaluable_reason": reason,
            "expected_passage_count": sum(
                len(p.get("required_passages", []))
                for p in expected_passages),
            "expected_passages": expected_passages,
            "stored_report": {
                "result_status": trace.get("result", {}).get("status"),
                "block_stage": trace.get("result", {}).get("block_stage"),
                "knowledge_status": stored_knowledge.get("status"),
                "context_tokens": stored_knowledge.get("context_tokens"),
                "top_results": [
                    {"index": r.get("index"), "filename": r.get("filename"),
                     "chunk_id": r.get("chunk_id")}
                    for r in stored_top],
                "retrieval_coverage": stored_cov,
            },
        })

    if len(rows) != 32:
        raise ValueError(f"expected 32 GEO RAG/hybrid development cases, got {len(rows)}")
    evaluable = [r for r in rows if r["evaluable"]]
    if len(evaluable) != 31:
        raise ValueError(f"expected 31 technically evaluable saved plans, got {len(evaluable)}")
    stored_matched = sum(
        int((r["stored_report"]["retrieval_coverage"] or {}).get("matched", 0))
        for r in rows)
    stored_expected = sum(
        int((r["stored_report"]["retrieval_coverage"] or {}).get("expected", 0))
        for r in rows)
    if (stored_matched, stored_expected) != (86, 100):
        raise ValueError(
            f"stored report baseline mismatch: {stored_matched}/{stored_expected}")

    config = {
        "harness": "evaluations.geo_retrieval_harness",
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs_sha256": hashes,
        "corpus": {
            "path": "data/chunks_geo_d.json",
            "chunks": 63,
            "canonical_sha256": EXPECTED_CORPUS_CANONICAL_SHA256,
            "file_sha256": EXPECTED_FILE_SHA256["data/chunks_geo_d.json"],
        },
        "models": {
            "embedding": EMBEDDING_MODEL,
            "embedding_max_seq_length": 256,
            "embedding_normalize": True,
            "reranker": RERANKER_MODEL,
            "reranker_max_seq_length": 512,
            "packages": package_versions(),
            "model_signature": model_signature(),
        },
        "tokenizer": {"name": TOKEN_ENCODING, "library": "tiktoken"},
        "retrieval": {
            "bm25_top_k": BM25_TOP_K,
            "bm25_tokenization": "retriever_expanded.words regex [a-z0-9]+ casefold",
            "bm25_engine": "rank_bm25.BM25Okapi",
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "semantic_top_k": SEMANTIC_TOP_K,
            "heading_top_k": HEADING_TOP_K,
            "heading_scoring": "operator_runtime.retriever_expanded.heading_scores",
            "candidate_fusion": "order-preserving union semantic + bm25 + heading",
            "reranker_input": "current: original chunk text",
            "selection": "greedy rerank order, skip candidate if formatted context exceeds budget; stop at final_context_k",
            "baseline_budget_tokens": BASELINE_BUDGET,
            "baseline_final_context_k": BASELINE_K,
            "context_format": "operator_runtime.geo_candidate.format_context",
            "budget_scope": "full formatted context including headers and separators",
        },
        "grid_a": {"budgets": list(BUDGETS), "final_context_k": list(K_VALUES)},
        "metadata_ablation_variants": list(METADATA_VARIANTS),
        "metric_definitions": METRIC_DEFINITIONS,
        "cohort": {
            "all_cases": [r["case_id"] for r in rows],
            "evaluable_cases": [r["case_id"] for r in rows if r["evaluable"]],
            "non_evaluable": [
                {"case_id": r["case_id"],
                 "reason": r["non_evaluable_reason"],
                 "expected_passages": r["expected_passage_count"]}
                for r in rows if not r["evaluable"]],
            "n_all": len(rows),
            "n_evaluable": len(evaluable),
            "expected_passages_all": stored_expected,
            "expected_passages_evaluable": sum(
                r["expected_passage_count"] for r in evaluable),
            "stored_report_32_case_baseline": {
                "matched": stored_matched,
                "expected": stored_expected,
                "fraction": stored_matched / stored_expected,
                "computation": (
                    "sum of retrieval_coverage.matched / sum expected over "
                    "32 GEO2 development knowledge_rag+hybrid cases in merged "
                    "report (repair-expanded-v2 rows override v1 rows); the "
                    "non-executed H08 contributes 0/6"),
            },
            "evaluable_31_case_baseline_expected": {
                "matched": 86, "expected": 94},
        },
        "rows": rows,
    }
    return config


def write_frozen_cohort(config: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "frozen_cohort.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def load_frozen_cohort(path: Path) -> dict[str, Any]:
    config = load_json(path)
    if len(config["rows"]) != 32:
        raise ValueError("frozen cohort must contain 32 rows")
    if sum(1 for r in config["rows"] if r["evaluable"]) != 31:
        raise ValueError("frozen cohort must contain 31 evaluable rows")
    if config["corpus"]["canonical_sha256"] != EXPECTED_CORPUS_CANONICAL_SHA256:
        raise ValueError("frozen cohort corpus hash drift")
    return config


# ---------------------------------------------------------------------------
# Metadata derived only from corpus (titles / section heading hierarchy)
# ---------------------------------------------------------------------------

_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_HEADING_RE = re.compile(r"^(#{2,6})\s+(.+?)\s*$")


def document_titles(chunks: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Document titles from each document's own H1 heading in the corpus."""
    titles: dict[str, str] = {}
    for chunk in chunks:
        filename = chunk["filename"]
        for line in chunk["text"].splitlines():
            match = _H1_RE.match(line)
            if match:
                title = " ".join(match.group(1).split())
                if filename in titles and titles[filename] != title:
                    raise ValueError(f"multiple document titles for {filename}")
                titles[filename] = title
    missing = sorted({c["filename"] for c in chunks} - set(titles))
    if missing:
        raise ValueError(f"documents without H1 title metadata: {missing}")
    return titles


def section_hierarchy(text: str) -> list[str]:
    """Markdown H2-H6 hierarchy entries present inside a chunk."""
    stack: list[tuple[int, str]] = []
    entries: list[str] = []
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if not match:
            continue
        level = len(match.group(1))
        title = " ".join(match.group(2).split())
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        entries.append(" > ".join(f"H{lv}: {name}" for lv, name in stack))
    return entries


def build_chunk_metadata(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    titles = document_titles(chunks)
    metadata = []
    for chunk in chunks:
        filename = chunk["filename"]
        metadata.append({
            "filename": filename,
            "chunk_id": chunk["chunk_id"],
            "doc_title": titles[filename],
            "section_hierarchy": section_hierarchy(chunk["text"]),
        })
    return metadata


def metadata_prefix(meta: dict[str, Any], variant: str) -> str:
    if variant == "current":
        return ""
    if variant not in METADATA_VARIANTS:
        raise ValueError(f"unknown metadata variant: {variant}")
    lines: list[str] = []
    if variant in ("title", "title+headings"):
        lines.append(f"Document title: {meta['doc_title']}")
    if variant in ("headings", "title+headings"):
        hierarchy = meta["section_hierarchy"]
        lines.append("Section hierarchy: " +
                     (" | ".join(hierarchy) if hierarchy else "(none)"))
    return "\n".join(lines)


def reranker_input_text(meta: dict[str, Any], text: str, variant: str) -> str:
    """Enriched representation used ONLY as cross-encoder input."""
    prefix = metadata_prefix(meta, variant)
    if not prefix:
        return text
    return prefix + "\n\n" + text


def reranker_inputs(chunks: Sequence[dict[str, Any]],
                    metadata: Sequence[dict[str, Any]],
                    indices: Sequence[int], variant: str) -> list[str]:
    return [reranker_input_text(metadata[i], chunks[i]["text"], variant)
            for i in indices]


# ---------------------------------------------------------------------------
# Context / evidence metrics
# ---------------------------------------------------------------------------

def parse_context_blocks(context: str) -> list[dict[str, Any]]:
    """Parse the exact format_context output into source-attributed blocks."""
    header = re.compile(r"\[Source (\d+)\] File: (.+?) \| Chunk: (.+?)\n")
    matches = list(header.finditer(context))
    blocks: list[dict[str, Any]] = []
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(context)
        body = context[match.end():end]
        if position + 1 < len(matches) and body.endswith("\n\n"):
            body = body[:-2]
        blocks.append({
            "source": int(match.group(1)),
            "filename": Path(match.group(2).strip()).name,
            "chunk_id": match.group(3).strip(),
            "text": body,
        })
    return blocks


def context_coverage(expected_passages: Sequence[dict[str, Any]],
                     context: str) -> dict[str, Any]:
    """Passage proof checked in the actual transmitted context text only."""
    blocks = parse_context_blocks(context)
    details = []
    for passage in expected_passages:
        filename = Path(passage["source_file"]).name
        texts = [normalize_text(b["text"]) for b in blocks
                 if b["filename"] == filename]
        for phrase in passage["required_passages"]:
            needle = normalize_text(phrase)
            details.append({
                "source_file": passage["source_file"],
                "required_passage": phrase,
                "found": any(needle in text for text in texts),
            })
    if not details:
        raise ValueError("no passage labels")
    matched = sum(1 for d in details if d["found"])
    return {"matched": matched, "expected": len(details),
            "recall": matched / len(details), "details": details}


def chunk_coverage(expected_passages: Sequence[dict[str, Any]],
                   chunks: Sequence[dict[str, Any]],
                   indices: Sequence[int]) -> dict[str, Any]:
    """Project coverage definition over selected chunk originals."""
    selected = [dict(chunks[i], index=int(i)) for i in indices]
    details = []
    for passage in expected_passages:
        filename = Path(passage["source_file"]).name
        texts = [normalize_text(c["text"]) for c in selected
                 if c["filename"] == filename]
        for phrase in passage["required_passages"]:
            details.append({
                "source_file": passage["source_file"],
                "required_passage": phrase,
                "found": any(normalize_text(phrase) in text for text in texts),
            })
    matched = sum(1 for d in details if d["found"])
    return {"matched": matched, "expected": len(details),
            "recall": matched / len(details), "details": details}


def relevant_chunk_indices(expected_passages: Sequence[dict[str, Any]],
                           chunks: Sequence[dict[str, Any]]) -> set[int]:
    """Binary relevant chunk ids from literal passage presence (no chunk ids)."""
    relevant: set[int] = set()
    for passage in expected_passages:
        filename = Path(passage["source_file"]).name
        for phrase in passage["required_passages"]:
            needle = normalize_text(phrase)
            for index, chunk in enumerate(chunks):
                if chunk["filename"] != filename:
                    continue
                if needle in normalize_text(chunk["text"]):
                    relevant.add(index)
    if not relevant:
        raise ValueError("no relevant chunks derivable from expected passages")
    return relevant


def rank_metrics(case_id: str, ranked_indices: Sequence[int],
                 relevant: Iterable[int], *, k: int) -> dict[str, float]:
    """Reuse Evaluation Framework v2 binary retrieval metric definitions."""
    from evaluation_framework.contracts import (
        JudgmentStatus, RetrievalResult, RetrievalStage)
    from evaluation_framework.retrieval import compute_retrieval_metrics
    items = []
    for rank, index in enumerate(ranked_indices, start=1):
        items.append({
            "doc_id": str(int(index)),
            "rank": rank,
            "score": None,
            "corpus_index": int(index),
            "chunk_id": None,
        })
    result = RetrievalResult(stage=RetrievalStage.RERANKING,
                             case_id=case_id, items=items, params=None)
    metrics = compute_retrieval_metrics(
        result, {str(int(i)) for i in relevant}, k=k,
        judgments=JudgmentStatus.PARTIAL)
    out = {}
    for name in ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"):
        value = getattr(metrics, name)
        out[name] = float(value.value) if value.value is not None else None
    out["judgments"] = metrics.judgments.value
    return out


# ---------------------------------------------------------------------------
# Cache with input-sensitive keys
# ---------------------------------------------------------------------------

class ArtifactCache:
    def __init__(self, cache_dir: Path, enabled: bool = True):
        self.dir = Path(cache_dir)
        self.enabled = enabled
        self.stats: dict[str, Counter] = defaultdict(Counter)
        self.compute_ms: dict[str, float] = defaultdict(float)

    def key(self, namespace: str, payload: dict[str, Any]) -> str:
        return sha256_canonical({
            "schema": 1,
            "namespace": namespace,
            "payload": payload,
        })

    def path_for(self, namespace: str, key: str) -> Path:
        return self.dir / f"{namespace}_{key}.json"

    def get(self, namespace: str, payload: dict[str, Any]) -> Any | None:
        key = self.key(namespace, payload)
        if not self.enabled:
            self.stats[namespace]["disabled"] += 1
            return None
        path = self.path_for(namespace, key)
        if not path.exists():
            self.stats[namespace]["miss"] += 1
            return None
        stored = load_json(path)
        if stored.get("key") != key or stored.get("namespace") != namespace:
            raise ValueError(f"corrupt cache entry {path}")
        self.stats[namespace]["hit"] += 1
        return stored["value"]

    def put(self, namespace: str, payload: dict[str, Any], value: Any) -> None:
        key = self.key(namespace, payload)
        if not self.enabled:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(namespace, key)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "schema": 1,
            "namespace": namespace,
            "key": key,
            "payload": payload,
            "value": value,
        }, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        self.stats[namespace]["write"] += 1

    def cached_call(self, namespace: str, payload: dict[str, Any],
                    compute: Callable[[], Any]) -> Any:
        cached = self.get(namespace, payload)
        if cached is not None:
            return cached
        started = time.perf_counter()
        value = compute()
        self.compute_ms[namespace] += (time.perf_counter() - started) * 1000.0
        self.put(namespace, payload, value)
        return value


def embedding_key_payload(texts: Sequence[str]) -> dict[str, Any]:
    return {
        "model": EMBEDDING_MODEL,
        "model_signature": model_signature(),
        "normalize_embeddings": True,
        "texts_sha256": sha256_canonical(list(texts)),
        "n_texts": len(texts),
    }


def candidate_key_payload(query: str) -> dict[str, Any]:
    return {
        "query": query,
        "corpus_canonical_sha256": EXPECTED_CORPUS_CANONICAL_SHA256,
        "corpus_file_sha256": EXPECTED_FILE_SHA256["data/chunks_geo_d.json"],
        "model_signature": model_signature(),
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "bm25_top_k": BM25_TOP_K,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "bm25_tokenization": "words_regex",
        "semantic_top_k": SEMANTIC_TOP_K,
        "heading_top_k": HEADING_TOP_K,
        "heading_scoring": "retriever_expanded.heading_scores",
        "candidate_fusion": "semantic_then_bm25_then_heading_dedup",
    }


def rerank_key_payload(query: str, candidate_indices: Sequence[int],
                       input_texts: Sequence[str], variant: str) -> dict[str, Any]:
    return {
        "query": query,
        "candidate_indices": [int(i) for i in candidate_indices],
        "representation": variant,
        "input_texts_sha256": sha256_canonical(list(input_texts)),
        "n_inputs": len(input_texts),
        "reranker_model": RERANKER_MODEL,
        "model_signature": model_signature(),
    }


# ---------------------------------------------------------------------------
# Models / artifact generation
# ---------------------------------------------------------------------------

def load_models():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from evaluations.retrieval_experiment import load_retrieval_engines
    return load_retrieval_engines()


def get_encoding():
    import tiktoken
    return tiktoken.get_encoding(TOKEN_ENCODING)


class RetrievalArtifacts:
    """Builds/reuses cached baseline candidates and rerank scores."""

    def __init__(self, chunks: Sequence[dict[str, Any]], cache: ArtifactCache,
                 embedding_model=None, reranker=None, encoding=None):
        from operator_runtime.geo_candidate import format_context
        from operator_runtime.retriever_expanded import (
            headings, heading_scores, words)
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.metadata = build_chunk_metadata(chunks)
        self.cache = cache
        self._embedding_model = embedding_model
        self._reranker = reranker
        self.encoding = encoding or get_encoding()
        self.format_context = format_context
        self.words = words
        self.headings = headings
        self.heading_scores = heading_scores
        self.headers = [headings(c["text"]) for c in chunks]
        self._bm25 = None
        self._corpus_matrix = None
        self.BM25Okapi = BM25Okapi

    def _ensure_models(self):
        if self._embedding_model is None or self._reranker is None:
            emb, rer = load_models()
            if self._embedding_model is None:
                self._embedding_model = emb
            if self._reranker is None:
                self._reranker = rer
        return self._embedding_model, self._reranker

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def corpus_matrix(self) -> np.ndarray:
        if self._corpus_matrix is not None:
            return self._corpus_matrix
        texts = [c["text"] for c in self.chunks]
        payload = embedding_key_payload(texts)
        cached = self.cache.get("embeddings", payload)
        if cached is None:
            emb, _ = self._ensure_models()
            started = time.perf_counter()
            matrix = np.asarray(
                emb.encode(texts, normalize_embeddings=True), dtype=np.float32)
            self.cache.compute_ms["embeddings"] += (
                time.perf_counter() - started) * 1000.0
            self.cache.put("embeddings", payload, matrix.tolist())
        else:
            matrix = np.asarray(cached, dtype=np.float32)
        self._corpus_matrix = matrix
        return matrix

    def bm25(self):
        if self._bm25 is None:
            texts = [self.words(c["text"]) for c in self.chunks]
            self._bm25 = self.BM25Okapi(
                texts, k1=BM25_K1, b=BM25_B)
        return self._bm25

    def query_embedding(self, query: str) -> np.ndarray:
        payload = embedding_key_payload([query])
        cached = self.cache.get("embeddings", payload)
        if cached is None:
            emb, _ = self._ensure_models()
            started = time.perf_counter()
            vector = np.asarray(
                emb.encode(query, normalize_embeddings=True),
                dtype=np.float32).tolist()
            self.cache.compute_ms["embeddings"] += (
                time.perf_counter() - started) * 1000.0
            self.cache.put("embeddings", payload, vector)
        else:
            vector = cached
        return np.asarray(vector, dtype=np.float32)

    def candidates(self, query: str) -> dict[str, Any]:
        payload = candidate_key_payload(query)
        cached = self.cache.get("candidates", payload)
        if cached is not None:
            return cached
        started = time.perf_counter()
        matrix = self.corpus_matrix()
        qvec = self.query_embedding(query)
        semantic = matrix @ qvec
        bm25 = self.bm25()
        lexical = bm25.get_scores(self.words(query))
        heading = self.heading_scores(query, self.headers)
        sem_top = np.argsort(semantic)[-SEMANTIC_TOP_K:][::-1].tolist()
        bm25_top = np.argsort(lexical)[-BM25_TOP_K:][::-1].tolist()
        heading_top = [
            int(i) for i in np.argsort(heading)[-HEADING_TOP_K:][::-1]
            if heading[i] > 0]
        ids = list(dict.fromkeys(
            [int(i) for i in sem_top] +
            [int(i) for i in bm25_top] +
            [int(i) for i in heading_top]))
        value = {
            "query": query,
            "semantic_scores": [float(x) for x in semantic],
            "bm25_scores": [float(x) for x in lexical],
            "heading_scores": [float(x) for x in heading],
            "semantic_top": [int(i) for i in sem_top],
            "bm25_top": [int(i) for i in bm25_top],
            "heading_top": [int(i) for i in heading_top],
            "candidate_indices": ids,
        }
        self.cache.compute_ms["candidates"] += (
            time.perf_counter() - started) * 1000.0
        self.cache.put("candidates", payload, value)
        return value

    def rerank_scores(self, query: str, candidate_indices: Sequence[int],
                      variant: str = "current") -> list[float]:
        inputs = reranker_inputs(
            self.chunks, self.metadata, candidate_indices, variant)
        payload = rerank_key_payload(
            query, candidate_indices, inputs, variant)
        cached = self.cache.get("rerank_scores", payload)
        if cached is not None:
            return [float(x) for x in cached]
        _, reranker = self._ensure_models()
        started = time.perf_counter()
        raw = np.asarray(
            reranker.predict([(query, text) for text in inputs])
        ).reshape(-1)
        if len(raw) != len(candidate_indices) or not np.isfinite(raw).all():
            raise ValueError("invalid reranking result")
        scores = [float(x) for x in raw]
        self.cache.compute_ms["rerank_scores"] += (
            time.perf_counter() - started) * 1000.0
        self.cache.put("rerank_scores", payload, scores)
        return scores

    def result_row(self, index: int, artifact: dict[str, Any],
                   rerank_score: float) -> dict[str, Any]:
        return {
            **self.chunks[index],
            "index": int(index),
            "semantic_score": float(artifact["semantic_scores"][index]),
            "bm25_score": float(artifact["bm25_scores"][index]),
            "rerank_score": float(rerank_score),
            "heading_bonus": 0.0,
        }

    def ranked(self, artifact: dict[str, Any],
               scores: Sequence[float]) -> list[tuple[int, float]]:
        pairs = [(int(i), float(s)) for i, s in
                 zip(artifact["candidate_indices"], scores)]
        return sorted(pairs, key=lambda pair: -pair[1])

    def select(self, artifact: dict[str, Any],
               ranked: Sequence[tuple[int, float]], *,
               budget: int, final_context_k: int,
               count_fn: Callable[[str], int] | None = None,
               collect_decisions: bool = False) -> dict[str, Any]:
        count = count_fn or self.count
        top: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for rank, (index, score) in enumerate(ranked, start=1):
            row = self.result_row(index, artifact, score)
            if len(top) >= final_context_k:
                if collect_decisions:
                    decisions.append({
                        "rank": rank, "index": index,
                        "decision": "not_reached_k_full"})
                break
            candidate_context = self.format_context(top + [row])
            tokens_if_added = count(candidate_context)
            if tokens_if_added <= budget:
                top.append(row)
                if collect_decisions:
                    decisions.append({
                        "rank": rank, "index": index,
                        "decision": "selected",
                        "tokens_if_added": tokens_if_added,
                        "rerank_score": float(score)})
            else:
                skipped.append({
                    "rank": rank, "index": index,
                    "tokens_if_added": tokens_if_added,
                    "reason": "budget_exceeded"})
                if collect_decisions:
                    decisions.append({
                        "rank": rank, "index": index,
                        "decision": "skipped_budget",
                        "tokens_if_added": tokens_if_added,
                        "rerank_score": float(score)})
            if len(top) >= final_context_k:
                break
        context = self.format_context(top)
        tokens = count(context)
        return {
            "top_results": top,
            "selected_indices": [int(r["index"]) for r in top],
            "context": context,
            "context_tokens": tokens,
            "skipped": skipped,
            "decisions": decisions,
        }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_selection(case_row: dict[str, Any], chunks: Sequence[dict[str, Any]],
                       selection: dict[str, Any],
                       reranked_indices: Sequence[int],
                       rerank_scores: Sequence[float]) -> dict[str, Any]:
    expected = case_row["expected_passages"]
    relevant = relevant_chunk_indices(expected, chunks)
    cov = context_coverage(expected, selection["context"])
    selected_cov = chunk_coverage(expected, chunks, selection["selected_indices"])
    selected_metrics = rank_metrics(
        case_row["case_id"], selection["selected_indices"], relevant, k=6)
    rerank_metrics_4 = rank_metrics(
        case_row["case_id"], reranked_indices, relevant, k=4)
    rerank_metrics_6 = rank_metrics(
        case_row["case_id"], reranked_indices, relevant, k=6)
    rerank_cov_4 = chunk_coverage(
        expected, chunks, [i for i in reranked_indices[:4]])
    rerank_cov_6 = chunk_coverage(
        expected, chunks, [i for i in reranked_indices[:6]])
    return {
        "case_id": case_row["case_id"],
        "selected_indices": selection["selected_indices"],
        "context_tokens": selection["context_tokens"],
        "skipped_count": len(selection["skipped"]),
        "evidence_matched": cov["matched"],
        "evidence_expected": cov["expected"],
        "evidence_recall": cov["recall"],
        "complete_coverage": cov["matched"] == cov["expected"],
        "selected_chunk_evidence_matched": selected_cov["matched"],
        "proof_lost_by_truncation": (
            selected_cov["matched"] > cov["matched"]),
        "evidence_details": cov["details"],
        "chunk_selected_metrics": {
            "recall_at_6": selected_metrics["recall_at_k"],
            "mrr": selected_metrics["mrr"],
            "ndcg_at_6": selected_metrics["ndcg_at_k"],
        },
        "reranked_metrics": {
            "evidence_recall_at_4": {
                "matched": rerank_cov_4["matched"],
                "expected": rerank_cov_4["expected"],
                "recall": rerank_cov_4["recall"]},
            "evidence_recall_at_6": {
                "matched": rerank_cov_6["matched"],
                "expected": rerank_cov_6["expected"],
                "recall": rerank_cov_6["recall"]},
            "chunk_recall_at_4": rerank_metrics_4["recall_at_k"],
            "chunk_mrr": rerank_metrics_4["mrr"],
            "chunk_ndcg_at_4": rerank_metrics_4["ndcg_at_k"],
            "chunk_recall_at_6": rerank_metrics_6["recall_at_k"],
            "chunk_ndcg_at_6": rerank_metrics_6["ndcg_at_k"],
        },
        "relevant_chunk_indices": sorted(relevant),
    }


def aggregate_case_results(per_case: Sequence[dict[str, Any]]) -> dict[str, Any]:
    expected = sum(c["evidence_expected"] for c in per_case)
    matched = sum(c["evidence_matched"] for c in per_case)
    complete = sum(1 for c in per_case if c["complete_coverage"])
    tokens = [c["context_tokens"] for c in per_case]
    def mean_metric(path: Sequence[str]) -> float:
        values = []
        for case in per_case:
            value: Any = case
            for key in path:
                value = value[key]
            values.append(float(value))
        return sum(values) / len(values)
    return {
        "cases": len(per_case),
        "expected_passages": expected,
        "evidence_matched": matched,
        "evidence_recall_micro": matched / expected if expected else None,
        "evidence_recall_macro": (
            sum(c["evidence_recall"] for c in per_case) / len(per_case)),
        "complete_coverage_cases": complete,
        "complete_coverage_rate": complete / len(per_case),
        "context_tokens_total": sum(tokens),
        "context_tokens_mean": sum(tokens) / len(tokens),
        "context_tokens_max": max(tokens),
        "context_tokens_min": min(tokens),
        "proof_lost_by_truncation_cases": sum(
            1 for c in per_case if c["proof_lost_by_truncation"]),
        "final_chunk_mrr_mean": mean_metric(
            ("chunk_selected_metrics", "mrr")),
        "final_chunk_ndcg_at_6_mean": mean_metric(
            ("chunk_selected_metrics", "ndcg_at_6")),
        "reranked_evidence_recall_at_4_micro": (
            sum(c["reranked_metrics"]["evidence_recall_at_4"]["matched"]
                for c in per_case) / expected),
        "reranked_evidence_recall_at_6_micro": (
            sum(c["reranked_metrics"]["evidence_recall_at_6"]["matched"]
                for c in per_case) / expected),
        "reranked_chunk_recall_at_4_mean": mean_metric(
            ("reranked_metrics", "chunk_recall_at_4")),
        "reranked_chunk_mrr_mean": mean_metric(
            ("reranked_metrics", "chunk_mrr")),
        "reranked_chunk_ndcg_at_4_mean": mean_metric(
            ("reranked_metrics", "chunk_ndcg_at_4")),
        "reranked_chunk_ndcg_at_6_mean": mean_metric(
            ("reranked_metrics", "chunk_ndcg_at_6")),
    }


def compare_to_baseline(baseline_cases: Sequence[dict[str, Any]],
                        candidate_cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = {c["case_id"]: c for c in baseline_cases}
    cand = {c["case_id"]: c for c in candidate_cases}
    if list(base) != list(cand):
        raise ValueError("case cohort order/identity mismatch")
    improved, regressed, unchanged = [], [], []
    regressed_tokens = []
    for cid in base:
        b, c = base[cid], cand[cid]
        entry = {
            "case_id": cid,
            "baseline_matched": b["evidence_matched"],
            "candidate_matched": c["evidence_matched"],
            "expected": b["evidence_expected"],
            "baseline_tokens": b["context_tokens"],
            "candidate_tokens": c["context_tokens"],
            "baseline_complete": b["complete_coverage"],
            "candidate_complete": c["complete_coverage"],
            "baseline_selected": b["selected_indices"],
            "candidate_selected": c["selected_indices"],
        }
        if c["evidence_matched"] > b["evidence_matched"]:
            improved.append(entry)
        elif c["evidence_matched"] < b["evidence_matched"]:
            regressed.append(entry)
        else:
            unchanged.append(entry)
        if c["context_tokens"] > b["context_tokens"]:
            regressed_tokens.append(entry)
    return {
        "improved_cases": improved,
        "regressed_cases": regressed,
        "unchanged_cases": unchanged,
        "counts": {
            "improved": len(improved),
            "regressed": len(regressed),
            "unchanged": len(unchanged),
            "total": len(base),
        },
        "token_increase_cases": len(regressed_tokens),
    }


# ---------------------------------------------------------------------------
# Baseline artifacts, grid A, metadata B
# ---------------------------------------------------------------------------

def evaluate_config_from_artifacts(
        artifacts: RetrievalArtifacts, cohort: dict[str, Any], *,
        budget: int, final_context_k: int, variant: str = "current",
        rerank_scores_by_case: dict[str, list[float]] | None = None,
        collect_decisions: bool = False) -> dict[str, Any]:
    rows = [r for r in cohort["rows"] if r["evaluable"]]
    per_case = []
    for row in rows:
        cid = row["case_id"]
        query = row["knowledge_questions"][0]
        artifact = artifacts.candidates(query)
        if rerank_scores_by_case is not None:
            scores = rerank_scores_by_case[cid]
        else:
            scores = artifacts.rerank_scores(
                query, artifact["candidate_indices"], variant)
        ranked_pairs = artifacts.ranked(artifact, scores)
        ranked_indices = [i for i, _ in ranked_pairs]
        selection = artifacts.select(
            artifact, ranked_pairs, budget=budget,
            final_context_k=final_context_k,
            collect_decisions=collect_decisions)
        evaluated = evaluate_selection(
            row, artifacts.chunks, selection, ranked_indices, scores)
        evaluated["decisions"] = selection["decisions"]
        evaluated["skipped"] = selection["skipped"]
        per_case.append(evaluated)
    return {
        "config_id": (f"{variant}_b{budget}_k{final_context_k}"),
        "budget": budget,
        "final_context_k": final_context_k,
        "reranker_representation": variant,
        "per_case": per_case,
        "aggregate": aggregate_case_results(per_case),
    }


def run_grid_a(artifacts: RetrievalArtifacts,
               cohort: dict[str, Any], *,
               require_baseline_reproduction: bool = True) -> dict[str, Any]:
    rows = [r for r in cohort["rows"] if r["evaluable"]]
    # Pre-load candidates and baseline rerank scores once; all grid cells
    # reuse the exact same candidates and scores.
    artifacts_by_case: dict[str, dict[str, Any]] = {}
    scores_by_case: dict[str, list[float]] = {}
    for row in rows:
        cid = row["case_id"]
        query = row["knowledge_questions"][0]
        artifact = artifacts.candidates(query)
        scores = artifacts.rerank_scores(
            query, artifact["candidate_indices"], "current")
        artifacts_by_case[cid] = artifact
        scores_by_case[cid] = scores

    configs = []
    for budget in BUDGETS:
        for k in K_VALUES:
            per_case = []
            for row in rows:
                cid = row["case_id"]
                artifact = artifacts_by_case[cid]
                scores = scores_by_case[cid]
                ranked_pairs = artifacts.ranked(artifact, scores)
                ranked_indices = [i for i, _ in ranked_pairs]
                selection = artifacts.select(
                    artifact, ranked_pairs, budget=budget,
                    final_context_k=k)
                per_case.append(evaluate_selection(
                    row, artifacts.chunks, selection, ranked_indices, scores))
            config = {
                "config_id": f"baseline_rerank_b{budget}_k{k}",
                "family": "A_budget_and_k",
                "budget": budget,
                "final_context_k": k,
                "reranker_representation": "current",
                "reuses_baseline_candidates": True,
                "reuses_baseline_rerank_scores": True,
                "per_case": per_case,
                "aggregate": aggregate_case_results(per_case),
            }
            configs.append(config)
    by_key = {(c["budget"], c["final_context_k"]): c for c in configs}
    baseline = by_key[(BASELINE_BUDGET, BASELINE_K)]
    if require_baseline_reproduction and (
            baseline["aggregate"]["evidence_matched"] != 86 or
            baseline["aggregate"]["expected_passages"] != 94):
        raise ValueError(
            "baseline reproduction mismatch on evaluable cohort: "
            f"{baseline['aggregate']['evidence_matched']}/"
            f"{baseline['aggregate']['expected_passages']} != 86/94")
    return {
        "cells": configs,
        "baseline_config_id": baseline["config_id"],
        "score_reuse_note": (
            "All 16 cells reuse identical baseline candidates and baseline "
            "cross-encoder scores; only budget/final_context_k selection changes."),
    }


def diagnose_residual_cases(artifacts: RetrievalArtifacts,
                            cohort: dict[str, Any],
                            cases: Sequence[str] = (
                                "GEO2-DEV-R06", "GEO2-DEV-R14",
                                "GEO2-DEV-R16")) -> dict[str, Any]:
    lookup = {r["case_id"]: r for r in cohort["rows"]}
    output = {}
    for cid in cases:
        row = lookup[cid]
        query = row["knowledge_questions"][0]
        artifact = artifacts.candidates(query)
        scores = artifacts.rerank_scores(
            query, artifact["candidate_indices"], "current")
        ranked_pairs = artifacts.ranked(artifact, scores)
        ranked_indices = [i for i, _ in ranked_pairs]
        selection = artifacts.select(
            artifact, ranked_pairs, budget=BASELINE_BUDGET,
            final_context_k=BASELINE_K, collect_decisions=True)
        cov = context_coverage(row["expected_passages"], selection["context"])
        relevant = sorted(relevant_chunk_indices(
            row["expected_passages"], artifacts.chunks))
        expected_sources = {
            Path(p["source_file"]).name for p in row["expected_passages"]}
        expected_chunk_details = []
        for index in sorted(set(relevant)):
            chunk = artifacts.chunks[index]
            passages_present = [
                phrase for passage in row["expected_passages"]
                if Path(passage["source_file"]).name == chunk["filename"]
                for phrase in passage["required_passages"]
                if normalize_text(phrase) in normalize_text(chunk["text"])]
            sem = artifact["semantic_scores"]
            lex = artifact["bm25_scores"]
            hs = artifact["heading_scores"]
            def rank_in(vector, idx):
                ordered = np.argsort(np.asarray(vector))[::-1].tolist()
                return ordered.index(idx) + 1, float(vector[idx])
            heading_rank, heading_score = rank_in(hs, index)
            heading_eligible = (
                index in artifact["heading_top"])
            sem_rank, sem_score = rank_in(sem, index)
            lex_rank, lex_score = rank_in(lex, index)
            rerank_rank = ranked_indices.index(index) + 1 if index in ranked_indices else None
            rerank_score = next(
                (s for i, s in ranked_pairs if i == index), None)
            row_obj = artifacts.result_row(
                index, artifact,
                rerank_score if rerank_score is not None else 0.0)
            single_tokens = artifacts.count(
                artifacts.format_context([row_obj]))
            selection_decision = next(
                (d for d in selection["decisions"]
                 if d["index"] == index), None)
            expected_chunk_details.append({
                "index": index,
                "filename": chunk["filename"],
                "chunk_id": chunk["chunk_id"],
                "passages_present_in_chunk": passages_present,
                "n_passages_present": len(passages_present),
                "in_semantic_top10": index in artifact["semantic_top"],
                "semantic_rank_full_corpus": sem_rank,
                "semantic_score": sem_score,
                "in_bm25_top10": index in artifact["bm25_top"],
                "bm25_rank_full_corpus": lex_rank,
                "bm25_score": lex_score,
                "in_heading_top6": heading_eligible,
                "heading_rank_full_corpus": heading_rank,
                "heading_score": heading_score,
                "in_union_candidates": index in artifact["candidate_indices"],
                "candidate_union_position": (
                    artifact["candidate_indices"].index(index) + 1
                    if index in artifact["candidate_indices"] else None),
                "rerank_rank": rerank_rank,
                "rerank_score": rerank_score,
                "single_chunk_context_tokens": single_tokens,
                "selection_decision": selection_decision,
            })
        output[cid] = {
            "question": row["question"],
            "query_used": query,
            "expected_source_files": sorted(expected_sources),
            "relevant_chunk_indices_from_passages": relevant,
            "expected_chunk_details": expected_chunk_details,
            "candidate_count": len(artifact["candidate_indices"]),
            "candidate_indices": artifact["candidate_indices"],
            "semantic_top10": artifact["semantic_top"],
            "bm25_top10": artifact["bm25_top"],
            "heading_top6": artifact["heading_top"],
            "reranked_indices": ranked_indices,
            "rerank_scores_ranked": [float(s) for _, s in ranked_pairs],
            "selection_decisions": selection["decisions"],
            "selected_indices": selection["selected_indices"],
            "context_tokens": selection["context_tokens"],
            "context": selection["context"],
            "context_coverage": cov,
            "proof_in_final_context": cov["matched"] == cov["expected"],
            "matched_in_final_context": cov["matched"],
            "expected_passages_total": cov["expected"],
        }
    return output


def baseline_consistency_report(artifacts: RetrievalArtifacts,
                                cohort: dict[str, Any],
                                baseline_result: dict[str, Any]) -> dict[str, Any]:
    """Compare reproduced baseline to saved report / ablation artifacts."""
    ablation = load_json(ABLATION_V2)
    ablation_by = {c["case_id"]: c for c in ablation["cases"]}
    per_case = {c["case_id"]: c for c in baseline_result["per_case"]}
    coverage_matches = 0
    selection_matches = 0
    token_matches = 0
    mismatch_details = []
    rows = [r for r in cohort["rows"] if r["evaluable"]]
    for row in rows:
        cid = row["case_id"]
        ours = per_case[cid]
        stored_cov = row["stored_report"]["retrieval_coverage"] or {}
        if (ours["evidence_matched"] == stored_cov.get("matched")
                and ours["evidence_expected"] == stored_cov.get("expected")):
            coverage_matches += 1
        stored_top = row["stored_report"]["top_results"]
        stored_indices = [t["index"] for t in stored_top]
        if ours["selected_indices"] == stored_indices:
            selection_matches += 1
        if ours["context_tokens"] == row["stored_report"]["context_tokens"]:
            token_matches += 1
        if cid in ablation_by:
            ab = ablation_by[cid]["configurations"]["expanded"]
            ab_indices = [x["index"] for x in ab["retrieved"]]
            ab_matched = ab["coverage"]["matched"]
            ab_expected = ab["coverage"]["expected"]
            if (ours["selected_indices"] != ab_indices or
                    ours["context_tokens"] != ab["tokens"] or
                    ours["evidence_matched"] != ab_matched or
                    ours["evidence_expected"] != ab_expected):
                mismatch_details.append({
                    "case_id": cid, "kind": "ablation_expanded_mismatch",
                    "ours_selected": ours["selected_indices"],
                    "ablation_selected": ab_indices,
                    "ours_tokens": ours["context_tokens"],
                    "ablation_tokens": ab["tokens"]})
        if row["source_report"] == "repair-expanded-v2":
            if (ours["selected_indices"] != stored_indices or
                    ours["context_tokens"] != row["stored_report"]["context_tokens"]):
                mismatch_details.append({
                    "case_id": cid, "kind": "v2_row_selection_mismatch",
                    "ours_selected": ours["selected_indices"],
                    "stored_selected": stored_indices,
                    "ours_tokens": ours["context_tokens"],
                    "stored_tokens": row["stored_report"]["context_tokens"]})
    return {
        "evaluable_cases": len(rows),
        "coverage_matches_saved_merged_report": coverage_matches,
        "selection_matches_saved_report_rows": selection_matches,
        "token_matches_saved_report_rows": token_matches,
        "ablation_expanded_cases_checked": sum(
            1 for row in rows if row["case_id"] in ablation_by),
        "ablation_expanded_mismatches": mismatch_details,
        "note": (
            "Saved merged report mixes v1 rows (base Retriever top-5/5, no "
            "heading) and repaired v2 rows (ExpandedRetriever top-10/10/6); "
            "coverage agreement is the baseline reproduction criterion, while "
            "selection differences on v1 rows reflect that retriever-version "
            "difference. All cells of this harness use ExpandedRetriever."),
    }


def run_metadata_ablation(artifacts: RetrievalArtifacts,
                          cohort: dict[str, Any],
                          retained_configs: Sequence[tuple[int, int]]
                          ) -> dict[str, Any]:
    rows = [r for r in cohort["rows"] if r["evaluable"]]
    variants_results: dict[str, Any] = {}
    for budget, k in retained_configs:
        for variant in METADATA_VARIANTS:
            per_case = []
            for row in rows:
                cid = row["case_id"]
                query = row["knowledge_questions"][0]
                artifact = artifacts.candidates(query)
                scores = artifacts.rerank_scores(
                    query, artifact["candidate_indices"], variant)
                ranked_pairs = artifacts.ranked(artifact, scores)
                ranked_indices = [i for i, _ in ranked_pairs]
                selection = artifacts.select(
                    artifact, ranked_pairs, budget=budget,
                    final_context_k=k)
                evaluated = evaluate_selection(
                    row, artifacts.chunks, selection, ranked_indices, scores)
                per_case.append(evaluated)
            config_id = f"{variant}_b{budget}_k{k}"
            variants_results[config_id] = {
                "config_id": config_id,
                "family": "B_metadata_reranker_only",
                "budget": budget,
                "final_context_k": k,
                "reranker_representation": variant,
                "candidates_constant": True,
                "per_case": per_case,
                "aggregate": aggregate_case_results(per_case),
            }
    return {"configs": variants_results}


def metadata_input_truncation_stats(artifacts: RetrievalArtifacts,
                                    cohort: dict[str, Any], reranker,
                                    variant: str) -> dict[str, Any]:
    rows = [r for r in cohort["rows"] if r["evaluable"]]
    tokenizer = reranker.tokenizer
    lengths = []
    for row in rows:
        query = row["knowledge_questions"][0]
        artifact = artifacts.candidates(query)
        inputs = reranker_inputs(
            artifacts.chunks, artifacts.metadata,
            artifact["candidate_indices"], variant)
        for text in inputs:
            encoded = tokenizer(
                query, text, truncation=False, add_special_tokens=True)
            ids = encoded["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            lengths.append(len(ids))
    max_length = int(getattr(reranker, "max_seq_length", 512) or 512)
    return {
        "variant": variant,
        "pairs": len(lengths),
        "max_seq_length": max_length,
        "max_input_tokens": max(lengths) if lengths else 0,
        "pairs_exceeding_max_seq_length": sum(
            1 for x in lengths if x > max_length),
        "method": "reranker.tokenizer(query, input_text, truncation=False, add_special_tokens=True)",
    }


# ---------------------------------------------------------------------------
# Timed protocol (uncached real local path)
# ---------------------------------------------------------------------------

def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("no observations")
    if len(vals) == 1:
        return vals[0]
    rank = (len(vals) - 1) * q / 100.0
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def latency_summary(values: Sequence[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def parse_config_spec(spec: str) -> dict[str, Any]:
    # "<budget>x<k>:<variant>" e.g. 404x4:current
    left, variant = spec.split(":", 1)
    budget_text, k_text = left.lower().split("x", 1)
    budget, k = int(budget_text), int(k_text)
    if variant not in METADATA_VARIANTS:
        raise ValueError(f"unknown variant in config spec: {spec}")
    return {"config_id": f"{variant}_b{budget}_k{k}", "budget": budget,
            "final_context_k": k, "variant": variant}


def measure_latency(artifacts: RetrievalArtifacts,
                    cohort: dict[str, Any],
                    specs: Sequence[dict[str, Any]], *,
                    repeats: int = DEFAULT_REPEATS,
                    warmups: int = DEFAULT_WARMUPS) -> dict[str, Any]:
    """Uncached real local retrieval timing, identical protocol per config."""
    rows = [r for r in cohort["rows"] if r["evaluable"]]
    chunks = artifacts.chunks
    metadata = artifacts.metadata

    # Fresh load/index cost, measured once and reported separately.
    t0 = time.perf_counter()
    embedding_model, reranker = load_models()
    model_load_ms = (time.perf_counter() - t0) * 1000.0

    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    corpus_matrix = np.asarray(
        embedding_model.encode(texts, normalize_embeddings=True),
        dtype=np.float32)
    corpus_embedding_ms = (time.perf_counter() - t0) * 1000.0

    from operator_runtime.retriever_expanded import (
        headings, heading_scores, words)
    from rank_bm25 import BM25Okapi
    t0 = time.perf_counter()
    bm25 = BM25Okapi([words(t) for t in texts], k1=BM25_K1, b=BM25_B)
    bm25_index_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    headers = [headings(c["text"]) for c in chunks]
    header_extraction_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    encoding = get_encoding()
    tokenizer_load_ms = (time.perf_counter() - t0) * 1000.0

    setup = {
        "model_load_ms": model_load_ms,
        "corpus_embedding_ms": corpus_embedding_ms,
        "bm25_index_ms": bm25_index_ms,
        "header_extraction_ms": header_extraction_ms,
        "tokenizer_load_ms": tokenizer_load_ms,
        "total_load_and_index_ms": (
            model_load_ms + corpus_embedding_ms + bm25_index_ms +
            header_extraction_ms + tokenizer_load_ms),
    }

    from operator_runtime.geo_candidate import format_context

    def timed_query(row: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
        query = row["knowledge_questions"][0]
        variant = spec["variant"]
        budget = spec["budget"]
        k = spec["final_context_k"]
        start = time.perf_counter()
        t = time.perf_counter()
        qvec = np.asarray(
            embedding_model.encode(query, normalize_embeddings=True),
            dtype=np.float32)
        embed_ms = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        semantic = corpus_matrix @ qvec
        lexical = bm25.get_scores(words(query))
        heading = heading_scores(query, headers)
        sem_top = np.argsort(semantic)[-SEMANTIC_TOP_K:][::-1].tolist()
        bm25_top = np.argsort(lexical)[-BM25_TOP_K:][::-1].tolist()
        heading_top = [
            int(i) for i in np.argsort(heading)[-HEADING_TOP_K:][::-1]
            if heading[i] > 0]
        candidate_indices = list(dict.fromkeys(
            [int(i) for i in sem_top] +
            [int(i) for i in bm25_top] +
            [int(i) for i in heading_top]))
        candidate_ms = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        input_texts = reranker_inputs(
            chunks, metadata, candidate_indices, variant)
        raw = np.asarray(
            reranker.predict([(query, text) for text in input_texts])
        ).reshape(-1)
        if len(raw) != len(candidate_indices) or not np.isfinite(raw).all():
            raise ValueError("invalid reranking result")
        rerank_ms = (time.perf_counter() - t) * 1000.0
        t = time.perf_counter()
        ranked_pairs = sorted(
            [(int(i), float(s)) for i, s in zip(candidate_indices, raw)],
            key=lambda pair: -pair[1])
        top: list[dict[str, Any]] = []
        for index, score in ranked_pairs:
            if len(top) >= k:
                break
            row_obj = {
                **chunks[index],
                "index": int(index),
                "semantic_score": float(semantic[index]),
                "bm25_score": float(lexical[index]),
                "rerank_score": float(score),
                "heading_bonus": 0.0,
            }
            candidate_context = format_context(top + [row_obj])
            if len(encoding.encode(candidate_context)) <= budget:
                top.append(row_obj)
            if len(top) >= k:
                break
        context = format_context(top)
        tokens = len(encoding.encode(context))
        select_ms = (time.perf_counter() - t) * 1000.0
        total_ms = (time.perf_counter() - start) * 1000.0
        return {
            "case_id": row["case_id"],
            "total_ms": total_ms,
            "embed_ms": embed_ms,
            "candidate_stage_ms": candidate_ms,
            "rerank_ms": rerank_ms,
            "selection_and_tokenize_ms": select_ms,
            "selected_indices": [int(r["index"]) for r in top],
            "context_tokens": tokens,
        }

    config_results: dict[str, Any] = {}
    for spec in specs:
        # Explicit warm-up: full retrieval path on first case, discarded.
        for _ in range(warmups):
            timed_query(rows[0], spec)
        observations = []
        for repeat in range(repeats):
            for row in rows:
                obs = timed_query(row, spec)
                obs["repeat"] = repeat
                observations.append(obs)
        per_case_totals: dict[str, list[float]] = defaultdict(list)
        for obs in observations:
            per_case_totals[obs["case_id"]].append(obs["total_ms"])
        per_case_medians = [
            statistics.median(values)
            for _, values in sorted(per_case_totals.items())]
        totals = [obs["total_ms"] for obs in observations]
        config_results[spec["config_id"]] = {
            "budget": spec["budget"],
            "final_context_k": spec["final_context_k"],
            "variant": spec["variant"],
            "repeats": repeats,
            "warmups_discarded": warmups,
            "n_cases": len(rows),
            "n_observations": len(observations),
            "pooled_observations": latency_summary(totals),
            "per_case_median_distribution": latency_summary(per_case_medians),
            "stage_means_ms": {
                "embed": statistics.fmean(obs["embed_ms"] for obs in observations),
                "candidate_stage": statistics.fmean(
                    obs["candidate_stage_ms"] for obs in observations),
                "rerank": statistics.fmean(obs["rerank_ms"] for obs in observations),
                "selection_and_tokenize": statistics.fmean(
                    obs["selection_and_tokenize_ms"] for obs in observations),
            },
            "observations": observations,
        }
    return {
        "protocol": {
            "uncached": True,
            "models_loaded_once": True,
            "corpus_indexed_once_separately": True,
            "case_order": [r["case_id"] for r in rows],
            "repeats": repeats,
            "warmups_discarded_per_config": warmups,
            "timing_method": (
                "perf_counter wall-clock around full query path; percentile "
                "linear interpolation; pooled n=repeats*31 and per-case "
                "median distribution n=31; p95 with n=31 is fragile"),
            "hardware": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "python": platform.python_version(),
            },
            "config_order": [s["config_id"] for s in specs],
        },
        "setup_load_and_index_ms": setup,
        "configs": config_results,
    }


def pareto_frontier(configs: Sequence[dict[str, Any]],
                    dimensions: Sequence[tuple[str, str]]) -> list[str]:
    """Return non-dominated config ids.

    ``dimensions`` lists (key_path, direction) where direction is 'max' or
    'min'. No composite score is computed.
    """
    extracted = []
    for config in configs:
        values = {}
        for path, direction in dimensions:
            value: Any = config
            for part in path.split("."):
                value = value[part]
            values[path] = float(value) * (1.0 if direction == "max" else -1.0)
        extracted.append((config["config_id"], values))
    frontier = []
    for cid, values in extracted:
        dominated = False
        for other_id, other in extracted:
            if other_id == cid:
                continue
            if all(other[k] >= values[k] for k in values) and \
                    any(other[k] > values[k] for k in values):
                dominated = True
                break
        if not dominated:
            frontier.append(cid)
    return frontier


# ---------------------------------------------------------------------------
# CLI / output assembly
# ---------------------------------------------------------------------------


def parse_retained(text: str) -> list[tuple[int, int]]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        budget, k = part.lower().split("x", 1)
        out.append((int(budget), int(k)))
    return out


def write_comparison_table(output_dir: Path, grid: dict[str, Any],
                           metadata: dict[str, Any],
                           timings: dict[str, Any] | None) -> Path:
    header = (
        "| Config | Budget | K | Representation reranker | Preuves (micro) | "
        "Rappel macro | Couverture complete | MRR final | nDCG@6 final | "
        "Preuves rerank@4 | MRR rerank | Tokens moy. | Tokens total | "
        "Cas + / - / = vs baseline |")
    separator = "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    lines = [
        "# Comparaison des configurations (cohorte fige : 31 cas evaluables, 94 passages requis)",
        "",
        "Toutes les lignes utilisent la meme cohorte de 31 cas evaluables",
        "(H08 est non evaluable faute de plan sauvegarde et n'entre dans aucun",
        "denominateur de comparaison). Le rapport de reference 86/100 inclut",
        "H08 a 0/6 ; sur la cohorte evaluable la baseline vaut 86/94.",
        "Aucun score composite n'est calcule ; les frontieres de Pareto sont",
        "enregistrees dans results_detailed.json.",
        "",
        "## A - Budget et nombre de chunks (candidats et scores baseline reutilises)",
        "",
        header,
        separator,
    ]

    def add_row(c: dict[str, Any]) -> None:
        a = c["aggregate"]
        comparison = c.get("vs_baseline", {}).get("counts")
        delta = (f"{comparison['improved']} / {comparison['regressed']} / "
                 f"{comparison['unchanged']}" if comparison else "n/a")
        lines.append(
            f"| {c['config_id']} | {c['budget']} | {c['final_context_k']} | "
            f"{c['reranker_representation']} | "
            f"{a['evidence_matched']}/{a['expected_passages']} "
            f"({a['evidence_recall_micro']:.4f}) | "
            f"{a['evidence_recall_macro']:.4f} | "
            f"{a['complete_coverage_cases']}/{a['cases']} "
            f"({a['complete_coverage_rate']:.4f}) | "
            f"{a['final_chunk_mrr_mean']:.4f} | "
            f"{a['final_chunk_ndcg_at_6_mean']:.4f} | "
            f"{a['reranked_evidence_recall_at_4_micro']:.4f} | "
            f"{a['reranked_chunk_mrr_mean']:.4f} | "
            f"{a['context_tokens_mean']:.1f} | "
            f"{a['context_tokens_total']} | {delta} |")

    for cell in grid["cells"]:
        add_row(cell)
    lines.extend([
        "",
        "## B - Ablation metadonnees au reranking (candidats constants)",
        "",
        header,
        separator,
    ])
    for c in metadata["configs"].values():
        add_row(c)
    lines.append("")
    if timings:
        lines.extend([
            "## Latence locale mesuree (protocole non cache, identique)",
            "",
            "| Config | n obs. | p50 pooled ms | p95 pooled ms | n cas (medianes) | p50 medianes ms | p95 medianes ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cid, item in timings["configs"].items():
            lines.append(
                f"| {cid} | {item['n_observations']} | "
                f"{item['pooled_observations']['p50']:.2f} | "
                f"{item['pooled_observations']['p95']:.2f} | "
                f"{item['per_case_median_distribution']['n']} | "
                f"{item['per_case_median_distribution']['p50']:.2f} | "
                f"{item['per_case_median_distribution']['p95']:.2f} |")
        lines.append("")
        setup = timings["setup_load_and_index_ms"]
        lines.append(
            "Cout ponctuel hors latence par requete: chargement modeles "
            f"{setup['model_load_ms']:.1f} ms, embeddings corpus "
            f"{setup['corpus_embedding_ms']:.1f} ms, index BM25 "
            f"{setup['bm25_index_ms']:.1f} ms, en-tetes "
            f"{setup['header_extraction_ms']:.1f} ms, tokenizer "
            f"{setup['tokenizer_load_ms']:.1f} ms.")
    path = output_dir / "comparison_table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("grid", "all"), default="all")
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--retained", default=DEFAULT_RETAINED_SPECS,
                        help="comma-separated BUDGETxK for metadata ablation")
    parser.add_argument("--finalists", default=DEFAULT_FINALIST_SPECS,
                        help="comma-separated BUDGETxK:variant for timing")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    args = parser.parse_args(list(argv) if argv is not None else None)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output_dir = args.output_dir
    cache = ArtifactCache(output_dir / "cache", enabled=True)

    phase_ms: dict[str, float] = {}
    experiment_started = time.perf_counter()
    cohort_started = time.perf_counter()
    cohort = freeze_cohort()
    write_frozen_cohort(cohort, output_dir)
    phase_ms["freeze_cohort"] = (time.perf_counter() - cohort_started) * 1000.0

    chunks = load_json(CORPUS_PATH)
    artifacts = RetrievalArtifacts(chunks, cache)
    grid_started = time.perf_counter()
    grid = run_grid_a(artifacts, cohort)
    phase_ms["grid_a"] = (time.perf_counter() - grid_started) * 1000.0
    baseline_cell = next(
        c for c in grid["cells"]
        if c["budget"] == BASELINE_BUDGET and
        c["final_context_k"] == BASELINE_K)
    baseline_per_case = baseline_cell["per_case"]
    for cell in grid["cells"]:
        cell["vs_baseline"] = compare_to_baseline(
            baseline_per_case, cell["per_case"])
    consistency_started = time.perf_counter()
    consistency = baseline_consistency_report(
        artifacts, cohort, baseline_cell)
    phase_ms["baseline_consistency"] = (
        time.perf_counter() - consistency_started) * 1000.0

    diagnostics_started = time.perf_counter()
    diagnostics = diagnose_residual_cases(artifacts, cohort)
    phase_ms["residual_diagnostics"] = (
        time.perf_counter() - diagnostics_started) * 1000.0

    retained = parse_retained(args.retained)
    metadata = {"configs": {}}
    timings = None
    if args.phase == "all":
        metadata_started = time.perf_counter()
        metadata = run_metadata_ablation(artifacts, cohort, retained)
        for cfg in metadata["configs"].values():
            cfg["vs_baseline"] = compare_to_baseline(
                baseline_per_case, cfg["per_case"])
        _, reranker = artifacts._ensure_models()
        metadata["input_truncation"] = {
            variant: metadata_input_truncation_stats(
                artifacts, cohort, reranker, variant)
            for variant in METADATA_VARIANTS
        }
        phase_ms["metadata_b"] = (
            time.perf_counter() - metadata_started) * 1000.0

        specs = [parse_config_spec(s) for s in args.finalists.split(",")
                 if s.strip()]
        # Include exact baseline in timing protocol when not already listed.
        if not any(s["config_id"] == "current_b404_k4" for s in specs):
            specs.insert(0, {"config_id": "current_b404_k4", "budget": 404,
                             "final_context_k": 4, "variant": "current"})
        timing_started = time.perf_counter()
        timings = measure_latency(
            artifacts, cohort, specs, repeats=args.repeats,
            warmups=args.warmups)
        phase_ms["latency_protocol"] = (
            time.perf_counter() - timing_started) * 1000.0
    phase_ms["total_experiment_wall"] = (
        time.perf_counter() - experiment_started) * 1000.0
    cache_assisted_wall_ms = (
        phase_ms["total_experiment_wall"] -
        phase_ms.get("latency_protocol", 0.0))

    pareto_dimensions = (
        ("aggregate.evidence_recall_micro", "max"),
        ("aggregate.context_tokens_mean", "min"),
    )
    grid["pareto_frontier_evidence_vs_mean_tokens"] = pareto_frontier(
        grid["cells"], pareto_dimensions)
    if metadata["configs"]:
        metadata["pareto_frontier_evidence_vs_mean_tokens"] = pareto_frontier(
            list(metadata["configs"].values()), pareto_dimensions)

    detailed = {
        "harness": "evaluations.geo_retrieval_harness",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "constraints": {
            "paid_api_calls": 0,
            "aws_calls": 0,
            "network_model_download": 0,
            "query_understanding_calls": 0,
            "plan_regeneration": 0,
            "production_modules_modified": [],
            "golden_dataset_modified": False,
            "corpus_modified": False,
            "checkpoints_modified": False,
        },
        "frozen_cohort": cohort,
        "baseline_consistency": consistency,
        "grid_a": grid,
        "metadata_b": metadata,
        "residual_diagnostics": diagnostics,
        "timings": timings,
        "cache": {
            "stats": {k: dict(v) for k, v in cache.stats.items()},
            "compute_ms": dict(cache.compute_ms),
            "phase_wall_ms": phase_ms,
            "cache_assisted_experiment_wall_ms_excluding_latency_protocol": (
                cache_assisted_wall_ms),
            "note": (
                "Cache artifacts under outputs/geo_retrieval_harness/cache; "
                "keys include model signature, corpus canonical/file hash, "
                "query, candidate indices, representation variant and exact "
                "reranker input text hash. Cache hits are never reported as "
                "latency; timing protocol disables cache."),
        },
        "limitations": [
            "Development split already explored; not independent or out-of-sample.",
            "31 evaluable saved plans; H08 blocked with no plan, never regenerated.",
            "One question per saved plan; multi-question execute_knowledge path not exercised.",
            "Chunk-level relevance labels are derived from literal required passages and remain partial.",
            "p95 with 31 per-case observations is fragile; pooled n is repetitions*31.",
            "Metadata variants add titles/hierarchy to reranker input only; context and proof coverage use original chunk text.",
            "No production integration, checkpoint update, commit or push.",
        ],
    }
    detailed_path = output_dir / "results_detailed.json"
    detailed_path.write_text(
        json.dumps(detailed, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    table_path = write_comparison_table(output_dir, grid, metadata, timings)
    baseline_agg = next(
        c for c in grid["cells"]
        if c["budget"] == BASELINE_BUDGET and
        c["final_context_k"] == BASELINE_K)["aggregate"]
    print(f"baseline evaluable: {baseline_agg['evidence_matched']}/"
          f"{baseline_agg['expected_passages']} "
          f"({baseline_agg['evidence_recall_micro']:.4f}), "
          f"complete {baseline_agg['complete_coverage_cases']}/"
          f"{baseline_agg['cases']}, tokens mean "
          f"{baseline_agg['context_tokens_mean']:.1f}")
    print(f"results: {detailed_path}")
    print(f"table: {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
