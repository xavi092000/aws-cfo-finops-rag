"""Offline GEO retrieval sweep, isolated from the legacy runtime.

Run as python -m evaluations.retrieval_optimization from the repository root.
No generative calls. Development only. Model and tokenizer caches must exist.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("DEV-R01", "DEV-R02", "DEV-H01", "DEV-H02")
SEED = 42


@dataclass(frozen=True)
class Params:
    tokenizer: str = "legacy"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_top_k: int = 5
    semantic_top_k: int = 5
    backend: str = "exact"
    M: int = 16
    ef_construction: int = 128
    ef_search: int = 40
    fusion: str = "union"
    rrf_k: int = 60
    rerank_top_k: int = 10
    final_context_k: int = 4

    def __post_init__(self):
        if self.backend not in {"exact", "hnsw"} or self.fusion not in {"union", "rrf"}:
            raise ValueError("unknown backend/fusion")
        if self.tokenizer not in {"legacy", "words"}:
            raise ValueError("unknown tokenizer")
        if not 0 < self.bm25_k1 or not 0 <= self.bm25_b <= 1:
            raise ValueError("invalid BM25 parameters")
        if min(self.bm25_top_k, self.semantic_top_k, self.rerank_top_k,
               self.final_context_k, self.rrf_k) < 1:
            raise ValueError("invalid top-k")
        if self.M < 2 or self.ef_construction < self.M or self.ef_search < self.semantic_top_k:
            raise ValueError("invalid HNSW parameters")


def tokenize(text: str, mode: str) -> list[str]:
    if mode == "legacy":
        return text.lower().split()
    if mode == "words":
        return re.findall(r"\w+", text.casefold())
    raise ValueError("unknown tokenizer")


def fuse(semantic, lexical, mode="union", rrf_k=60):
    sem, lex = list(map(int, semantic)), list(map(int, lexical))
    union = list(dict.fromkeys(sem + lex))
    if mode == "union":
        return union
    if mode != "rrf" or rrf_k < 1:
        raise ValueError("invalid RRF")
    scores = dict.fromkeys(union, 0.0)
    for ranking in (sem, lex):
        for rank, idx in enumerate(dict.fromkeys(ranking), start=1):
            scores[idx] += 1 / (rrf_k + rank)
    # stable order for ties
    return sorted(union, key=lambda i: -scores[i])


def neighbor_recall(approx, exact) -> float:
    reference = set(exact)
    if not reference:
        raise ValueError("empty exact reference")
    return len(set(approx) & reference) / len(reference)


def select_context(chunks, ranking, max_chunks, budget, count_tokens: Callable):
    """Take a prefix with both limits, accounting for actual formatted context."""
    selected, tokens = [], 0
    for idx in ranking[:max_chunks]:
        trial = selected + [int(idx)]
        candidate = "\n\n".join(
            f"[Source {pos}] File: {chunks[i]['filename']} | Chunk: {chunks[i]['chunk_id']}\n{chunks[i]['text']}"
            for pos, i in enumerate(trial, 1)
        )
        n = count_tokens(candidate)
        if n is None:
            raise RuntimeError("actual context tokenizer required")
        if n > budget:
            break
        selected, tokens = trial, n
    return selected, tokens


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def development_queries(dataset_path):
    # Parse only development target records into the experiment. No held-out
    # questions, labels or metrics are emitted or used to choose configurations.
    raw = read_json(dataset_path)
    found = {}
    for case in raw["cases"]:
        if case.get("split") != "development":
            continue
        cid = case["case_id"]
        if cid in TARGETS:
            if cid in found:
                raise ValueError("duplicate development case")
            found[cid] = case["question"]
    if set(found) != set(TARGETS):
        raise ValueError("missing development targets")
    return {cid: found[cid] for cid in TARGETS}


def exact_order(vector, vectors, k):
    scores = vectors @ vector
    # Same ordering as the E-012 implementation.
    return np.argsort(scores)[-min(k, len(vectors)):][::-1].tolist()


class SearchWorkspace:
    """One corpus, one embedding pass, cached BM25/HNSW indexes and rerank pairs."""
    def __init__(self, chunks, queries, embedder, reranker, count_tokens, scorer):
        self.chunks, self.queries = chunks, queries
        self.reranker, self.count_tokens, self.scorer = reranker, count_tokens, scorer
        self.texts = [c["text"] for c in chunks]
        if not self.texts or not queries:
            raise ValueError("empty corpus or queries")
        start = time.perf_counter()
        self.vectors = np.asarray(embedder.encode(self.texts, normalize_embeddings=True), dtype=np.float32)
        self.qvec = {cid: np.asarray(embedder.encode(q, normalize_embeddings=True), dtype=np.float32)
                     for cid, q in queries.items()}
        if self.vectors.ndim != 2 or not np.isfinite(self.vectors).all():
            raise ValueError("invalid embeddings")
        self.embedding_prepare_ms = (time.perf_counter() - start) * 1000
        self.bm25_cache, self.hnsw_cache, self.rerank_cache = {}, {}, {}
        self.hnsw_build_ms = {}

    def lexical(self, question, p):
        key = (p.tokenizer, p.bm25_k1, p.bm25_b)
        if key not in self.bm25_cache:
            from rank_bm25 import BM25Okapi
            self.bm25_cache[key] = BM25Okapi(
                [tokenize(t, p.tokenizer) for t in self.texts],
                k1=p.bm25_k1, b=p.bm25_b)
        scores = self.bm25_cache[key].get_scores(tokenize(question, p.tokenizer))
        return np.argsort(scores)[::-1][:p.bm25_top_k].tolist()

    def hnsw(self, p):
        key = (p.M, p.ef_construction)
        if key not in self.hnsw_cache:
            import hnswlib
            start = time.perf_counter()
            index = hnswlib.Index(space="cosine", dim=self.vectors.shape[1])
            index.init_index(max_elements=len(self.vectors), ef_construction=p.ef_construction,
                             M=p.M, random_seed=SEED)
            index.add_items(self.vectors, np.arange(len(self.vectors)), num_threads=1)
            self.hnsw_build_ms[key] = (time.perf_counter() - start) * 1000
            self.hnsw_cache[key] = index
        index = self.hnsw_cache[key]
        index.set_ef(p.ef_search)
        return index

    def semantic(self, cid, p):
        k = min(p.semantic_top_k, len(self.vectors))
        if p.backend == "exact":
            return exact_order(self.qvec[cid], self.vectors, k)
        labels, _ = self.hnsw(p).knn_query(self.qvec[cid], k=k, num_threads=1)
        return labels[0].tolist()

    def rerank(self, cid, candidates, use_cache=True):
        if not candidates:
            return []
        q = self.queries[cid]
        if use_cache:
            missing = [i for i in candidates if (cid, i) not in self.rerank_cache]
            if missing:
                scores = np.asarray(self.reranker.predict([(q, self.texts[i]) for i in missing])).reshape(-1)
                if len(scores) != len(missing) or not np.isfinite(scores).all():
                    raise ValueError("invalid reranker scores")
                self.rerank_cache.update({(cid, i): float(s) for i, s in zip(missing, scores)})
            return sorted(candidates, key=lambda i: -self.rerank_cache[cid, i])
        scores = np.asarray(self.reranker.predict([(q, self.texts[i]) for i in candidates])).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("invalid reranker scores")
        return [i for i, _ in sorted(zip(candidates, scores), key=lambda pair: -float(pair[1]))]

    def evaluate(self, p, budgets, use_cache=True):
        rows = []
        for cid, question in self.queries.items():
            started = time.perf_counter()
            lex = self.lexical(question, p)
            bm25_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            sem = self.semantic(cid, p)
            semantic_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            fused = fuse(sem, lex, p.fusion, p.rrf_k)
            candidates = fused[:p.rerank_top_k]
            fusion_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            ranked = self.rerank(cid, candidates, use_cache)
            rerank_ms = (time.perf_counter() - started) * 1000
            selected, tokens = select_context(self.chunks, ranked, p.final_context_k,
                                              budgets[cid], self.count_tokens)
            coverage = self.scorer(cid, [self.chunks[i] for i in selected])
            if coverage["coverage"] is None or coverage["unmatched_chunks"]:
                raise ValueError(f"unscoreable context for {cid}")
            exact = exact_order(self.qvec[cid], self.vectors, p.semantic_top_k)
            rows.append({"case_id": cid, "bm25": lex, "semantic": sem, "fused": fused,
                         "reranker_input": candidates, "reranked": ranked, "context": selected,
                         "neighbor_recall": neighbor_recall(sem, exact),
                         "budget_tokens": budgets[cid], "context_tokens": tokens,
                         "evidence": coverage, "stage_ms": {"bm25": bm25_ms,
                         "semantic": semantic_ms, "fusion": fusion_ms, "rerank": rerank_ms}})
        return {"params": asdict(p), "rows": rows,
                "mean_recall": statistics.mean(r["evidence"]["coverage"] for r in rows),
                "total_tokens": sum(r["context_tokens"] for r in rows),
                "mean_neighbor_recall": statistics.mean(r["neighbor_recall"] for r in rows),
                "timing_mode": "cached_experiment_not_runtime" if use_cache else "uncached_rerank_cached_query_and_index"}

    def hnsw_sweep(self):
        """Separate ANN fidelity comparison, independent of evidence scoring."""
        rows = []
        for m in (8, 16, 32):
            for efc in (64, 128):
                for efs in (10, 20, 40, 80):
                    p = Params(backend="hnsw", M=m, ef_construction=efc, ef_search=efs)
                    index = self.hnsw(p)
                    recalls, timings = [], []
                    for cid in self.queries:
                        exact = exact_order(self.qvec[cid], self.vectors, p.semantic_top_k)
                        started = time.perf_counter()
                        labels, _ = index.knn_query(self.qvec[cid], k=min(p.semantic_top_k, len(self.vectors)), num_threads=1)
                        timings.append((time.perf_counter() - started) * 1000)
                        recalls.append(neighbor_recall(labels[0].tolist(), exact))
                    rows.append({"M": m, "ef_construction": efc, "ef_search": efs,
                                 "top_k": p.semantic_top_k, "mean_neighbor_recall": statistics.mean(recalls),
                                 "build_ms": self.hnsw_build_ms[m, efc],
                                 "mean_query_ms": statistics.mean(timings)})
        return rows


def suggest(trial, backend):
    params = dict(
        tokenizer=trial.suggest_categorical("tokenizer", ["legacy", "words"]),
        bm25_k1=trial.suggest_float("bm25_k1", .5, 2.5),
        bm25_b=trial.suggest_float("bm25_b", 0., 1.),
        bm25_top_k=trial.suggest_int("bm25_top_k", 3, 20),
        semantic_top_k=trial.suggest_int("semantic_top_k", 3, 20),
        backend=trial.suggest_categorical("backend", ["exact", "hnsw"]) if backend == "both" else backend,
        fusion=trial.suggest_categorical("fusion", ["union", "rrf"]),
        rerank_top_k=trial.suggest_int("rerank_top_k", 6, 24),
        final_context_k=trial.suggest_int("final_context_k", 3, 6))
    if params["fusion"] == "rrf":
        params["rrf_k"] = trial.suggest_int("rrf_k", 10, 100)
    if params["backend"] == "hnsw":
        params.update(M=trial.suggest_categorical("M", [8, 16, 32]),
                      ef_construction=trial.suggest_categorical("ef_construction", [64, 128, 256]),
                      ef_search=trial.suggest_categorical("ef_search", [20, 40, 80, 128]))
    return Params(**params)


def choose_best(rows):
    # Recall first; context tokens break ties; fewer reranker pairs then
    # trial order break otherwise equal ties.
    return max(rows, key=lambda r: (r["mean_recall"], -r["total_tokens"],
                -sum(len(x["reranker_input"]) for x in r["rows"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=("A", "B", "C"), default="C")
    parser.add_argument("--backend", choices=("exact", "hnsw", "both"), default="both")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.trials <= 200:
        parser.error("trials must be between 1 and 200")
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import optuna
    if args.backend != "exact":
        import hnswlib  # fail before model loading if dependency absent
    import tiktoken
    from evaluations import chunking_comparison as cc
    from evaluations.retrieval_experiment import load_retrieval_engines
    from evaluation_framework.evidence_coverage import EvidenceManifest, score_case_coverage

    dataset = ROOT / "evaluations/golden_dataset_v1_1.json"
    manifest_path = ROOT / "evaluations/evidence_manifest_development.json"
    baseline_path = ROOT / "evaluations/experiments/chunking_comparison/results.json"
    manifest = EvidenceManifest.model_validate(read_json(manifest_path))
    if manifest.dataset_sha256 != sha(dataset):
        raise ValueError("manifest dataset hash mismatch")
    queries = development_queries(dataset)
    baseline_report = read_json(baseline_path)
    if baseline_report["dataset_sha256"] != sha(dataset):
        raise ValueError("E-014 dataset hash mismatch")
    if baseline_report["manifest_sha256"] != sha(manifest_path):
        raise ValueError("E-014 manifest hash mismatch")
    if baseline_report["corpus_sha256"] != sha(cc.DEFAULT_CHUNKS):
        raise ValueError("baseline corpus hash mismatch")
    budgets = {r["case_id"]: r["budget_tokens"] for r in baseline_report["budget_recall"]
               if r["config"] == "A" and r["budget_k"] == 4 and r["case_id"] in queries}
    if set(budgets) != set(queries) or min(budgets.values()) <= 0:
        raise ValueError("missing E-014 token budgets")
    chunks = {"A": cc.build_config_a, "B": cc.build_config_b, "C": cc.build_config_c}[args.config]()
    chunk_hash = cc.chunk_list_sha256(chunks)
    if chunk_hash != baseline_report["configs"][args.config]["chunk_list_sha256"]:
        raise ValueError("E-014 chunk configuration hash mismatch")
    sources = cc.load_source_texts()
    for doc in baseline_report["source_documents"]:
        if sha(ROOT / doc["file"]) != doc["sha256"]:
            raise ValueError("source document hash mismatch")
    # Validate target evidence offsets before any scoring.
    for cid in queries:
        entries = [e for e in manifest.entries if e.case_id == cid]
        if not entries:
            raise ValueError(f"no evidence for {cid}")
        for e in entries:
            if sources[e.source_file][e.char_start:e.char_end] != e.required_text:
                raise ValueError(f"invalid source offset for {cid}")

    def scorer(cid, selected):
        return score_case_coverage(case_id=cid, k=max(1, len(selected)), entries=manifest.entries,
            ranked_chunks=[{"filename": c["filename"], "text": cc.score_view(c)} for c in selected],
            source_texts=sources).model_dump(mode="json")

    enc = tiktoken.get_encoding("cl100k_base")
    count = lambda s: len(enc.encode(s))
    embedding, reranker = load_retrieval_engines()
    embedding.encode("warmup", normalize_embeddings=True)
    reranker.predict([("warmup", "warmup")])
    ws = SearchWorkspace(chunks, queries, embedding, reranker, count, scorer)
    baseline = ws.evaluate(Params(), budgets)
    baseline_expected = {r["case_id"]: r["coverage"] for r in baseline_report["budget_recall"]
                         if r["config"] == args.config and r["budget_k"] == 4}
    baseline_reproduction = {
        r["case_id"]: {"observed": r["evidence"]["coverage"],
                       "expected_E014": baseline_expected.get(r["case_id"]),
                       "equal": r["evidence"]["coverage"] == baseline_expected.get(r["case_id"])}
        for r in baseline["rows"]}
    ann_rows = ws.hnsw_sweep() if args.backend != "exact" else []
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    rows = []
    def objective(trial):
        row = ws.evaluate(suggest(trial, args.backend), budgets)
        row["trial"] = trial.number
        rows.append(row)
        trial.set_user_attr("context_tokens", row["total_tokens"])
        trial.set_user_attr("neighbor_recall", row["mean_neighbor_recall"])
        return row["mean_recall"]
    study.optimize(objective, n_trials=args.trials, n_jobs=1)
    best = choose_best([baseline] + rows)
    replay = ws.evaluate(Params(**best["params"]), budgets, use_cache=False)
    result = {"status": "development_experiment_only", "config": args.config,
              "chunk_count": len(chunks), "chunk_hash": chunk_hash, "dataset_sha256": sha(dataset),
              "manifest_sha256": sha(manifest_path), "seed": SEED, "tokenizer": "cl100k_base",
              "budget_basis": "E-014 A formatted-context tokens at k=4 per case",
              "budgets": budgets, "embedding_prepare_ms": ws.embedding_prepare_ms,
              "package_versions": {name: importlib.metadata.version(name) for name in
                  ("numpy", "rank-bm25", "sentence-transformers", "optuna", "tiktoken")
                  + (("hnswlib",) if args.backend != "exact" else ())},
              "baseline": baseline, "baseline_reproduction": baseline_reproduction,
              "baseline_reproduction_note": "E-014 budget-only selection may exceed four chunks; this run caps the baseline at four.",
              "ann_sweep": ann_rows, "trials": rows,
              "best": best, "uncached_rerank_replay": replay,
              "limitations": ["four development queries; partial evidence labels",
                    "no answer generation or held-out evaluation",
                    "query embeddings cached during all search timings; not end-to-end latency",
                    "ANN sweep measures four queries on small corpus; no scalability claim",
                    "Optuna maximizes recall; final selection also breaks ties by tokens and reranking work",
                    "prefix selection obeys both chunk and context-token caps"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({"output": str(args.output), "baseline_recall": baseline["mean_recall"],
                      "best_recall": best["mean_recall"], "best_params": best["params"],
                      "replay_recall": replay["mean_recall"], "trials": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
