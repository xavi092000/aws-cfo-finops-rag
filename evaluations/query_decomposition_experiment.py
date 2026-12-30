"""Offline, development-only query decomposition comparison on E-014 corpus C."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean

from evaluations.retrieval_optimization import (
    ROOT, TARGETS, Params, SearchWorkspace, development_queries, read_json, sha,
)

# Explicit boundary only. No case-specific keywords from evidence passages.
KNOWLEDGE_BOUNDARY = re.compile(
    r"\?\s+(?=(?:Separately\s*,|Under\b|According\s+to\b|Based\s+on\b))",
    re.IGNORECASE,
)


def knowledge_query(question: str, category: str) -> str:
    """Conservative hybrid split; ambiguous or pure RAG questions unchanged."""
    if category != "hybrid":
        return question
    pieces = KNOWLEDGE_BOUNDARY.split(question, maxsplit=1)
    if len(pieces) != 2 or not pieces[0].strip() or not pieces[1].strip():
        return question
    suffix = re.sub(r"^Separately\s*,\s*", "", pieces[1], flags=re.IGNORECASE).strip()
    if not suffix:
        return question
    return suffix[0].upper() + suffix[1:]


def compare_rows(rows, mapping):
    grouped = {"original": [], "decomposed": []}
    for row in rows:
        cid, mode = mapping[row["case_id"]]
        grouped[mode].append({**row, "case_id": cid})
    return {key: {"mean_recall": mean(x["evidence"]["coverage"] for x in values),
                  "context_tokens": sum(x["context_tokens"] for x in values),
                  "rows": values}
            for key, values in grouped.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("output exists; choose a new filename")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import tiktoken
    from evaluation_framework.evidence_coverage import EvidenceManifest, score_case_coverage
    from evaluations import chunking_comparison as cc
    from evaluations.retrieval_experiment import load_retrieval_engines
    ds = ROOT / "evaluations/golden_dataset_v1_1.json"
    mp = ROOT / "evaluations/evidence_manifest_development.json"
    report = read_json(ROOT / "evaluations/experiments/chunking_comparison/results.json")
    manifest = EvidenceManifest.model_validate(read_json(mp))
    if manifest.dataset_sha256 != sha(ds) or report["dataset_sha256"] != sha(ds):
        raise ValueError("dataset mismatch")
    if report["manifest_sha256"] != sha(mp):
        raise ValueError("manifest mismatch")
    for d in report["source_documents"]:
        if sha(ROOT / d["file"]) != d["sha256"]:
            raise ValueError("source mismatch")
    questions = development_queries(ds)
    categories = {c["case_id"]: c["category"] for c in read_json(ds)["cases"]
                  if c.get("split") == "development" and c["case_id"] in TARGETS}
    base_budget = {r["case_id"]: r["budget_tokens"] for r in report["budget_recall"]
                   if r["config"] == "A" and r["budget_k"] == 4 and r["case_id"] in questions}
    chunks = cc.build_config_c()
    if cc.chunk_list_sha256(chunks) != report["configs"]["C"]["chunk_list_sha256"]:
        raise ValueError("chunk configuration mismatch")
    sources = cc.load_source_texts()
    query_map, queries, budgets = {}, {}, {}
    for cid, q in questions.items():
        for mode, query in (("original", q), ("decomposed", knowledge_query(q, categories[cid]))):
            key = cid + ":" + mode
            query_map[key] = (cid, mode)
            queries[key] = query
            budgets[key] = base_budget[cid]

    def scorer(key, selected):
        cid, _ = query_map[key]
        return score_case_coverage(case_id=cid, k=max(1, len(selected)),
            entries=manifest.entries, ranked_chunks=[{"filename": c["filename"],
            "text": cc.score_view(c)} for c in selected], source_texts=sources).model_dump(mode="json")

    enc = tiktoken.get_encoding("cl100k_base")
    embedder, reranker = load_retrieval_engines()
    embedder.encode("warmup", normalize_embeddings=True)
    reranker.predict([("warmup", "warmup")])
    ws = SearchWorkspace(chunks, queries, embedder, reranker, lambda s: len(enc.encode(s)), scorer)
    # Keep the same retrieval settings between conditions; no extra tuning.
    params = Params()
    results = ws.evaluate(params, budgets, use_cache=False)
    comparison = compare_rows(results["rows"], query_map)
    output = {"kind": "query_decomposition_development", "config": "C",
              "dataset_sha256": sha(ds), "manifest_sha256": sha(mp),
              "chunk_hash": cc.chunk_list_sha256(chunks), "params": results["params"],
              "queries": [{"case_id": cid, "original": questions[cid],
                           "decomposed": knowledge_query(questions[cid], categories[cid])}
                          for cid in questions],
              "comparison": comparison,
              "limitations": ["four development cases only, partial evidence",
                              "explicit deterministic split, not general query understanding",
                              "retrieval only; no answer generation or held-out evaluation",
                              "query embeddings cached; stage times not end-to-end latency"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(json.dumps({k: {"recall": v["mean_recall"], "tokens": v["context_tokens"],
                         "cases": {r["case_id"]: r["evidence"]["coverage"] for r in v["rows"]}}
                      for k, v in comparison.items()}))


if __name__ == "__main__":
    main()
