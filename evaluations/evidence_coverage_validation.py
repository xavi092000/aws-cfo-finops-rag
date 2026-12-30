"""Offline validation of chunking-independent evidence coverage.

Read-only with respect to every pre-existing artifact: it reads Golden
Dataset v1.1.0, the 65-chunk corpus, the original source documents and
the recorded E-012 experiment outputs, and writes only **new** files
(the development evidence manifest with ``--write-manifest`` and the
coverage results JSON).

Pipeline
--------
1. build (or load) ``evaluations/evidence_manifest_development.json``
   — development cases only, original document passages, no chunk ids;
2. verify manifest scope against the dataset (held-out rejected);
3. replay each target case's recorded E-012 reranked order (existing
   corpus configuration — no new chunking strategy is implemented);
4. score evidence coverage at ``final_context_k`` = 3, 4, 5, 6;
5. compare against E-012 recall@k and classify every difference;
6. write ``evaluations/experiments/evidence_coverage/results.json``.

No network, no paid API, no AWS, no Optuna, no legacy runtime import,
no held-out case selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from evaluation_framework.evidence_coverage import (
    SOURCE_DIR,
    EvidenceManifest,
    aggregate_coverage,
    build_evidence_manifest,
    read_source_text,
    score_case_coverage,
    sha256_file,
    validate_manifest_scope,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
DEFAULT_CORPUS = REPO_ROOT / "data" / "chunks_general_questions.json"
DEFAULT_MANIFEST = (REPO_ROOT / "evaluations"
                    / "evidence_manifest_development.json")
DEFAULT_E012_RESULTS = (REPO_ROOT / "evaluations" / "experiments"
                        / "retrieval_context_k" / "results.json")
DEFAULT_E012_ARTIFACT = (REPO_ROOT / "evaluations" / "experiments"
                         / "retrieval_context_k" / "artifact.json")
DEFAULT_RESULTS = (REPO_ROOT / "evaluations" / "experiments"
                   / "evidence_coverage" / "results.json")

#: The four development retrieval cases required by the validation.
TARGET_CASE_IDS = ("DEV-R01", "DEV-R02", "DEV-H01", "DEV-H02")
K_VALUES = (3, 4, 5, 6)

EXPERIMENT_KIND = "evidence_coverage_chunking_independent"

NOTES = [
    "coverage is measured against original document passages "
    "(character offsets), not chunk ids, so it is comparable across "
    "chunking configurations; the current scoring replays the existing "
    "65-chunk corpus order (no new chunking strategy implemented)",
    "evidence spans are deduplicated by (source_file, start, end) and "
    "chunk spans are merged before measurement: split evidence, "
    "overlapping chunks and duplicate entries never double count",
    "E-012 recall@k judges dataset evidence entries by "
    "corpus_index/chunk_id membership in the top-k; coverage judges "
    "phrase spans by source-offset containment — see comparison rows "
    "for per-case deltas",
    "MRR from E-012 has no coverage counterpart: it is rank-based over "
    "the reranked candidate list and does not depend on context size",
    "relevance judgments remain partial (dataset annotates required "
    "phrases for selected sections), so coverage is a lower bound on "
    "full-document evidence awareness",
]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def reranked_chunks_per_case(artifact: dict[str, Any],
                             corpus: list[dict[str, Any]]
                             ) -> dict[str, list[dict[str, Any]]]:
    """Case -> corpus chunks in the recorded rerank order (E-012)."""
    orders: dict[str, list[int]] = {}
    for result in artifact.get("stage_results", []):
        if result.get("stage") != "reranking":
            continue
        ranked = sorted(result.get("items", []),
                        key=lambda item: item["rank"])
        orders[result["case_id"]] = [int(item["doc_id"]) for item in ranked]
    return {case_id: [corpus[index] for index in indices]
            for case_id, indices in orders.items()}


def e012_recall_lookup(results: dict[str, Any]
                        ) -> dict[int, dict[str, float]]:
    """k -> case_id -> recall@k from the recorded E-012 results."""
    lookup: dict[int, dict[str, float]] = {}
    for run in results.get("runs", []):
        lookup[int(run["k"])] = {
            row["case_id"]: row["recall_at_k"]
            for row in run.get("per_case", [])}
    return lookup


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chunking-independent evidence coverage validation "
                    "(offline, development split only)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--e012-results", type=Path,
                        default=DEFAULT_E012_RESULTS)
    parser.add_argument("--e012-artifact", type=Path,
                        default=DEFAULT_E012_ARTIFACT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--write-manifest", action="store_true",
                        help="(re)build the development evidence manifest")
    parser.add_argument("--cases", nargs="+", default=list(TARGET_CASE_IDS))
    args = parser.parse_args(list(argv) if argv is not None else None)

    dataset_raw = _load_json(args.dataset)

    if args.write_manifest:
        manifest = build_evidence_manifest(
            dataset_raw=dataset_raw, dataset_path=args.dataset,
            repo_root=REPO_ROOT)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2,
                       ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"manifest: {args.manifest} "
              f"({len(manifest.entries)} entries, development only)")

    manifest = EvidenceManifest.model_validate(_load_json(args.manifest))
    scope_errors = validate_manifest_scope(manifest, dataset_raw=dataset_raw)
    if scope_errors:
        for error in scope_errors:
            print(f"scope error: {error}", file=sys.stderr)
        return 1

    corpus = _load_json(args.corpus)
    artifact = _load_json(args.e012_artifact)
    e012 = _load_json(args.e012_results)
    orders = reranked_chunks_per_case(artifact, corpus)
    recall_lookup = e012_recall_lookup(e012)

    source_files = {entry.source_file for entry in manifest.entries}
    # ranked chunks may reference documents outside the manifest (they
    # still must be locatable to be credited, never silently dropped)
    known_names = {Path(name).name for name in source_files}
    for case_id in args.cases:
        for chunk in orders.get(case_id, []):
            filename = str(chunk.get("filename") or "")
            if filename and Path(filename).name not in known_names:
                known_names.add(Path(filename).name)
                source_files.add(f"{SOURCE_DIR}/{filename}")
    source_files = sorted(source_files)
    source_texts = {source_file: read_source_text(REPO_ROOT / source_file)
                    for source_file in source_files}

    scores = []
    comparison = []
    for k in K_VALUES:
        for case_id in args.cases:
            if case_id not in orders:
                print(f"missing reranked order for {case_id}",
                      file=sys.stderr)
                return 1
            score = score_case_coverage(
                case_id=case_id, k=k, ranked_chunks=orders[case_id],
                entries=manifest.entries, source_texts=source_texts)
            scores.append(score)
            e012_recall = recall_lookup.get(k, {}).get(case_id)
            if e012_recall is None:
                print(f"missing E-012 recall for {case_id} k={k}",
                      file=sys.stderr)
                return 1
            delta = (score.coverage - e012_recall
                     if score.coverage is not None else None)
            if delta is None:
                classification = "coverage_unavailable"
            elif abs(delta) < 1e-9:
                classification = "equal"
            elif delta > 0:
                classification = "coverage_higher"
            else:
                classification = "coverage_lower"
            comparison.append({
                "case_id": case_id, "k": k,
                "e012_recall": e012_recall,
                "coverage": score.coverage,
                "char_coverage": score.char_coverage,
                "delta": delta,
                "classification": classification,
            })

    aggregate = {}
    for k in K_VALUES:
        k_scores = [score for score in scores if score.k == k]
        k_rows = [row for row in comparison if row["k"] == k]
        recall_values = [recall_lookup[k][case_id]
                         for case_id in args.cases]
        coverage_values = [row["coverage"] for row in k_rows
                           if row["coverage"] is not None]
        aggregate[str(k)] = {
            **aggregate_coverage(k_scores),
            "e012_recall_mean": sum(recall_values) / len(recall_values),
            "coverage_mean": (sum(coverage_values)
                              / len(coverage_values))
            if coverage_values else None,
            "equal_cases": sum(1 for row in k_rows
                               if row["classification"] == "equal"),
        }

    payload = {
        "experiment_kind": EXPERIMENT_KIND,
        "generated_at": _utc_now(),
        "dataset_file": str(args.dataset.relative_to(REPO_ROOT)
                            ).replace("\\", "/"),
        "dataset_sha256": sha256_file(args.dataset),
        "corpus_file": str(args.corpus.relative_to(REPO_ROOT)
                           ).replace("\\", "/"),
        "corpus_sha256": sha256_file(args.corpus),
        "manifest_file": str(args.manifest.relative_to(REPO_ROOT)
                             ).replace("\\", "/"),
        "manifest_sha256": sha256_file(args.manifest),
        "source_documents": [
            {"file": source_file, "sha256": sha256_file(
                REPO_ROOT / source_file)}
            for source_file in source_files],
        "split": "development",
        "case_ids": list(args.cases),
        "k_values": list(K_VALUES),
        "manifest_entries": len(manifest.entries),
        "scores": [score.model_dump(mode="json") for score in scores],
        "e012_reference": {
            "results_file": str(args.e012_results.relative_to(REPO_ROOT)
                                ).replace("\\", "/"),
            "artifact_file": str(args.e012_artifact.relative_to(REPO_ROOT)
                                 ).replace("\\", "/"),
            "recall": {str(k): recall_lookup.get(k, {})
                       for k in K_VALUES},
        },
        "comparison": comparison,
        "aggregate": aggregate,
        "notes": NOTES,
    }

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    print(f"results: {args.results}")
    header = (f"{'case':<9} {'k':>2} {'E-012 recall':>13} "
              f"{'coverage':>9} {'char cov':>9} {'class':>16}")
    print(header)
    for row in comparison:
        char_cov = (f"{row['char_coverage']:.4f}"
                    if row["char_coverage"] is not None else "n/a")
        print(f"{row['case_id']:<9} {row['k']:>2} "
              f"{row['e012_recall']:>13.4f} "
              f"{row['coverage']:>9.4f} {char_cov:>9} "
              f"{row['classification']:>16}")
    print("-" * len(header))
    for k in K_VALUES:
        row = aggregate[str(k)]
        print(f"{'MEAN':<9} {k:>2} {row['e012_recall_mean']:>13.4f} "
              f"{row['coverage_mean']:>9.4f} "
              f"{'equal cases':>9} {row['equal_cases']}/"
              f"{len(args.cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
