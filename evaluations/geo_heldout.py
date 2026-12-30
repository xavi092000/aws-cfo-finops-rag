"""One-shot held-out evaluation of the frozen GEO candidate. Explicit --live only.

No held-out records are parsed in --check. No expected answers, categories or
routes are passed to the candidate. Generated rows are journaled before scoring.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import mean
import sys

from operator_runtime.geo_candidate import GeoPipeline, load_corpus, CORPUS_HASH, CONTEXT_BUDGET, CONTEXT_K
from operator_runtime.baseline import request_from_selection, run_baseline

ROOT=Path(__file__).resolve().parents[1]
DS=ROOT/"evaluations/golden_dataset_v1_1.json"
DEV=ROOT/"outputs/geo_candidate/development-run3.json"
DEST=ROOT/"outputs/geo_candidate"
LOCK=DEST/"heldout-attempt.json"
JOURNAL=DEST/"heldout-run1.jsonl"
OUT=DEST/"heldout-run1.json"
FROZEN={
    "evaluations/golden_dataset_v1_1.json":"48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9",
    "operator_runtime/geo_candidate.py":"e2289e92eec7d26be14f94e69e2ee4767b9b2965df6acf04b25944f143f1e7fb",
    "cfo_finops_athena_rag_final.py":"061619cbe316b9a9b841640d0f5ccbc2a2359c990ae7a4f5412594c23078555e",
    "outputs/geo_candidate/development-run3.json":"0609e7b4017347a02e4082cf814e2e9d565ab609404b0d4415ffdde77486bf4d",
}
HELD_HASH="4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534"
DEV_TARGETS={"DEV-R01","DEV-R02","DEV-H01","DEV-H02"}
PACKAGES=("openai","pandas","numpy","pydantic","torch","sentence-transformers","transformers","rank-bm25","tiktoken")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def verify_hashes(root, expected):
    for filename,digest in expected.items():
        if sha(root/filename)!=digest:
            raise ValueError(f"Frozen file mismatch: {filename}")


def check():
    verify_hashes(ROOT,FROZEN)
    load_corpus() # verifies canonical D corpus hash
    d=json.loads(DEV.read_text(encoding="utf-8"))
    if (d["split"],d["mode"],d["corpus_hash"],d["context_budget"],d["context_k"])!=(
            "development","live",CORPUS_HASH,CONTEXT_BUDGET,CONTEXT_K):
        raise ValueError("development configuration mismatch")
    if d["candidate_code_sha256"]!=FROZEN["operator_runtime/geo_candidate.py"] or d["legacy_code_sha256"]!=FROZEN["cfo_finops_athena_rag_final.py"]:
        raise ValueError("development code mismatch")
    rows=d["cases"]
    if len(rows)!=10 or len({r["case_id"] for r in rows})!=10 or not all(r["case_id"].startswith("DEV-") for r in rows):
        raise ValueError("invalid development cases")
    if any(r["status"]=="failed" or r["expected_route"]!=r["route"] or r["expected_behavior"]!=r["behavior"] for r in rows):
        raise ValueError("development behavior/route gate failed")
    cov={r["case_id"]:r["evidence_coverage"]["coverage"] for r in rows if r["evidence_coverage"] is not None}
    if set(cov)!=DEV_TARGETS or any(v!=1 for v in cov.values()):
        raise ValueError("development passage coverage gate failed")
    return {"frozen_files":FROZEN,"corpus_hash":CORPUS_HASH,"context_budget":CONTEXT_BUDGET,
            "context_k":CONTEXT_K,"development_cases":10,"development_recall":1.0}


def open_attempt(lock, journal, output, metadata):
    """Exclusive attempt marker; never remove automatically, including on interruption."""
    lock.parent.mkdir(parents=True,exist_ok=True)
    if journal.exists() or output.exists():
        raise FileExistsError("held-out output already exists")
    with lock.open("x",encoding="utf-8") as f:
        json.dump(metadata,f,indent=2)
        f.flush()
        os.fsync(f.fileno())


def prepare_requests(raw_cases):
    from evaluation_framework.contracts import GoldenCase
    cases=[GoldenCase.model_validate(c) for c in raw_cases]
    return [(c,request_from_selection(c.question,c.selected_period.selection.model_dump(mode="json"))) for c in cases]


def raw_answer(case, request, candidate):
    # Only the ordinary runtime request enters the candidate.
    b=run_baseline(request,pipeline=candidate)
    actual=candidate.last or {}
    return {"case_id":case.case_id,"question":case.question,
            "selection":case.selected_period.selection.model_dump(mode="json"),
            "route":b.route,"status":b.status,
            "behavior":None if b.status=="failed" else actual.get("behavior"),
            "answer":b.answer,"run_id":b.run_id,"latency_ms":b.latency_ms,
            "sources":b.sources,"top_results":b.top_results,
            "retrieval_query":actual.get("query"),"context_tokens":actual.get("context_tokens"),
            "named_document":actual.get("named_document"),"facet_candidates":actual.get("facet_candidates",[])}


def heldout_passage_coverage(case,top):
    """Resolve frozen phrase annotations to source spans *after* generation.
    Do not use development manifest or former chunk IDs.
    """
    from evaluation_framework.evidence_coverage import (
        EvidenceManifestEntry, locate_text, parse_headings, section_path_at,
        score_case_coverage, read_source_text,
    )
    entries=[]; sources={}
    for evidence in case.expected_evidence:
        if evidence.type!="knowledge_corpus":continue
        filename=evidence.source_file
        if filename not in sources:
            sources[filename]=read_source_text(ROOT/filename)
        source=sources[filename]
        headings=parse_headings(source)
        for phrase in evidence.required_phrases:
            span=locate_text(source,phrase)
            if span is None:
                raise ValueError("frozen required evidence phrase not locatable")
            first,last=span
            entries.append(EvidenceManifestEntry(
                evidence_id=f"EVID-{case.case_id}-{len(entries)+1:02d}",
                case_id=case.case_id,source_file=filename,
                section_path=section_path_at(headings,first) or [evidence.section],
                required_text=phrase,char_start=first,char_end=last,
                locate_status="exact" if source[first:last]==phrase else "normalized",
                declared_section=evidence.section,
            ))
    if not entries:return None
    return score_case_coverage(case_id=case.case_id,k=max(1,len(top)),
        ranked_chunks=top,entries=entries,source_texts=sources).model_dump(mode="json")


def review_row(case,row):
    # Only run after all runtime outputs have been journaled. Legacy held-out
    # facts lack v1.1 semantic bindings; preserve reference for independent review.
    row={**row,"category":case.category.value,"expected_route":case.expected_route.value,
         "route_gate_applicable":case.route_is_acceptance_gate,
         "expected_behavior":case.expected_behavior.value,
         "reference_answer":case.reference_answer,"acceptance_criteria":case.acceptance_criteria,
         "expected_facts":case.expected_facts,
         "expected_evidence":[e.model_dump(mode="json") for e in case.expected_evidence],
         "route_match":row["route"]==case.expected_route.value,
         "behavior_match":row["behavior"]==case.expected_behavior.value,
         "semantic_review_status":"pending_independent_review"}
    try:
        row["evidence_coverage"]=heldout_passage_coverage(case,row["top_results"] or [])
        row["evidence_coverage_error"]=None
    except (ValueError,OSError) as exc:
        row["evidence_coverage"]=None
        row["evidence_coverage_error"]=str(exc)
    return row


def snapshot():
    # Record local dependencies, financial input hashes and implementation dependencies.
    # These were not all captured in development-run3, so equality is not claimed.
    files=[p for p in (ROOT/"data").glob("*.csv")]
    files+=list((ROOT/"data/general_questions").glob("*.md"))
    files+=[ROOT/n for n in ("resolve_finops_analytics.py","observability.py","operator_runtime/baseline.py")]
    return {"python":sys.version,"packages":{p:importlib.metadata.version(p) for p in PACKAGES},
            "local_input_hashes":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true",help="verify frozen files only; no held-out parsing or API")
    mode.add_argument("--live",action="store_true",help="explicit paid API opt-in; one held-out attempt")
    args=p.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve():p.error("run from repository root")
    freeze=check()
    if args.check:
        print(json.dumps({"status":"FROZEN_CHECK_OK",**freeze},indent=2))
        return
    if LOCK.exists() or JOURNAL.exists() or OUT.exists():p.error("held-out attempt already exists; preserve the artifacts")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    metadata={"started_at":stamp(),"split":"held_out","mode":"live_one_shot",**freeze,
              "heldout_canonical_sha256":HELD_HASH,**snapshot()}
    # Marker precedes held-out parse and model execution.
    open_attempt(LOCK,JOURNAL,OUT,metadata)
    raw=[c for c in json.loads(DS.read_text(encoding="utf-8"))["cases"] if c["split"]=="held_out"]
    if len(raw)!=10 or canonical(raw)!=HELD_HASH:raise ValueError("held-out canonical hash mismatch")
    requests=prepare_requests(raw)
    candidate=GeoPipeline()
    legacy=candidate._engine()
    metadata["runtime_model"]=legacy.OPENAI_MODEL
    rows=[]
    with JOURNAL.open("x",encoding="utf-8") as f:
        for case,req in requests:
            row=raw_answer(case,req,candidate)
            f.write(json.dumps(row,ensure_ascii=True,allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
            rows.append(row)
            print(row["case_id"],row["status"],row["route"],row["behavior"],flush=True)
    reviewed=[review_row(case,row) for (case,_),row in zip(requests,rows)]
    coverage=[r["evidence_coverage"]["coverage"] for r in reviewed
              if r["evidence_coverage"] is not None and r["evidence_coverage"]["coverage"] is not None]
    summary={"cases":len(reviewed),"runtime_errors":sum(r["status"]=="failed" for r in reviewed),
             "route_matches":sum(r["route_match"] for r in reviewed),
             "route_gate_applicable":sum(r["route_gate_applicable"] for r in reviewed),
             "route_gate_passed":sum(r["route_match"] and r["route_gate_applicable"] for r in reviewed),
             "behavior_matches":sum(r["behavior_match"] for r in reviewed),
             "mean_passage_coverage":mean(coverage) if coverage else None,
             "coverage_cases":len(coverage),
             "semantic_pass_rate":None}
    report={**metadata,"completed_at":stamp(),"summary":summary,"cases":reviewed,
            "limitations":["Semantic correctness/completeness/faithfulness pending independent review; no formal PASS count.",
                           "Passage coverage uses frozen expected phrases; missing/invalid source offsets not guessed.",
                           "Legacy held-out schema is not fully supported by structured fact scorer; no fabricated scores.",
                           "Dependency and input snapshot recorded now; exact equality to development environment not established.",
                           "Token usage/cost not instrumented, one-shot results must not be used for tuning."]}
    with OUT.open("x",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=True,indent=2,allow_nan=False)
    print(json.dumps({"output":str(OUT.relative_to(ROOT)),**summary}),flush=True)


if __name__=="__main__":
    main()
