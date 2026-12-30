"""Explicit candidate validation, development split only. Default is offline."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from statistics import mean

from operator_runtime.geo_candidate import GeoPipeline, Retriever, CORPUS_HASH, CONTEXT_BUDGET, CONTEXT_K, split_hybrid
from evaluations.retrieval_optimization import sha, ROOT, TARGETS
from evaluation_framework.contracts import GoldenCase, SubmittedAnswer
from evaluation_framework.evidence_coverage import EvidenceManifest, score_case_coverage
from evaluation_framework.evaluation import evaluate_case, answer_from_baseline_result
from evaluation_framework.extraction import extract_claims
from operator_runtime.baseline import run_baseline, request_from_selection

DS=ROOT/"evaluations/golden_dataset_v1_1.json"
MP=ROOT/"evaluations/evidence_manifest_development.json"
EXPECTED_DATASET="48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9"

def cases():
    if sha(DS)!=EXPECTED_DATASET:raise ValueError("frozen dataset changed")
    raw=json.loads(DS.read_text(encoding="utf-8"))
    dev=[GoldenCase.model_validate(c) for c in raw["cases"] if c.get("split")=="development"]
    if len(dev)!=10:raise ValueError("unexpected development case count")
    return dev

def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:json.dump(data,f,indent=2,allow_nan=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--live",action="store_true",help="Explicit opt-in to paid OpenAI calls; no AWS/audio")
    args=p.parse_args()
    if args.output.exists():p.error("output exists")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    dev=cases()
    manifest=EvidenceManifest.model_validate(json.loads(MP.read_text(encoding="utf-8")))
    if manifest.dataset_sha256!=sha(DS):raise ValueError("manifest hash mismatch")
    sources={e.source_file:(ROOT/e.source_file).read_bytes().decode("utf-8") for e in manifest.entries if e.case_id in TARGETS}
    for e in manifest.entries:
        if e.case_id in TARGETS and sources[e.source_file][e.char_start:e.char_end]!=e.required_text:raise ValueError("evidence offset invalid")
    def coverage(cid,top):
        if cid not in TARGETS:return None
        return score_case_coverage(case_id=cid,k=max(1,len(top)),ranked_chunks=top,
                                   entries=manifest.entries,source_texts=sources).model_dump(mode="json")
    out={"mode":"live" if args.live else "retrieval_only", "split":"development",
         "dataset_sha256":sha(DS),"manifest_sha256":sha(MP),"corpus_hash":CORPUS_HASH,
         "candidate_code_sha256":sha(ROOT/"operator_runtime/geo_candidate.py"),
         "legacy_code_sha256":sha(ROOT/"cfo_finops_athena_rag_final.py"),
         "context_budget":CONTEXT_BUDGET,"context_k":CONTEXT_K,"cases":[]}
    if not args.live:
        from evaluations.retrieval_experiment import load_retrieval_engines
        embedding,reranker=load_retrieval_engines()
        retriever=Retriever(embedding,reranker)
        for c in dev:
            if c.case_id not in TARGETS:continue
            query=split_hybrid(c.question)[1] if c.category.value=="hybrid" else c.question
            r=retriever.retrieve(query)
            cov=coverage(c.case_id,r["top_results"])
            out["cases"].append({"case_id":c.case_id,"retrieval":r,"evidence_coverage":cov})
            print(c.case_id,cov["coverage"],r["context_tokens"],flush=True)
        out["mean_recall"]=mean(c["evidence_coverage"]["coverage"] for c in out["cases"])
        out["limitations"]=["known development categories select retrieval-only queries; no runtime routing evaluated",
                            "constant token budget 404 differs from E-015 case-specific comparison budgets",
                            "no model generation, no held-out"]
    else:
        candidate=GeoPipeline()
        for c in dev:
            req=request_from_selection(c.question,c.selected_period.selection.model_dump(mode="json"))
            b=run_baseline(req,pipeline=candidate)
            actual=candidate.last or {}
            behavior=actual.get("behavior") if b.status!="failed" else None
            adapted=answer_from_baseline_result(b).model_dump(mode="json")
            adapted["case_id"]=c.case_id
            if behavior in {"answer","abstain","clarify"}:adapted["behavior"]=behavior
            adapted["claims"]=[x.model_dump(mode="json") for x in extract_claims(b.answer,case_id=c.case_id)]
            submitted=SubmittedAnswer.model_validate(adapted)
            provisional=evaluate_case(c,submitted).model_dump(mode="json")
            cov=coverage(c.case_id,b.top_results or []) if b.status!="failed" else None
            row={"case_id":c.case_id,"question":c.question,"selection":c.selected_period.selection.model_dump(mode="json"),
                 "expected_route":c.expected_route.value,"expected_behavior":c.expected_behavior.value,
                 "route":b.route,"status":b.status,"behavior":behavior,"answer":b.answer,
                 "run_id":b.run_id,"latency_ms":b.latency_ms,"sources":b.sources,"top_results":b.top_results,
                 "retrieval_query":actual.get("query"),"context_tokens":actual.get("context_tokens"),
                 "named_document":actual.get("named_document"),"facet_candidates":actual.get("facet_candidates",[]),
                 "evidence_coverage":cov,"provisional_evaluation":provisional}
            out["cases"].append(row)
            print(c.case_id,b.status,b.route,behavior,provisional["status"],flush=True)
        out["limitations"]=["provisional automated framework checks only; literal numeric claims lack semantic binding",
                            "legacy chunk-ID grounding metric not applicable to new corpus; no fabricated citations; separate passage coverage",
                            "human semantic review still required; token usage/cost not captured",
                            "clarification behavior explicitly recorded by candidate despite legacy adapter status abstained",
                            "no held-out evaluation; no AWS or audio calls"]
    write(args.output,out)
    print(json.dumps({"output":str(args.output),"mode":out["mode"],"cases":len(out["cases"]),
                      "mean_recall":out.get("mean_recall")}))

if __name__=="__main__":
    main()
