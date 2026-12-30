"""Evaluate retrieval from recorded V4 knowledge questions, no API calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from statistics import mean
from operator_runtime.geo_candidate import Retriever, CORPUS_HASH, CONTEXT_K, CONTEXT_BUDGET
from operator_runtime.knowledge_retrieval import execute_knowledge
from evaluations.analytical_engine_replay import authorize, validate_report
from evaluations.query_understanding_benchmark import ROOT, load_development, verify

def norm(text):
    return " ".join(text.casefold().split())

def coverage(passages,selected):
    # Required literal body passages matched only against chunks of the expected source.
    # No credit for document title alone; no claim of semantic answer grounding.
    details=[]
    for p in passages:
        filename=Path(p["source_file"]).name
        texts=[norm(c["text"]) for c in selected if c["filename"]==filename]
        for phrase in p["required_passages"]:
            details.append({"source_file":p["source_file"],"required_passage":phrase,
                            "found":any(norm(phrase) in t for t in texts)})
    if not details:raise ValueError("no passage labels")
    n=sum(d["found"] for d in details)
    return {"matched":n,"expected":len(details),"recall":n/len(details),"details":details}

def replay(report,cases,retriever):
    rows=validate_report(report,cases)
    out=[]
    for saved in rows:
        c=cases[saved["case_id"]]
        if c["category"] not in {"knowledge_rag","hybrid"}:continue
        gate=saved["result"]
        row={"case_id":c["case_id"],"category":c["category"]}
        t=perf_counter()
        if not authorize(gate):
            row.update(status="blocked",coverage=coverage(c["expected_passages"],[]))
        else:
            try:
                result=execute_knowledge(gate,retriever)
                row.update(status=result["status"],retrieval=result,
                           coverage=coverage(c["expected_passages"],result["top_results"]))
            except Exception as exc:
                row.update(status="error",error_type=type(exc).__name__,error=str(exc)[:500],
                           coverage=coverage(c["expected_passages"],[]))
        row["latency_ms"]=round((perf_counter()-t)*1000,3)
        out.append(row)
    return {"mode":"recorded_v4_knowledge_retrieval","split":"development","new_model_api_calls":0,
            "corpus_hash":CORPUS_HASH,"context_k":CONTEXT_K,"context_budget":CONTEXT_BUDGET,
            "summary":{"cases":len(out),"fully_covered":sum(r["coverage"]["recall"]==1 for r in out),
                       "errors":sum(r["status"]=="error" for r in out),"blocked":sum(r["status"]=="blocked" for r in out),
                       "mean_recall":mean(r["coverage"]["recall"] for r in out),
                       "matched_passages":sum(r["coverage"]["matched"] for r in out),
                       "expected_passages":sum(r["coverage"]["expected"] for r in out)},
            "cases":out,"limitations":"Literal required-passage coverage on 5 selected development cases, not semantic answer score; no held-out, generation, or live gate calls."}

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("output exists")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    raw=a.input.read_bytes(); report=json.loads(raw)
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    lookup={c["case_id"]:c for c in cases};validate_report(report,lookup)
    from evaluations.retrieval_experiment import load_retrieval_engines
    embedding,reranker=load_retrieval_engines()
    result=replay(report,lookup,Retriever(embedding,reranker))
    result["input_sha256"]=hashlib.sha256(raw).hexdigest()
    result["candidate_sha256"]=hashlib.sha256((ROOT/"operator_runtime/geo_candidate.py").read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    for r in result["cases"]:
        cov=r["coverage"];print(r["case_id"],r["status"],f"{cov['matched']}/{cov['expected']}",r.get("retrieval",{}).get("context_tokens"))
    print(json.dumps(result["summary"]))
if __name__=="__main__":main()
