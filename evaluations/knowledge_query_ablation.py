"""GEO development-only comparison of original text spans, V4 questions and fusion."""
import argparse
import json
import os
import hashlib
from pathlib import Path
from time import perf_counter
from statistics import mean
from operator_runtime.geo_candidate import Retriever, CONTEXT_K, CONTEXT_BUDGET, CORPUS_HASH, format_context
from operator_runtime.knowledge_retrieval import execute_knowledge
from evaluations.knowledge_retrieval_replay import coverage
from evaluations.analytical_engine_replay import authorize, validate_report
from evaluations.query_understanding_benchmark import ROOT, load_development, verify

# Manual verbatim query-span annotations (not a learned or runtime extractor).
# These are substrings of user questions only, without expected evidence/answers.
SPANS={
 "GEO2-DEV-H09":"in the policy context, how should responsibility be shared between the central practice and product/platform teams?",
 "GEO2-DEV-H10":"what principles should govern allocation transparency, shared costs, unallocated cost, and owner challenge rights?",
 "GEO2-DEV-H11":"What should the assistant produce to support a monthly business review?",
 "GEO2-DEV-R01":"How should the assistant approach cost remediation requests from technical owners?",
 "GEO2-DEV-H01":"What are the focus areas and intended outcome of the value optimization stage?"
}
def original_span(case):
    span=SPANS[case["case_id"]]
    if case["question"].count(span)!=1:raise ValueError("verbatim span not unique")
    return span

def fuse(a,b,count):
    """Equal-weight RRF (k=60) on final available chunks, one global cap.
    Exact score ties favor original rank, then rewritten rank and stable ID.
    """
    scores={}; rows={}; positions={}
    for j,results in enumerate((a,b)):
        seen=set()
        for i,row in enumerate(results,1):
            key=(row["filename"],str(row["chunk_id"]))
            if key in seen:continue
            seen.add(key)
            if key in rows and rows[key]["text"]!=row["text"]:raise ValueError("conflicting chunk identity")
            rows.setdefault(key,row)
            scores[key]=scores.get(key,0)+1/(60+i)
            positions.setdefault(key,[999,999])[j]=i
    ordered=sorted(scores,key=lambda k:(-scores[k],*positions[k],k))
    selected=[]
    for key in ordered:
        if len(selected)>=CONTEXT_K:break
        row=rows[key]
        if count(format_context(selected+[row]))<=CONTEXT_BUDGET:
            selected.append(row)
    return selected

def measure(case,top,count,ms):
    context=format_context(top)
    tokens=count(context)
    if len(top)>CONTEXT_K or tokens>CONTEXT_BUDGET:raise ValueError("context cap violated")
    return {"retrieved":top,"context":context,"context_tokens":tokens,
            "latency_ms":round(ms,3),"coverage":coverage(case["expected_passages"],top)}
def evaluate(report,cases,retriever):
    rows=validate_report(report,cases)
    out=[]
    for saved in rows:
        cid=saved["case_id"]
        if cid not in SPANS:continue
        c=cases[cid];gate=saved["result"]
        if not authorize(gate):raise ValueError("targeted case lacks recorded approval: "+cid)
        q=original_span(c)
        t=perf_counter();a=retriever.retrieve(q);ams=(perf_counter()-t)*1000
        t=perf_counter();b=execute_knowledge(gate,retriever);bms=(perf_counter()-t)*1000
        t=perf_counter();mixed=fuse(a["top_results"],b["top_results"],retriever.count)
        cms=(perf_counter()-t)*1000
        strategies={
            "A_original":measure(c,a["top_results"],retriever.count,ams),
            "B_v4":measure(c,b["top_results"],retriever.count,bms),
            "C_fusion":measure(c,mixed,retriever.count,ams+bms+cms)}
        out.append({"case_id":cid,"original_query":q,"v4_queries":b["queries"],"strategies":strategies,
                    "original_trace":a,"v4_trace":b,"fusion_only_ms":round(cms,3)})
    summary={}
    for k in ("A_original","B_v4","C_fusion"):
        vals=[r["strategies"][k] for r in out]
        summary[k]={"cases":len(vals),"fully_covered":sum(v["coverage"]["recall"]==1 for v in vals),
                    "mean_recall":mean(v["coverage"]["recall"] for v in vals),
                    "matched_passages":sum(v["coverage"]["matched"] for v in vals),
                    "expected_passages":sum(v["coverage"]["expected"] for v in vals),
                    "total_context_tokens":sum(v["context_tokens"] for v in vals),
                    "mean_latency_ms":mean(v["latency_ms"] for v in vals)}
    return {"mode":"offline_query_formulation_ablation","split":"development","new_model_api_calls":0,
            "corpus_hash":CORPUS_HASH,"context_budget":CONTEXT_BUDGET,"context_k":CONTEXT_K,
            "summary":summary,"cases":out,
            "limitations":"Manual original text spans on 5 targeted cases, not an automated extractor. C fuses final capped results, equal RRF k=60. C latency is sum of A and B retrieval plus fusion (serial estimate with reused outputs); no API latency included. Not generalization, no final-answer or held-out evaluation."}

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("output exists")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    raw=a.input.read_bytes();report=json.loads(raw)
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    lookup={c["case_id"]:c for c in cases};validate_report(report,lookup)
    for cid in SPANS:original_span(lookup[cid])
    from evaluations.retrieval_experiment import load_retrieval_engines
    e,r=load_retrieval_engines()
    result=evaluate(report,lookup,Retriever(e,r))
    result["input_sha256"]=hashlib.sha256(raw).hexdigest()
    result["candidate_sha256"]=hashlib.sha256((ROOT/"operator_runtime/geo_candidate.py").read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    for row in result["cases"]:
        print(row["case_id"],json.dumps({k:{"coverage":v["coverage"]["recall"],"tokens":v["context_tokens"]} for k,v in row["strategies"].items()}))
    print(json.dumps(result["summary"],indent=2))
if __name__=="__main__":main()
