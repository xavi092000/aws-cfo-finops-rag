"""Targeted V2 span model comparison, explicit live opt-in; no held-out."""
import argparse
import json
import os
import hashlib
from pathlib import Path
from statistics import mean
from operator_runtime.knowledge_span_v2 import candidates,extract_v2
from operator_runtime.knowledge_span_extraction import retrieve_original
from operator_runtime.geo_candidate import Retriever
from evaluations.knowledge_span_pilot import port
from evaluations.knowledge_retrieval_replay import coverage
from evaluations.analytical_engine_replay import authorize,validate_report
from evaluations.query_understanding_benchmark import ROOT,load_development,verify

MODELS=("gpt-4.1-mini-2025-04-14","gpt-5.4-mini-2026-03-17")
JUDGE="gpt-5.4-2026-03-05"

def main():
    p=argparse.ArgumentParser(__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path)
    a=p.parse_args()
    raw=a.input.read_bytes();report=json.loads(raw)
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    lookup={c["case_id"]:c for c in cases};rows=validate_report(report,lookup)
    selected=[r for r in rows if r["category"] in {"knowledge_rag","hybrid"}]
    if len(selected)!=5 or any(not authorize(r["result"]) for r in selected):p.error("unexpected cohort or missing gate approval")
    if a.check:
        for s in selected:
            if s["category"]=="hybrid":
                print(s["case_id"],json.dumps(candidates(lookup[s["case_id"]]["question"])))
        print(json.dumps({"status":"SPAN_V2_CHECK_OK","cases":5,"models":MODELS,"max_api_calls":16}));return
    if a.output is None or a.output.exists():p.error("new --output required")
    if not os.environ.get("OPENAI_API_KEY"):p.error("OPENAI_API_KEY unavailable")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    from openai import OpenAI
    from evaluations.retrieval_experiment import load_retrieval_engines
    e,r=load_retrieval_engines();retriever=Retriever(e,r)
    client=OpenAI(max_retries=0,timeout=60)
    experiments={}
    for model in MODELS:
        audit=[];gen=port(client,model,audit);judge=port(client,JUDGE,audit)
        out=[]
        for s in selected:
            c=lookup[s["case_id"]];gate=s["result"]
            row={"case_id":c["case_id"],"category":c["category"]}
            try:
                x=extract_v2(c["question"],gate,gen,judge);row["extraction"]=x
                if x["status"]=="validated":
                    result=retrieve_original(c["question"],gate,x,retriever);row["retrieval"]=result
                    row["status"]=result["status"];top=result["top_results"]
                else:row["status"]="blocked";top=[]
            except Exception as exc:row.update(status="error",error_type=type(exc).__name__);top=[]
            row["coverage"]=coverage(c["expected_passages"],top);out.append(row)
            print(model,row["case_id"],row["status"],f'{row["coverage"]["matched"]}/{row["coverage"]["expected"]}',flush=True)
        summary={"cases":len(out),"fully_covered":sum(r["coverage"]["recall"]==1 for r in out),
             "mean_recall":mean(r["coverage"]["recall"] for r in out),"matched_passages":sum(r["coverage"]["matched"] for r in out),
             "expected_passages":sum(r["coverage"]["expected"] for r in out),"model_calls":len(audit),
             "blocked":sum(r["status"]=="blocked" for r in out),"errors":sum(r["status"]=="error" for r in out),
             "input_tokens_observed":sum(r.get("prompt_tokens") or 0 for r in audit),
             "output_tokens_observed":sum(r.get("completion_tokens") or 0 for r in audit),
             "usage_missing_calls":sum(r.get("prompt_tokens") is None or r.get("completion_tokens") is None for r in audit)}
        experiments[model]={"summary":summary,"cases":out,"model_calls":audit}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump({"mode":"live_span_comparison","split":"development",
        "input_sha256":hashlib.sha256(raw).hexdigest(),"judge":JUDGE,"experiments":experiments,
        "limitations":"Targeted 5 cases, candidate boundary heuristic and revised prompts. No inference of generalization, no final-answer evaluation, no held-out."},f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:v["summary"] for k,v in experiments.items()},indent=2))
if __name__=="__main__":main()
