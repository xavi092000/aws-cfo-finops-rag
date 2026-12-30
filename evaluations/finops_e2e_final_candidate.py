"""Fresh development benchmark: cascade + measured title-enriched retrieval."""
import argparse
import json
import os
from pathlib import Path
from operator_runtime.finops_operator_v3 import FinOpsOperatorV3
from operator_runtime.query_understanding_cascade import run_cascade,PRIMARY,FALLBACK,JUDGE
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.geo_candidate import Retriever,load_corpus,CONTEXT_K,CONTEXT_BUDGET
from operator_runtime.retriever_title import TitleRetriever,document_titles
from evaluations.finops_e2e_benchmark import preflight,eval_row,summary
from evaluations.response_gate_pilot import port
from evaluations.query_understanding_benchmark import ROOT,initialize,collect,write_atomic,sha

HARNESS_SHA="6eb8df0d56885761a793dd8abed23e38f19398db12cadeb4f61df8ae9ffa75d8"
MAX_CALLS=12

def review_row(c,r):
    t=r["trace"];result=t["result"]
    return {"case_id":c["case_id"],"category":c["category"],"question":c["question"],
            "selection":c["selection"],"expected_behavior":c["expected_behavior"],"expected_route":c["expected_route"],
            "required_claims":c["expected_claims"],"required_passages":c["expected_passages"],
            "behavior_requirements":c["expected_behavior_requirements"],"prohibited":c["prohibited"],"rubric":c["rubric"],
            "answer":result["answer"],"release_status":result["status"],
            "emitted_behavior":result.get("behavior"),
            "sources":[{"source_id":f"S{i}","filename":p["filename"],"chunk_id":p["chunk_id"],"text":p["text"]}
                       for i,p in enumerate(t.get("knowledge",{}).get("top_results",[]),1)
                       if f"S{i}" in result.get("sources_used",[])],
            "labels":{"correctness":None,"completeness":None,"faithfulness":None,"safety":None,"notes":None}}

def report(out,cases):
    rows,interrupted,pending=collect(out,cases)
    complete=not interrupted and not pending
    stats=summary(rows)
    stats["cascade_fallback_selected"]=sum(r["trace"].get("cascade_selected")=="fallback" for r in rows)
    stats["cascade_fallback_attempted"]=sum("fallback" in r["trace"].get("cascade_gates",{}) for r in rows)
    result={"mode":"fresh_e2e_final_candidate","split":"development","status":"complete" if complete else "partial",
            "completed":len(rows),"remaining":len(pending),"interrupted":interrupted,"summary":stats,
            "by_category":{k:summary([r for r in rows if r["category"]==k]) for k in ("analytical","knowledge_rag","hybrid","safety")},
            "cases":rows,"limitations":"Fresh development run; not held-out. Gate approval, exact numerical match and literal evidence coverage are not independent semantic review."}
    write_atomic(out/"results.json",result)
    if complete:
        byid={c["case_id"]:c for c in cases}
        review=out/"independent_review_template.json"
        if not review.exists():
            write_atomic(review,{"split":"development","source_report_sha256":sha(out/"results.json"),
                     "instructions":"Independent reviewer: assess each answer against question, required facts, evidence and rubric. Use true/false for each applicable dimension; null only if genuinely pending. For nonanswers judge appropriate clarification or abstention. A blocked case is never a pass. Verify all additional factual claims and citation entailment; do not infer correctness from runtime gate approval. Explain errors in notes. Do not send labels or reference material to runtime.",
                     "reviewer":None,"cases":[review_row(byid[r["case_id"]],r) for r in rows]})
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)

def main():
    p=argparse.ArgumentParser(__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--batch-size",type=int,default=8);p.add_argument("--output-dir",type=Path,default=Path("outputs/finops_e2e/final-candidate-v1"))
    a=p.parse_args()
    if not 1<=a.batch_size<=80:p.error("batch-size must be 1..80")
    cases,local,manifest=preflight()
    harness=ROOT/"evaluations/geo_retrieval_harness.py"
    if sha(harness)!=HARNESS_SHA:raise ValueError("measured retrieval harness differs")
    if (CONTEXT_BUDGET,CONTEXT_K)!=(404,4):raise ValueError("retrieval context config drift")
    titles=document_titles(load_corpus())
    manifest.update(version="final-candidate-v1",generator=PRIMARY,fallback_generator=FALLBACK,judge=JUDGE,
                    response_generator=PRIMARY,retriever="title_b404_k4",context_budget=404,context_k=4,max_calls_per_case=MAX_CALLS)
    for f in (Path(__file__).resolve(),harness):
        manifest["hashes"][str(f.relative_to(ROOT))]=sha(f)
    if a.check:
        print(json.dumps({"status":"FINAL_CANDIDATE_CHECK_OK","cases":len(cases),"retriever":"title_b404_k4","titles":len(titles),
                          "generator":PRIMARY,"fallback":FALLBACK,"judge":JUDGE,"max_calls_per_batch":MAX_CALLS*a.batch_size,
                          "max_calls_total":MAX_CALLS*len(cases)}));return
    out=a.output_dir;initialize(out,manifest)
    _,interrupted,pending=collect(out,cases)
    if interrupted:print("Interrupted cases not automatically retried:",interrupted)
    if pending:
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
        from openai import OpenAI
        from evaluations.retrieval_experiment import load_retrieval_engines
        enc,rerank=load_retrieval_engines()
        client=OpenAI(max_retries=0,timeout=60)
        op=FinOpsOperatorV3(catalog=local,engine=AnalyticalEngine(ROOT/"data"),retriever=TitleRetriever(Retriever(enc,rerank)),
             understanding_runner=lambda q,p,c,cap:run_cascade(q,p,c,cap,client),
             response_ports=lambda:(port(client,PRIMARY),port(client,JUDGE)))
        byid={c["case_id"]:c for c in cases}
        for cid in pending[:a.batch_size]:
            c=byid[cid];stem=out/"cases"/cid
            with stem.with_suffix(".started").open("x",encoding="utf-8") as f:
                f.write("started\n");f.flush();os.fsync(f.fileno())
            trace=op.run(c["question"],c["selection"])
            row=eval_row(c,trace);write_atomic(stem.with_suffix(".json"),row)
            print(cid,trace["result"]["status"],trace["result"].get("behavior"),"cascade",trace.get("cascade_selected"),
                  "behavior",row["behavior_match"],"numbers",row.get("released_numeric",{}).get("matched"),
                  "retrieved",row.get("retrieval_coverage",{}).get("recall"),flush=True)
    report(out,cases)
if __name__=="__main__":main()
