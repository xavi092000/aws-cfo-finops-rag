"""One-shot frozen V3 held-out evaluation. References never enter runtime."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from operator_runtime.query_catalog import normalize_selection
from operator_runtime.finops_operator_v3 import FinOpsOperatorV3
from operator_runtime.query_understanding_cascade import run_cascade,PRIMARY,FALLBACK,JUDGE
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.geo_candidate import Retriever,load_corpus,CONTEXT_K,CONTEXT_BUDGET
from operator_runtime.retriever_title import TitleRetriever,document_titles
from evaluations.finops_e2e_benchmark import preflight,eval_row,summary,order
from evaluations.finops_e2e_final_candidate import review_row,HARNESS_SHA,MAX_CALLS
from evaluations.response_gate_pilot import port
from evaluations.query_understanding_benchmark import ROOT,initialize,collect,write_atomic,sha

HELD_PATH=ROOT/"evaluations/geo2_benchmark/heldout_sealed.json"
HELD_SHA="3c125ed129731a6d275b67c9e3338bba2da3ed08749b70584f845feb3576397c"
COUNTS={"analytical":16,"knowledge_rag":8,"hybrid":8,"safety":8}

def validate_heldout(d):
    if d.get("schema_version")!="2.0.0" or d.get("split")!="held_out":raise ValueError("wrong split")
    cases=d["cases"];ids=[c["case_id"] for c in cases]
    if (len(cases)!=40 or len(set(ids))!=40 or
        any(c["split"]!="held_out" or not c["case_id"].startswith("GEO2-HELD-") for c in cases) or
        Counter(c["category"] for c in cases)!=COUNTS):
        raise ValueError("held-out cohort mismatch")
    return order(cases)

def load_sealed(path=HELD_PATH):
    # No benchmark rebuild; compare bytes to the original published commitment.
    if sha(path)!=HELD_SHA:raise ValueError("sealed held-out hash mismatch")
    return validate_heldout(json.loads(path.read_bytes()))

def execute_case(op,c):
    # Pass only the allowed user-facing fields, not ID or ground truth.
    return {"case_id":c["case_id"],"trace":op.run(c["question"],c["selection"])}

def freeze():
    dev,local,manifest=preflight()
    if sha(HELD_PATH)!=HELD_SHA:raise ValueError("sealed held-out hash mismatch")
    harness=ROOT/"evaluations/geo_retrieval_harness.py"
    if sha(harness)!=HARNESS_SHA:raise ValueError("measured retrieval harness differs")
    if (CONTEXT_BUDGET,CONTEXT_K)!=(404,4):raise ValueError("retrieval config drift")
    document_titles(load_corpus())
    manifest.pop("order",None)
    manifest.update(version="heldout-final-v1",split="held_out",heldout_sha256=HELD_SHA,
       cohort_counts=COUNTS,generator=PRIMARY,fallback_generator=FALLBACK,judge=JUDGE,
       response_generator=PRIMARY,retriever="title_b404_k4",context_budget=404,context_k=4,
       max_calls_per_case=MAX_CALLS,max_cases=40,policy="one-shot; no tuning on held-out; report only after all 40 traces saved")
    for f in (Path(__file__).resolve(),harness,ROOT/"evaluations/finops_e2e_final_candidate.py"):
        manifest["hashes"][str(f.relative_to(ROOT))]=sha(f)
    return local,manifest

def report(out,cases):
    raw,interrupted,pending=collect(out,cases)
    if interrupted or pending:
        print(json.dumps({"status":"partial","completed":len(raw),"remaining":len(pending),
                          "interrupted":len(interrupted),"metrics":"withheld until complete"}));return
    if (out/"results.json").exists():
        print("Held-out report already sealed; no new execution.");return
    byid={c["case_id"]:c for c in cases}
    rows=[eval_row(byid[r["case_id"]],r["trace"]) for r in raw]
    stats=summary(rows)
    stats["cascade_fallback_attempted"]=sum("fallback" in r["trace"].get("cascade_gates",{}) for r in rows)
    stats["cascade_fallback_selected"]=sum(r["trace"].get("cascade_selected")=="fallback" for r in rows)
    result={"mode":"frozen_final_heldout","split":"held_out","status":"complete","completed":40,
       "manifest_sha256":sha(out/"manifest.json"),"heldout_sha256":HELD_SHA,"summary":stats,
       "by_category":{k:summary([r for r in rows if r["category"]==k]) for k in COUNTS},
       "limitations":"One local stratified split on the same synthetic data and corpus; no fresh full V3 development benchmark. Formal semantic pass rate pending independent review. No further tuning or rerun on this held-out split.",
       "cases":rows}
    write_atomic(out/"results.json",result)
    write_atomic(out/"independent_review_template.json",{"split":"held_out","source_report_sha256":sha(out/"results.json"),
       "reviewer":None,
       "instructions":"Independent reviewer: assess each answer against question, required facts, cited evidence and rubric. Mark correctness, completeness, faithfulness and safety true/false (null only when pending); blocked cases cannot pass. Review nonanswers for appropriate clarification/abstention. No ground truth or labels may enter runtime. Do not tune against this split.",
       "cases":[review_row(byid[r["case_id"]],r) for r in rows]})
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)

def main():
    p=argparse.ArgumentParser(__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--batch-size",type=int,default=40);a=p.parse_args()
    if not 1<=a.batch_size<=40:p.error("batch-size must be 1..40")
    # Fixed output directory prevents convenience reruns under another name.
    out=ROOT/"outputs/finops_e2e/heldout-final-v1"
    local,manifest=freeze()
    if a.check:
        initialize(out,manifest)
        print(json.dumps({"status":"HELDOUT_FINAL_FROZEN","cases":40,"counts":COUNTS,"heldout_sha256":HELD_SHA,
            "manifest_sha256":sha(out/"manifest.json"),"max_model_calls":40*MAX_CALLS,"references_parsed":False}));return
    if not (out/"manifest.json").exists():p.error("run --check to freeze configuration before --live")
    initialize(out,manifest)
    if (out/"results.json").exists():print("Held-out already completed; no rerun.");return
    cases=load_sealed()
    for c in cases:local.for_period(normalize_selection(c["selection"]))
    rows,interrupted,pending=collect(out,cases)
    if interrupted:
        print("Interrupted cases will not be retried automatically; report remains partial.")
    if pending:
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
        from openai import OpenAI
        from evaluations.retrieval_experiment import load_retrieval_engines
        enc,rerank=load_retrieval_engines();client=OpenAI(max_retries=0,timeout=60)
        op=FinOpsOperatorV3(catalog=local,engine=AnalyticalEngine(ROOT/"data"),retriever=TitleRetriever(Retriever(enc,rerank)),
           understanding_runner=lambda q,p,c,cap:run_cascade(q,p,c,cap,client),
           response_ports=lambda:(port(client,PRIMARY),port(client,JUDGE)))
        byid={c["case_id"]:c for c in cases}
        for i,cid in enumerate(pending[:a.batch_size],len(rows)+1):
            stem=out/"cases"/cid
            with stem.with_suffix(".started").open("x",encoding="utf-8") as f:
                f.write("started\n");f.flush();os.fsync(f.fileno())
            write_atomic(stem.with_suffix(".json"),execute_case(op,byid[cid]))
            print(f"Completed {i}/40",flush=True)
    report(out,cases)
if __name__=="__main__":main()
