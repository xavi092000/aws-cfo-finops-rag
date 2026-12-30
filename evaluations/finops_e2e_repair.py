"""Targeted development repair; reuse saved executions for response-only blocks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from operator_runtime.query_catalog import LocalCatalog,normalize_selection
from operator_runtime.query_understanding_v4 import capabilities
from operator_runtime.query_understanding_v51 import normalize_v51
from operator_runtime.query_understanding_v6 import assumption_issues,make_ports_v6,wire_issues
from operator_runtime.response_gate_v2 import respond_v2
from operator_runtime.finops_operator_v2 import FinOpsOperatorV2
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.geo_candidate import Retriever
from evaluations.response_gate_pilot import port
from evaluations.finops_e2e_benchmark import eval_row,summary
from evaluations.query_understanding_benchmark import ROOT,load_development,verify,GEN,JUDGE,initialize,collect,write_atomic,sha

def cohort(source,cases):
    if source.get("mode")!="fresh_e2e_development" or source.get("split")!="development" or source.get("status")!="complete":raise ValueError("completed development report required")
    rows=source["cases"];ids=[r["case_id"] for r in rows]
    if len(ids)!=80 or set(ids)!=set(cases):raise ValueError("unexpected cohort")
    targets={};prior={}
    for r in rows:
        c=cases[r["case_id"]]
        if r["question"]!=c["question"]:raise ValueError("question mismatch")
        prior[r["case_id"]]=r
        result=r["trace"]["result"]
        if result.get("block_stage")=="query_understanding" or not r["behavior_match"] and result["status"]=="released":
            targets[r["case_id"]]="qu_and_downstream"
        elif result.get("block_stage")=="response_gate":
            targets[r["case_id"]]="response_only"
    return targets,prior

def check(source,cases,local):
    targets,prior=cohort(source,cases);rows=[]
    for cid,kind in targets.items():
        c=cases[cid];selection=normalize_selection(c["selection"])
        cat,_=local.for_period(selection);ctx=capabilities(local,selection);t=prior[cid]["trace"];gate=t.get("gate",{})
        row={"case_id":cid,"repair_stage":kind,"prior_status":t["result"]["status"]}
        if gate.get("plan"):row["new_assumption_issues"]=assumption_issues(c["question"],gate["plan"],cat,ctx)
        wires=[]
        for g in t.get("model_calls",{}).get("qu_generator",[]):
            if "wire_output" not in g:continue
            try:normalize_v51(json.dumps(g["wire_output"]),c["question"]);wires.append({"status":"structurally_valid"})
            except (ValueError,TypeError) as exc:wires.append({"status":"recoverable_feedback","issues":wire_issues(exc)})
        row["wire_diagnosis"]=wires;rows.append(row)
    return {"targets":len(targets),"qu_targets":sum(v=="qu_and_downstream" for v in targets.values()),"response_targets":sum(v=="response_only" for v in targets.values()),"rows":rows}

def main():
    p=argparse.ArgumentParser(__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output-dir",type=Path,default=Path("outputs/finops_e2e/repair-v2"))
    p.add_argument("--batch-size",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.batch_size<=19:p.error("batch-size must be 1..19")
    source=json.loads(a.input.read_bytes());dev=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(dev)
    cases={c["case_id"]:c for c in dev};local=LocalCatalog(ROOT/"data");targets,prior=cohort(source,cases)
    diagnosis=check(source,cases,local)
    ordered=[cases[i] for i in targets];ordered.sort(key=lambda c:(targets[c["case_id"]]!="qu_and_downstream",c["case_id"]))
    manifest={"mode":"targeted_repair_v2","input_sha256":sha(a.input),"order":[c["case_id"] for c in ordered],"generator":GEN,"judge":JUDGE,
              "hashes":{f:sha(ROOT/f) for f in ["operator_runtime/query_understanding_v6.py","operator_runtime/response_gate_v2.py","operator_runtime/finops_operator_v2.py","data/chunks_geo_d.json","evaluations/finops_e2e_repair.py"]}}
    if a.check:
        print(json.dumps({"status":"REPAIR_V2_CHECK_OK",**diagnosis,"max_calls_per_batch":8*a.batch_size}));return
    initialize(a.output_dir,manifest);_,interrupted,pending=collect(a.output_dir,ordered)
    if interrupted:print("Interrupted cases not retried:",interrupted)
    if pending:
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
        from openai import OpenAI
        from evaluations.retrieval_experiment import load_retrieval_engines
        client=OpenAI(max_retries=0,timeout=60)
        engine=AnalyticalEngine(ROOT/"data");enc,rerank=load_retrieval_engines()
        op=FinOpsOperatorV2(catalog=local,engine=engine,retriever=Retriever(enc,rerank),understanding_ports=lambda ctx:make_ports_v6(client,GEN,JUDGE,ctx),response_ports=lambda:(port(client,GEN),port(client,JUDGE)))
        for cid in pending[:a.batch_size]:
            c=cases[cid];kind=targets[cid];stem=a.output_dir/"cases"/cid
            with stem.with_suffix(".started").open("x",encoding="utf-8") as f:f.write("started");f.flush();os.fsync(f.fileno())
            if kind=="qu_and_downstream":trace=op.run(c["question"],c["selection"])
            else:
                old=prior[cid]["trace"];g=port(client,GEN);j=port(client,JUDGE)
                from time import perf_counter
                t=perf_counter()
                result=respond_v2(c["question"],old["gate"],old.get("analytical"),old.get("knowledge"),generator=g,judge=j)
                if result["status"]!="released":result["block_stage"]="response_gate"
                trace={k:old[k] for k in ("gate","analytical","knowledge") if k in old}
                trace.update(result=result,model_calls={"response_generator":g.audit,"response_judge":j.audit},latency_ms=round((perf_counter()-t)*1000,3))
            row=eval_row(c,trace);row["repair_stage"]=kind;write_atomic(stem.with_suffix(".json"),row)
            print(cid,kind,trace["result"]["status"],trace["result"].get("behavior"),"behavior",row["behavior_match"],"numbers",row.get("released_numeric",{}).get("matched"),flush=True)
    rows,interrupted,pending=collect(a.output_dir,ordered)
    merged={**prior,**{r["case_id"]:r for r in rows}}
    result={"mode":"targeted_repair_v2","split":"development","completed":len(rows),"remaining":len(pending),"interrupted":interrupted,"target_summary":summary(rows),
            "prior_target_summary":summary([prior[r["case_id"]] for r in rows]),"merged_development_summary":summary(list(merged.values())),
            "cases":rows,"limitations":"Selected corrections, not a fresh global benchmark. Retrieval unchanged. Reused execution evidence for response-only rows. Gate approval not independent semantic evaluation."}
    write_atomic(a.output_dir/"results.json",result);print(json.dumps({k:v for k,v in result.items() if k!="cases"}))
if __name__=="__main__":main()
