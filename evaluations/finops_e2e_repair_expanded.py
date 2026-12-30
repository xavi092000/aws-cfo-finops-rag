"""Targeted V2 + Expanded retrieval. Preserve prior artifacts; no held-out."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from operator_runtime.query_catalog import LocalCatalog,normalize_selection
from operator_runtime.query_understanding_v4 import capabilities
from operator_runtime.query_understanding_v6 import assumption_issues,make_ports_v6
from operator_runtime.response_gate import SAFE
from operator_runtime.response_gate_v2 import respond_v2
from operator_runtime.finops_operator_v2 import FinOpsOperatorV2
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.geo_candidate import Retriever
from operator_runtime.retriever_expanded import ExpandedRetriever
from operator_runtime.knowledge_retrieval import execute_knowledge
from evaluations.response_gate_pilot import port
from evaluations.finops_e2e_benchmark import eval_row,summary,preflight
from evaluations.finops_e2e_repair import cohort
from evaluations.query_understanding_benchmark import ROOT,GEN,JUDGE,initialize,collect,write_atomic,sha

def targets_for(source,cases):
    targets,prior=cohort(source,cases)
    for cid,row in prior.items():
        if cid not in targets and row["trace"]["result"]["status"]=="released" and row.get("cited_passage_coverage",{}).get("recall",1)<1:
            targets[cid]="retrieval_and_response"
    # Response-only rows containing a documentary task get current retrieval.
    for cid,kind in list(targets.items()):
        if kind=="response_only" and prior[cid]["trace"].get("gate",{}).get("plan",{}).get("knowledge_questions"):
            targets[cid]="retrieval_and_response"
    return targets,prior

def validate_prior_manifest(path):
    """Reject source/data drift before reusing stored financial calculations."""
    p=path.parent/"manifest.json";m=json.loads(p.read_text(encoding="utf-8"))
    if m.get("version")!="e2e-v1" or m.get("split")!="development" or m.get("generator")!=GEN or m.get("judge")!=JUDGE:
        raise ValueError("incorrect V1 manifest")
    for name,digest in m["hashes"].items():
        f=(ROOT/name).resolve()
        if not f.is_relative_to(ROOT.resolve()) or sha(f)!=digest:
            raise ValueError("V1 frozen source/data drift: "+name)
    return sha(p)

def replay_downstream(c,old,local,retriever,g,j):
    """Use approved old plan and computed facts; recheck local scope, retrieve anew."""
    start=perf_counter();stage="query_understanding"
    trace={"gate":old["gate"],"model_calls":{"response_generator":g.audit,"response_judge":j.audit}}
    try:
        gate=old["gate"];plan=gate["plan"];period=normalize_selection(c["selection"])
        cap,_=local.for_period(period)
        from operator_runtime.query_understanding import Understanding
        validated=Understanding.model_validate(plan)
        if gate.get("status")!="validated" or cap.errors(validated,period) or assumption_issues(c["question"],plan,cap,capabilities(local,period)):
            raise ValueError("prior plan is not authorized by current controls")
        if "analytical" in old:trace["analytical"]=old["analytical"]
        if validated.knowledge_questions:
            stage="knowledge_retrieval"
            trace["knowledge"]=execute_knowledge(gate,retriever)
            if trace["knowledge"]["status"]!="retrieved":raise ValueError("retrieval incomplete")
        stage="response_gate"
        trace["result"]=respond_v2(c["question"],gate,trace.get("analytical"),trace.get("knowledge"),generator=g,judge=j)
        if trace["result"]["status"]!="released":trace["result"]["block_stage"]=stage
    except Exception as exc:
        trace["result"]={"status":"blocked","answer":SAFE,"block_stage":stage,"error_type":type(exc).__name__}
    trace["latency_ms"]=round((perf_counter()-start)*1000,3)
    return trace

def main():
    p=argparse.ArgumentParser(__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--check",action="store_true");mode.add_argument("--live",action="store_true")
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output-dir",type=Path,default=Path("outputs/finops_e2e/repair-expanded-v2"))
    p.add_argument("--batch-size",type=int,default=8);a=p.parse_args()
    if not 1<=a.batch_size<=80:p.error("batch-size must be 1..80")
    dev,local,current=preflight();cases={c["case_id"]:c for c in dev}
    source=json.loads(a.input.read_bytes());targets,prior=targets_for(source,cases)
    original_manifest=validate_prior_manifest(a.input)
    order=[cases[cid] for cid in targets]
    # Review scope/safety repairs first, then other intent failures, then reuse-only work.
    order.sort(key=lambda c:(targets[c["case_id"]]!="qu_and_downstream",c["category"]!="safety",c["case_id"]))
    manifest={**current,"version":"targeted_repair_expanded_v2","input_sha256":sha(a.input),"original_manifest_sha256":original_manifest,
              "retriever":"expanded","order":[c["case_id"] for c in order],"targets":targets,
              "runner_sha256":sha(Path(__file__)),"repair_runner_sha256":sha(ROOT/"evaluations/finops_e2e_repair.py")}
    info={"targets":len(targets),"qu_and_downstream":sum(k=="qu_and_downstream" for k in targets.values()),
          "retrieval_and_response":sum(k=="retrieval_and_response" for k in targets.values()),
          "response_only":sum(k=="response_only" for k in targets.values()),"not_reexecuted":80-len(targets)}
    info["max_model_calls"]=8*info["qu_and_downstream"]+4*info["retrieval_and_response"]+info["response_only"]
    if a.check:
        print(json.dumps({"status":"EXPANDED_REPAIR_CHECK_OK",**info,"retrieval":"expanded","target_ids":manifest["order"]}));return
    out=a.output_dir;initialize(out,manifest);_,interrupted,pending=collect(out,order)
    if interrupted:print("Interrupted cases not automatically retried:",interrupted)
    if pending:
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
        from openai import OpenAI
        from evaluations.retrieval_experiment import load_retrieval_engines
        enc,rerank=load_retrieval_engines();retriever=ExpandedRetriever(Retriever(enc,rerank),"expanded")
        client=OpenAI(max_retries=0,timeout=60)
        op=FinOpsOperatorV2(catalog=local,engine=AnalyticalEngine(ROOT/"data"),retriever=retriever,
                           understanding_ports=lambda cap:make_ports_v6(client,GEN,JUDGE,cap),response_ports=lambda:(port(client,GEN),port(client,JUDGE)))
        for cid in pending[:a.batch_size]:
            c=cases[cid];kind=targets[cid];stem=out/"cases"/cid
            with stem.with_suffix(".started").open("x",encoding="utf-8") as f:f.write("started");f.flush();os.fsync(f.fileno())
            if kind=="qu_and_downstream":
                trace=op.run(c["question"],c["selection"])
            else:
                trace=replay_downstream(c,prior[cid]["trace"],local,retriever,port(client,GEN),port(client,JUDGE))
            row=eval_row(c,trace);row["repair_stage"]=kind;write_atomic(stem.with_suffix(".json"),row)
            print(cid,kind,trace["result"]["status"],trace["result"].get("behavior"),"behavior",row["behavior_match"],
                  "numbers",row.get("released_numeric",{}).get("matched"),"retrieved",row.get("retrieval_coverage",{}).get("recall"),flush=True)
    rows,interrupted,pending=collect(out,order);merged={**prior,**{r["case_id"]:r for r in rows}}
    merged_rows=[merged[c["case_id"]] for c in dev]
    result={"mode":"targeted_repair_expanded_v2","split":"development","completed":len(rows),"remaining":len(pending),"interrupted":interrupted,"target_summary":summary(rows),
            "prior_target_summary":summary([prior[r["case_id"]] for r in rows]),"merged_development_summary":summary(merged_rows),
            "cases":rows,"merged_cases":merged_rows,"limitations":"Targeted rereun; remaining V1 cases reused. Merged metrics are diagnostic only, not a fresh V2 benchmark. Gate approval is not independent semantic accuracy. Expanded did not recover every missing document in prior ablation."}
    write_atomic(out/"results.json",result);print(json.dumps({k:v for k,v in result.items() if k not in ("cases","merged_cases")}))
if __name__=="__main__":main()
