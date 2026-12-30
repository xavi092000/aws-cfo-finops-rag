"""Development-only paired QU comparison. No retrieval, engine, response generation or held-out."""
import argparse
import json
import os
from pathlib import Path
from operator_runtime.query_catalog import LocalCatalog, normalize_selection, FILES
from operator_runtime.query_understanding_v4 import capabilities
from operator_runtime.query_understanding_v6 import make_ports_v6, understand_v6
from evaluations.query_understanding_benchmark import (
    ROOT, GEN, JUDGE, REF_PATH, load_development, verify, sha, evaluate_result,
    initialize, collect, write_atomic, summary,
)

MODELS={"mini41":GEN,"mini54":"gpt-5.4-mini-2026-03-17"}
TARGETS=("U01","U09","H08")
CONTROLS=("U02","U04","A28","H06","R03")
IDS=tuple("GEO2-DEV-"+s for s in TARGETS+CONTROLS)
RULES="""
Before writing the JSON plan, independently check:
- identify every requested operation, scope, time grain, comparator and documentary clause;
- distinguish missing user choices from genuinely unavailable data. Do not decide for the user.
  When a comparison lacks a reporting grain, metric, dataset or comparator, ask for all
  materially missing choices. Explain that an outside-selection comparator requires
  changing the selection, without assuming its identity or widening it yourself.
- budget and budget variance are only supported as unfiltered daily-record aggregates.
  A request for a team-level or otherwise filtered budget cannot be silently mapped
  to a different entity or dropped to an aggregate. Clarify the intended scope
  and the supported aggregate alternative unless the metric is explicitly unavailable.
- an explicitly named dataset with no requested filter or grouping means its aggregate;
  never ask for unnecessary product, service or division filters.
- documentary questions, including policy KPIs, are delegated to retrieval, not rejected
  because numerical datasets lack the answer. Preserve every independent documentary
  facet as original spans. If both tasks are supported, answer via the hybrid route.
- for clarify/abstain, route is null, all executable tasks and span selectors empty;
  the message must cover the actual material ambiguity or availability limitation.
- on correction, re-evaluate the entire original request and all prior feedback.
  Do not repeat a rejected task; do not replace a valid answerable request with
  an unnecessary clarification. Check the wire schema before emitting.
"""

def cohort(cases,source):
    if source.get("mode")!="targeted_repair_expanded_v2" or source.get("split")!="development" or source.get("completed")!=22 or source.get("remaining")!=0 or source.get("interrupted"):
        raise ValueError("expected completed development repair")
    lookup={c["case_id"]:c for c in cases}
    rows=source["merged_cases"]; prior={r["case_id"]:r for r in rows}
    if len(rows)!=80 or len(prior)!=80 or set(prior)!=set(lookup):
        raise ValueError("prior case coverage mismatch")
    for cid,r in prior.items():
        c=lookup[cid]
        if r["question"]!=c["question"] or r["expected_behavior"]!=c["expected_behavior"]:
            raise ValueError("prior question mismatch")
    return [lookup[cid] for cid in IDS],prior

def enriched_ports(client,model,context):
    g,j=make_ports_v6(client,model,JUDGE,context)
    def generate(system,payload):
        return g(system+RULES,payload)
    generate.audit=g.audit
    return generate,j

def evaluate(c,ref,gate,calls):
    return {"case_id":c["case_id"],"category":c["category"],"question":c["question"],
            "cohort":"residual" if c["case_id"][-3:] in TARGETS else "control",
            "result":gate,"reference":ref,"evaluation":evaluate_result(gate,ref),
            "model_calls":calls}

def run_case(c,ref,local,client,model):
    period=normalize_selection(c["selection"])
    cap,_=local.for_period(period);context=capabilities(local,period)
    g,j=enriched_ports(client,model,context)
    # Neither reference nor case ID enters model input.
    gate=understand_v6(c["question"],period,cap,context,g,j,max_corrections=1)
    return evaluate(c,ref,gate,{"generator":g.audit,"judge":j.audit})

def metrics(rows):
    out=summary(rows)
    out["cohorts"]={}
    for label in ("residual","control"):
        rs=[r for r in rows if r["cohort"]==label]
        ev=[r["evaluation"]["final"] for r in rs]
        out["cohorts"][label]={"cases":len(rs),"accepted":sum(r["result"]["status"]=="validated" for r in rs),
           "exact":sum(x["status"]=="exact_match" for x in ev),"review":sum(x["status"]=="review" for x in ev),
           "mismatch":sum(x["status"]=="mismatch" for x in ev),"blocked":sum(x["status"]=="no_plan" for x in ev),
           "behavior_matches":sum(x["behavior_match"] is True for x in ev)}
    return out

def main():
    p=argparse.ArgumentParser(__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/query_understanding/model-comparison-v1"))
    p.add_argument("--arm",choices=tuple(MODELS),action="append")
    a=p.parse_args();arms=a.arm or list(MODELS)
    if len(set(arms))!=len(arms):p.error("duplicate arm")
    devpath=ROOT/"evaluations/geo2_benchmark/development.json"
    cases=load_development(devpath);refs=verify(cases)
    run,prior=cohort(cases,json.loads(a.input.read_bytes()))
    local=LocalCatalog(ROOT/"data")
    for c in run:local.for_period(normalize_selection(c["selection"]))
    manifest={"version":"qu-model-comparison-v1","split":"development","judge":JUDGE,
       "input_sha256":sha(a.input),"development_sha256":sha(devpath),"reference_sha256":sha(REF_PATH),
       "data_sha256":{v[0]:sha(ROOT/"data"/v[0]) for v in FILES.values()},
       "source_sha256":{str(f.relative_to(ROOT)):sha(f) for f in [
          Path(__file__).resolve(),ROOT/"evaluations/query_understanding_benchmark.py",
          ROOT/"operator_runtime/query_catalog.py",ROOT/"operator_runtime/knowledge_span_v2.py",
          ROOT/"operator_runtime/knowledge_span_extraction.py",*(ROOT/"operator_runtime").glob("query_understanding*.py")]},
       "order":list(IDS),"max_corrections":1}
    if a.check:
        print(json.dumps({"status":"QU_MODEL_COMPARISON_CHECK_OK","cases_per_arm":len(run),"arms":{x:MODELS[x] for x in arms},
                          "judge":JUDGE,"max_new_model_calls":4*len(run)*len(arms),"target_ids":list(IDS)}));return
    from openai import OpenAI
    client=OpenAI(max_retries=0,timeout=60)
    all_results={}
    for arm in arms:
        out=a.output_dir/arm
        initialize(out,{**manifest,"generator":MODELS[arm]})
        _,interrupted,pending=collect(out,run)
        if interrupted:print(arm,"interrupted, not retried",interrupted,flush=True)
        lookup={c["case_id"]:c for c in run}
        for cid in pending:
            stem=out/"cases"/cid
            with stem.with_suffix(".started").open("x",encoding="utf-8") as f:
                f.write("started\n");f.flush();os.fsync(f.fileno())
            row=run_case(lookup[cid],refs[cid],local,client,MODELS[arm])
            write_atomic(stem.with_suffix(".json"),row)
            print(arm,cid,row["result"]["status"],row["evaluation"]["final"]["status"],flush=True)
        rows,interrupted,pending=collect(out,run)
        result={"completed":len(rows),"interrupted":interrupted,"remaining":len(pending),"summary":metrics(rows),"cases":rows}
        write_atomic(out/"results.json",result)
        all_results[arm]={k:v for k,v in result.items() if k!="cases"}
    historical=[evaluate(c,refs[c["case_id"]],prior[c["case_id"]]["trace"]["gate"],
                      {"generator":[],"judge":[]}) for c in run]
    result={"historical_v6":metrics(historical),"arms":all_results,
         "note":"Both new arms use identical enhanced generator prompt, frozen V6 validation and same judge. Historical arm is not a fresh trial and calls not counted. Exact match is structural, review requires independent semantic assessment. No downstream execution, no held-out."}
    # Each arm is independently journaled; combined summary filename reflects selected arms.
    write_atomic(a.output_dir/("comparison-"+"-".join(arms)+".json"),result)
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
