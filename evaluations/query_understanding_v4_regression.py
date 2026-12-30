"""Paired targeted regression; V3 frozen; references only evaluated post-call."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from operator_runtime.query_catalog import LocalCatalog,normalize_selection,FILES
from operator_runtime.query_understanding import understand
from operator_runtime.query_understanding_v4 import capabilities,make_port,specialized_schema
from evaluations.query_understanding_benchmark import (GEN,JUDGE,FROZEN,ROOT,verify,sha,score,
    load_development,initialize,collect,write_atomic,summary)

SUFFIXES=("A07","A16","A29","H09","H10","H11","A06","U01","U05","U06","U09","U13",
          "A01","R01","H01","U11")
IDS=tuple("GEO2-DEV-"+x for x in SUFFIXES)


def share_equivalent(plan,ref):
    """Recognize only safe redundant actual-cost tasks around one share.
    This is equivalence of planned outputs, not numerical execution proof.
    """
    if not plan or plan["behavior"]!=ref["behavior"] or plan["route"]!=ref["route"]:
        return False
    wanted=ref["analytical_tasks"]
    if len(wanted)!=1 or wanted[0]["operation"]!="share": return False
    r=wanted[0];tasks=plan["analytical_tasks"]
    shares=[t for t in tasks if t["operation"]=="share"]
    if len(shares)!=1:return False
    s=shares[0]
    if {k:v for k,v in s.items() if k!="metrics"}!={k:v for k,v in r.items() if k!="metrics"}:
        return False
    if not set(s["metrics"])<={"actual_cost","cost_share_pct"} or "cost_share_pct" not in s["metrics"]:
        return False
    actual="actual_cost" in s["metrics"]
    for t in tasks:
        if t is s:continue
        if (t["operation"]!="aggregate" or t["dataset"]!=r["dataset"] or t["period"]!=r["period"]
            or t["filters"] not in (r["filters"],{}) or set(t["metrics"])!={"actual_cost"}
            or any(t[k] is not None for k in ("group_by","sort","limit","baseline_week","comparison_week","denominator","budget_source"))):
            return False
        if t["filters"]==r["filters"]:actual=True
    return actual


def compare(plan,ref):
    old=score(plan,ref)
    equiv=share_equivalent(plan,ref)
    return {**old,"share_equivalent":equiv,
            "equivalence_note":"planned outputs only, not execution accuracy" if equiv else None}


def run_case(c,ref,cap,context,client):
    g=make_port(client,GEN,context,generator=True)
    j=make_port(client,JUDGE,context,generator=False)
    result=understand(c["question"],normalize_selection(c["selection"]),cap,g,j)
    first=result["trace"][0].get("candidate") if result["trace"] else None
    return {"case_id":c["case_id"],"category":c["category"],"question":c["question"],
            "reference":ref,"result":result,"evaluation":{"first_attempt":compare(first,ref),
            "final":compare(result["plan"] if result["status"]=="validated" else None,ref)},
            "model_calls":{"generator":g.audit,"judge":j.audit}}


def main():
    p=argparse.ArgumentParser()
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--dataset",type=Path,default=Path("evaluations/geo2_benchmark/development.json"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/query_understanding/geo2-v4-regression"))
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--all-development",action="store_true",help="explicitly evaluate all development cases, after targeted regression")
    a=p.parse_args()
    if not 1<=a.batch_size<=80:p.error("batch-size must be 1..80")
    if a.dataset.name!="development.json":p.error("development only")
    if a.all_development and a.output_dir==Path("outputs/query_understanding/geo2-v4-regression"):
        p.error("--all-development requires a distinct --output-dir")
    cases=load_development(a.dataset);refs=verify(cases);lookup={c["case_id"]:c for c in cases}
    run=cases if a.all_development else [lookup[i] for i in IDS]
    local=LocalCatalog(a.data);caps={}
    for c in run:
        period=normalize_selection(c["selection"]);k=period.model_dump_json()
        if k not in caps: caps[k]=(local.for_period(period)[0],capabilities(local,period))
    source={**FROZEN, "operator_runtime/query_understanding_v4.py":sha(ROOT/"operator_runtime/query_understanding_v4.py"),
            "evaluations/query_understanding_v4_regression.py":sha(Path(__file__)),
            "evaluations/query_understanding_benchmark.py":sha(ROOT/"evaluations/query_understanding_benchmark.py")}
    manifest={"version":"4.0.0","generator":GEN,"judge":JUDGE,"source_hashes":source,
              "development_sha256":sha(a.dataset),"data_sha256":{v[0]:sha(a.data/v[0]) for v in FILES.values()},
              "order":[c["case_id"] for c in run],"max_corrections":1}
    date_context_verified=all(v[1]["date_bounds"][scope]["selected_dates"] is not None and
                              v[1]["date_bounds"][scope]["available_dates"] is not None
                              for v in caps.values() for scope in ("products","internal"))
    if not date_context_verified:p.error("calendar dates not verified from local CSV; investigate before live")
    if a.check:
        schema=specialized_schema()
        print(json.dumps({"status":"QU_V4_CHECK_OK","cases":len(run),"periods":len(caps),
                          "operation_variants":len(schema["$defs"]["AnalysisTask"]["anyOf"]),
                          "calendar_verified":date_context_verified,"v3_unchanged":True,
                          "max_model_calls":min(a.batch_size,len(run))*4}));return
    initialize(a.output_dir,manifest)
    rows,interrupted,pending=collect(a.output_dir,run)
    from openai import OpenAI
    client=OpenAI(max_retries=0,timeout=60)
    for cid in pending[:a.batch_size]:
        c=lookup[cid];stem=a.output_dir/"cases"/cid
        with stem.with_suffix(".started").open("x",encoding="utf-8") as f:
            f.write("started\n");f.flush();os.fsync(f.fileno())
        cap,context=caps[normalize_selection(c["selection"]).model_dump_json()]
        row=run_case(c,refs[cid],cap,context,client)
        write_atomic(stem.with_suffix(".json"),row)
        print(cid,row["result"]["status"],row["evaluation"]["final"]["status"],"share_equiv",row["evaluation"]["final"]["share_equivalent"],flush=True)
    rows,interrupted,pending=collect(a.output_dir,run)
    result={"status":"complete" if not interrupted and not pending else "partial",
            "completed":len(rows),"remaining":len(pending),"interrupted":interrupted,
            "summary":summary(rows),"share_equivalent_nonexact":[r["case_id"] for r in rows if
                r["evaluation"]["final"]["share_equivalent"] and r["evaluation"]["final"]["status"]!="exact_match"],
            "note":"Original exact-score unchanged; share equivalence separate, conditional on executor. Targeted regression is not generalization.",
            "cases":rows}
    write_atomic(a.output_dir/"results.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}),flush=True)

if __name__=="__main__":main()
