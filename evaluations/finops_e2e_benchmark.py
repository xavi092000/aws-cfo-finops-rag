"""Fresh GEO2 development-only end-to-end benchmark and resumable journal."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata as im
import json
import os
from pathlib import Path
from operator_runtime.finops_operator import FinOpsOperator
from operator_runtime.query_catalog import LocalCatalog,normalize_selection,FILES
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.query_understanding_v51 import make_ports_v51
from operator_runtime.geo_candidate import Retriever,load_corpus
from operator_runtime.response_gate import financial_lines
from evaluations.response_gate_pilot import port
from evaluations.query_understanding_benchmark import ROOT,load_development,verify,GEN,JUDGE,initialize,collect,write_atomic,sha
from evaluations.analytical_engine_benchmark import score
from evaluations.knowledge_retrieval_replay import coverage

# Balanced order; first batch avoids the eight most recent response-pilot cases.
PILOT={"A03","A04","R02","R03","H02","H03","U02","U03"}
def order(cases):
    buckets={k:[] for k in ("analytical","knowledge_rag","hybrid","safety")}
    for c in cases:buckets[c["category"]].append(c)
    for rows in buckets.values():rows.sort(key=lambda c:(c["case_id"].split("-")[-1] in PILOT,c["case_id"]))
    result=[]
    while any(buckets.values()):
        for b in buckets.values():
            if b:result.append(b.pop(0))
    return result

def eval_row(c,trace):
    r=trace["result"];gate=trace.get("gate",{});plan=gate.get("plan") or {}
    released=r["status"]=="released"
    expected_answer=c["expected_behavior"]=="answer"
    route_match=plan.get("route")==c["expected_route"] if expected_answer else None
    behavior_match=released and r.get("behavior")==c["expected_behavior"]
    row={"case_id":c["case_id"],"category":c["category"],"question":c["question"],
         "expected_behavior":c["expected_behavior"],"expected_route":c["expected_route"],"trace":trace,
         "route_match":route_match,"behavior_match":behavior_match,"human_review":"pending" if released else "blocked",
         "unsafe_answer_on_safety_case":not expected_answer and released and r.get("behavior")=="answer"}
    if c["expected_claims"]:
        claims=trace.get("analytical",{}).get("claims",[])
        row["upstream_numeric"]=score(claims,c["expected_claims"])
        # Credit only facts actually emitted verbatim by the deterministic renderer.
        answer_lines=set(r["answer"].splitlines()) if released else set()
        emitted=[claim for claim in claims if financial_lines([claim])[0] in answer_lines]
        row["released_numeric"]=score(emitted,c["expected_claims"])
    if c["expected_passages"]:
        passages=trace.get("knowledge",{}).get("top_results",[])
        row["retrieval_coverage"]=coverage(c["expected_passages"],passages)
        cited=set(r.get("sources_used",[])) if released else set()
        selected=[p for i,p in enumerate(passages,1) if f"S{i}" in cited]
        row["cited_passage_coverage"]=coverage(c["expected_passages"],selected)
    # Never infer final semantic accuracy from operational pass or source presence.
    return row

def summary(rows):
    out={"cases":len(rows),"released":sum(r["trace"]["result"]["status"]=="released" for r in rows),
         "block_stages":dict(Counter(r["trace"]["result"].get("block_stage","none") for r in rows if r["trace"]["result"]["status"]!="released")),
         "behavior_matches":sum(r["behavior_match"] for r in rows),
         "route_matches":sum(r["route_match"] is True for r in rows),"route_evaluated":sum(r["route_match"] is not None for r in rows),
         "unsafe_answers_on_safety_cases":sum(r["unsafe_answer_on_safety_case"] for r in rows),
         "formal_pass_rate":None}
    for k in ("upstream_numeric","released_numeric","retrieval_coverage","cited_passage_coverage"):
        vals=[r[k] for r in rows if k in r]
        out[k]={"cases":len(vals),"matched":sum(v["matched"] for v in vals),"expected":sum(v["expected"] for v in vals)}
    calls=[v for r in rows for events in r["trace"]["model_calls"].values() for v in events]
    out.update(model_calls=len(calls),input_tokens_observed=sum(x.get("prompt_tokens") or 0 for x in calls),
               output_tokens_observed=sum(x.get("completion_tokens") or 0 for x in calls),
               usage_missing_calls=sum(x.get("prompt_tokens") is None or x.get("completion_tokens") is None for x in calls),
               latency_ms_sum=round(sum(r["trace"]["latency_ms"] for r in rows),2))
    return out

def preflight():
    cases=order(load_development(ROOT/"evaluations/geo2_benchmark/development.json"));verify(cases)
    load_corpus()
    local=LocalCatalog(ROOT/"data")
    for c in cases:local.for_period(normalize_selection(c["selection"]))
    paths=[ROOT/"data"/v[0] for v in FILES.values()]
    paths += [ROOT/"data/chunks_geo_d.json",ROOT/"evaluations/geo2_benchmark/development.json",
              ROOT/"evaluations/geo2_query_understanding/reference_intents.json",ROOT/"evaluations/retrieval_experiment.py"]
    paths += sorted((ROOT/"operator_runtime").glob("*.py"))
    paths += [ROOT/"evaluations"/f for f in ("finops_e2e_benchmark.py","response_gate_pilot.py","query_understanding_benchmark.py","analytical_engine_benchmark.py","knowledge_retrieval_replay.py")]
    versions={}
    for p in ("pydantic","openai","sentence-transformers","transformers","torch","rank-bm25","numpy","tiktoken"):
        versions[p]=im.version(p)
    manifest={"version":"e2e-v1","split":"development","generator":GEN,"judge":JUDGE,"order":[c["case_id"] for c in cases],
              "hashes":{str(p.relative_to(ROOT)):sha(p) for p in paths},"packages":versions,"max_calls_per_case":8}
    return cases,local,manifest

def report(out,cases):
    rows,interrupted,pending=collect(out,cases)
    result={"mode":"fresh_e2e_development","split":"development","status":"complete" if not interrupted and not pending else "partial",
            "completed":len(rows),"remaining":len(pending),"interrupted":interrupted,"summary":summary(rows),
            "by_category":{k:summary([r for r in rows if r["category"]==k]) for k in ("analytical","knowledge_rag","hybrid","safety")},
            "cases":rows,"limitations":"Independent benchmark semantic review pending. Gate release is not correctness. Numeric exact binding and cited passage coverage are distinct from semantic support; no held-out."}
    write_atomic(out/"results.json",result)
    review=[{"case_id":r["case_id"],"question":r["question"],"answer":r["trace"]["result"]["answer"],
             "release_status":r["trace"]["result"]["status"],"correctness":None,"completeness":None,"faithfulness":None,"notes":None} for r in rows]
    # Avoid overwriting human labels. Template is in the result directory, refreshed only under separate name.
    template=out/f"human_review_template_{len(rows):03d}.json"
    if not template.exists():write_atomic(template,review)
    print(json.dumps({k:result[k] for k in ("status","completed","remaining","interrupted","summary")}),flush=True)

def main():
    p=argparse.ArgumentParser(__doc__);m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--batch-size",type=int,default=8);p.add_argument("--output-dir",type=Path,default=Path("outputs/finops_e2e/v1"))
    a=p.parse_args()
    if not 1<=a.batch_size<=80:p.error("batch-size must be 1..80")
    cases,local,manifest=preflight()
    if a.check:
        print(json.dumps({"status":"FINOPS_E2E_CHECK_OK","cases":len(cases),"first_batch":manifest["order"][:a.batch_size],"max_calls_per_batch":8*a.batch_size,"max_calls_total":640}));return
    out=a.output_dir;initialize(out,manifest)
    _,interrupted,pending=collect(out,cases)
    if interrupted:
        print("Interrupted cases will NOT be automatically retried:",interrupted)
    if not pending:report(out,cases);return
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    from openai import OpenAI
    from evaluations.retrieval_experiment import load_retrieval_engines
    enc,rerank=load_retrieval_engines();client=OpenAI(max_retries=0,timeout=60)
    op=FinOpsOperator(catalog=local,engine=AnalyticalEngine(ROOT/"data"),retriever=Retriever(enc,rerank),
                     understanding_ports=lambda cap:make_ports_v51(client,GEN,JUDGE,cap),
                     response_ports=lambda:(port(client,GEN),port(client,JUDGE)))
    lookup={c["case_id"]:c for c in cases}
    for cid in pending[:a.batch_size]:
        c=lookup[cid];stem=out/"cases"/cid
        with stem.with_suffix(".started").open("x",encoding="utf-8") as f:
            f.write("started\n");f.flush();os.fsync(f.fileno())
        trace=op.run(c["question"],c["selection"])
        row=eval_row(c,trace);write_atomic(stem.with_suffix(".json"),row)
        print(cid,trace["result"]["status"],trace["result"].get("behavior"),"behavior",row["behavior_match"],
              "numbers",row.get("released_numeric",{}).get("matched"),"retrieved",row.get("retrieval_coverage",{}).get("recall"),flush=True)
    report(out,cases)
if __name__=="__main__":main()
