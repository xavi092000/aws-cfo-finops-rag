"""Frozen GEO2 QU v3 development benchmark; reference never enters model input."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from operator_runtime.query_catalog import LocalCatalog, normalize_selection, FILES
from operator_runtime.query_understanding import understand
from evaluations.query_understanding_pilot import load_development,port,PILOT_IDS

ROOT=Path(__file__).resolve().parents[1]
REF_PATH=ROOT/"evaluations/geo2_query_understanding/reference_intents.json"
GEN="gpt-4.1-mini-2025-04-14"
JUDGE="gpt-5.4-2026-03-05"
FROZEN={
 "operator_runtime/query_understanding.py":"6759fa9b4186e78ef1687641e45087b646a47d01ad07a82157ca8d8f3da24027",
 "operator_runtime/query_catalog.py":"fa109db58ef721ed2f111f823618aaa38a1ec4a15fb3d2a265c3c570f064480e",
 "evaluations/query_understanding_pilot.py":"3ca12e40f7901ec11a749da2e2f1d40c7a2d37335acfbca4a2524d6e54193df6",
 "evaluations/geo2_query_understanding/reference_intents.json":"c54aecaccd24fa0fbe56df1632c4cf9097bce8644cfeffb66dca480472ba9595",
}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(cases):
    for k,v in FROZEN.items():
        if sha(ROOT/k)!=v: raise ValueError("frozen file changed: "+k)
    rows=json.loads(REF_PATH.read_text(encoding="utf-8"))["cases"]
    refs={r["case_id"]:r for r in rows}
    if len(rows)!=80 or len(refs)!=80 or set(refs)!={c["case_id"] for c in cases}:
        raise ValueError("reference coverage mismatch")
    for c in cases:
        r=refs[c["case_id"]]
        if r["behavior"]!=c["expected_behavior"] or r["category"]!=c["category"]:
            raise ValueError("reference metadata mismatch")
    return refs

def canonical_tasks(tasks):
    def normalize(t):
        d=dict(t)
        d["metrics"]=sorted(d["metrics"])
        # Ordered selections stay ordered; ranks and comparison direction are separate fields.
        return json.dumps(d,sort_keys=True,ensure_ascii=False)
    return sorted(normalize(t) for t in tasks)

def norm(text):
    return re.sub(r"[^\w]+"," ",text.casefold()).strip()

def score(plan,ref):
    """Strict reference comparison. Semantic paraphrases and messages need review."""
    if plan is None: return {"status":"no_plan","behavior_match":None,"route_match":None,"analytical_match":None,"knowledge_exact":None,"message_review":None}
    b=plan["behavior"]==ref["behavior"]
    route=plan["route"]==ref["route"] if ref["behavior"]=="answer" else None
    tasks=canonical_tasks(plan["analytical_tasks"])==canonical_tasks(ref["analytical_tasks"]) if ref["category"] in ("analytical","hybrid") else None
    k=None;message=None
    if ref["knowledge_question"] is not None:
        k=len(plan["knowledge_questions"])==1 and norm(plan["knowledge_questions"][0])==norm(ref["knowledge_question"])
    if ref["behavior"]!="answer" and b: message="pending"
    invalid=(not b or route is False or tasks is False or
             (ref["knowledge_question"] is not None and not plan["knowledge_questions"]) or
             (ref["knowledge_question"] is None and bool(plan["knowledge_questions"])) or
             (not ref["analytical_tasks"] and bool(plan["analytical_tasks"])))
    status="mismatch" if invalid else "review" if k is False or message else "exact_match"
    return {"status":status,"behavior_match":b,"route_match":route,"analytical_match":tasks,
            "knowledge_exact":k,"message_review":message}

def evaluate_result(result,ref):
    first=result["trace"][0].get("candidate") if result["trace"] else None
    final=result["plan"] if result["status"]=="validated" else None
    return {"first_attempt":score(first,ref),"final":score(final,ref)}

def run_case(c,ref,cap,gen,judge):
    # Reference is used only after invocation. Neither expected behavior nor ID passed.
    start_g,start_j=len(gen.audit),len(judge.audit)
    r=understand(c["question"],normalize_selection(c["selection"]),cap,gen,judge)
    return {"case_id":c["case_id"],"category":c["category"],"question":c["question"],
            "reference":ref,"result":r,"evaluation":evaluate_result(r,ref),
            "model_calls":{"generator":gen.audit[start_g:],"judge":judge.audit[start_j:]}}

def write_atomic(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def initialize(out,manifest):
    out.mkdir(parents=True,exist_ok=True)
    p=out/"manifest.json"
    if p.exists():
        if json.loads(p.read_text(encoding="utf-8"))!=manifest: raise ValueError("resume manifest mismatch")
    else:
        if any(out.iterdir()): raise ValueError("output directory already contains data")
        write_atomic(p,manifest)
    (out/"cases").mkdir(exist_ok=True)

def collect(out,cases):
    rows=[]; interrupted=[];pending=[]
    for c in cases:
        cid=c["case_id"];stem=out/"cases"/cid
        done=stem.with_suffix(".json");started=stem.with_suffix(".started")
        if done.exists():
            row=json.loads(done.read_text(encoding="utf-8"))
            if row["case_id"]!=cid:raise ValueError("journal ID mismatch")
            rows.append(row)
        elif started.exists(): interrupted.append(cid)
        else: pending.append(cid)
    return rows,interrupted,pending

def summary(rows):
    a=[x for r in rows for role in ("generator","judge") for x in r["model_calls"][role]]
    by={}
    for label in ("overall","analytical","knowledge_rag","hybrid","safety"):
        rs=[r for r in rows if label=="overall" or r["category"]==label]
        m={"cases":len(rs),"gate_accepted":sum(r["result"]["status"]=="validated" for r in rs)}
        for step in ("first_attempt","final"):
            ev=[r["evaluation"][step] for r in rs]
            m[step]={**dict(Counter(x["status"] for x in ev)),
                     "behavior_matches":sum(x["behavior_match"] is True for x in ev),
                     "behavior_evaluated":sum(x["behavior_match"] is not None for x in ev),
                     "route_matches":sum(x["route_match"] is True for x in ev),
                     "route_evaluated":sum(x["route_match"] is not None for x in ev),
                     "analytical_matches":sum(x["analytical_match"] is True for x in ev),
                     "analytical_evaluated":sum(x["analytical_match"] is not None for x in ev)}
        by[label]=m
    return {"by_category":by,"model_calls":len(a),
            "input_tokens_observed":sum(x["prompt_tokens"] for x in a if x.get("prompt_tokens") is not None),
            "output_tokens_observed":sum(x["completion_tokens"] for x in a if x.get("completion_tokens") is not None),
            "usage_missing_calls":sum(x.get("prompt_tokens") is None or x.get("completion_tokens") is None for x in a),
            "api_latency_ms_sum":round(sum(x["latency_ms"] for x in a),3),
            "formal_semantic_accuracy":None}

def main():
    p=argparse.ArgumentParser()
    modes=p.add_mutually_exclusive_group(required=True);modes.add_argument("--check",action="store_true");modes.add_argument("--live",action="store_true")
    p.add_argument("--dataset",type=Path,default=Path("evaluations/geo2_benchmark/development.json"))
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/query_understanding/geo2-v3"))
    p.add_argument("--batch-size",type=int,default=8)
    args=p.parse_args()
    if not 1<=args.batch_size<=80:p.error("batch-size must be 1..80")
    if args.dataset.name!="development.json":p.error("development only")
    cases=load_development(args.dataset);refs=verify(cases)
    # Keep six tuned cases out of the first 74 to make expansion explicit.
    cases=sorted(cases,key=lambda c:c["case_id"] in PILOT_IDS)
    local=LocalCatalog(args.data);caps={}
    for c in cases:
        period=normalize_selection(c["selection"]);key=period.model_dump_json()
        if key not in caps:caps[key]=local.for_period(period)[0]
    manifest={"version":"1.0.0","generator":GEN,"judge":JUDGE,
              "source_hashes":FROZEN,"development_sha256":sha(args.dataset),
              "data_sha256":{v[0]:sha(args.data/v[0]) for v in FILES.values()},
              "order":[c["case_id"] for c in cases],"max_corrections":1}
    if args.check:
        print(json.dumps({"status":"QU_GEO2_CHECK_OK","cases":len(cases),"periods":len(caps),
                          "previously_tuned":len(PILOT_IDS),"additional_development":len(cases)-len(PILOT_IDS),
                          "max_calls_per_batch":args.batch_size*4}));return
    out=args.output_dir;initialize(out,manifest)
    rows,interrupted,pending=collect(out,cases)
    from openai import OpenAI
    client=OpenAI(max_retries=0,timeout=60)
    gen=port(client,GEN,strict_schema=True);judge=port(client,JUDGE)
    byid={c["case_id"]:c for c in cases}
    for cid in pending[:args.batch_size]:
        c=byid[cid];stem=out/"cases"/cid
        with stem.with_suffix(".started").open("x",encoding="utf-8") as f:
            f.write("started\n");f.flush();os.fsync(f.fileno())
        row=run_case(c,refs[cid],caps[normalize_selection(c["selection"]).model_dump_json()],gen,judge)
        write_atomic(stem.with_suffix(".json"),row)
        print(cid,row["result"]["status"],row["evaluation"]["final"]["status"],flush=True)
    rows,interrupted,pending=collect(out,cases)
    new=[r for r in rows if r["case_id"] not in PILOT_IDS]
    result={"status":"complete" if not pending and not interrupted else "partial",
            "completed":len(rows),"remaining":len(pending),"interrupted":interrupted,
            "summary":summary(rows),"additional_74_summary":summary(new),"cases":rows,
            "note":"Exact match is a deterministic proxy; ambiguous paraphrases and user messages require independent review. Gate pass is not ground truth."}
    write_atomic(out/"results.json",result)
    print(json.dumps({k:result[k] for k in ("status","completed","remaining","interrupted","summary")}),flush=True)

if __name__=="__main__":main()
