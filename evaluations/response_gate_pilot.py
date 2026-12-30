"""Replay validated V5.1 evidence through final answer gate; no QU/retrieval rerun."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from time import perf_counter
from operator_runtime.response_gate import respond,prepare
from evaluations.query_understanding_benchmark import ROOT,load_development,verify,GEN,JUDGE,write_atomic
from evaluations.query_understanding_v5_pilot import IDS

def port(client,model):
    audit=[]
    def call(system,payload):
        start=perf_counter();row={"model":model};audit.append(row)
        try:
            r=client.chat.completions.create(model=model,messages=[{"role":"system","content":system},{"role":"user","content":payload}],response_format={"type":"json_object"},max_completion_tokens=3000)
            c=r.choices[0];row["finish_reason"]=c.finish_reason
            for key in ("prompt_tokens","completion_tokens","total_tokens"):row[key]=getattr(getattr(r,"usage",None),key,None)
            if c.finish_reason!="stop" or not c.message.content or getattr(c.message,"refusal",None):raise ValueError("incomplete response")
            return c.message.content
        except Exception as exc:row["error_type"]=type(exc).__name__;raise
        finally:row["latency_ms"]=round((perf_counter()-start)*1000,3)
    call.audit=audit
    return call

def check(source,lookup):
    if source.get("mode")!="qu_v51_targeted_validation" or source.get("split")!="development" or source.get("complete") is not True:
        raise ValueError("expected completed V5.1 development validation")
    rows=source["cases"];ids=[r["case_id"] for r in rows]
    if len(ids)!=len(IDS) or set(ids)!=set(IDS):raise ValueError("unexpected cohort")
    bounds=0;ready=0
    for r in rows:
        if r["case_id"] not in lookup:raise ValueError("unknown case")
        if r["status"] not in ("executed","nonanswer"):continue
        plan,claims,sources=prepare(r["gate"],r.get("analytical"),r.get("knowledge"))
        ready+=1;bounds+=4 if sources else 1
    return {"cases":len(rows),"ready":ready,"max_model_calls":bounds}

def main():
    p=argparse.ArgumentParser(__doc__);m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path)
    a=p.parse_args();raw=a.input.read_bytes();source=json.loads(raw)
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    lookup={c["case_id"]:c for c in cases};info=check(source,lookup)
    print(json.dumps({"status":"RESPONSE_GATE_CHECK_OK",**info}))
    if a.check:return
    if a.output is None or a.output.exists():p.error("new --output required")
    partial=a.output.with_suffix(".partial.json")
    if partial.exists():p.error("partial report exists; inspect before rerun")
    from openai import OpenAI
    client=OpenAI(max_retries=0,timeout=60);out=[]
    report={"mode":"response_gate_pilot","split":"development","input_sha256":hashlib.sha256(raw).hexdigest(),
            "generator":GEN,"judge":JUDGE,"cases":out,"complete":False,
            "limitations":"Replays saved development evidence; independent gate decisions are not calibrated benchmark verdicts. Human review still required, no held-out. Retrieved evidence is not proof of complete coverage."}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with partial.open("x",encoding="utf-8") as f:json.dump(report,f)
    for r in source["cases"]:
        c=lookup[r["case_id"]];g=port(client,GEN);j=port(client,JUDGE)
        gate=r["gate"] if r["status"] in ("executed","nonanswer") else {"status":"blocked"}
        result=respond(c["question"],gate,r.get("analytical"),r.get("knowledge"),generator=g,judge=j)
        row={"case_id":r["case_id"],"question":c["question"],"result":result,"model_calls":{"generator":g.audit,"judge":j.audit},"human_review":"pending"}
        out.append(row);write_atomic(partial,report)
        print(row["case_id"],result["status"],result.get("behavior"),"claims_rendered",result.get("numerical_claims_rendered",0),"citations",len(result.get("sources_used",[])),flush=True)
    report["summary"]={"cases":len(out),"statuses":dict(Counter(r["result"]["status"] for r in out)),
                       "model_calls":sum(len(v) for r in out for v in r["model_calls"].values()),"formal_pass_rate":None}
    report["complete"]=True
    with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    partial.unlink();print(json.dumps(report["summary"]))
if __name__=="__main__":main()
