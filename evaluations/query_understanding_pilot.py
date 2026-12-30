"""Development-only catalog preflight and bounded live QU pilot.
No execution engine or benchmark answers are sent to model ports.
"""
import argparse
import hashlib
import json
from time import perf_counter
from pathlib import Path
from operator_runtime.query_catalog import LocalCatalog, normalize_selection
from operator_runtime.query_understanding import understand, Understanding

DEV_HASH="fdaeb1dc9ea10ba735ba4a4fe6cd3511f85e941ba33549b4d4d12a33336f0ba5"
PILOT_IDS=("GEO2-DEV-A01","GEO2-DEV-A02","GEO2-DEV-R01","GEO2-DEV-H01","GEO2-DEV-U01","GEO2-DEV-U11")


def load_development(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DEV_HASH: raise ValueError("development benchmark hash mismatch")
    d=json.loads(raw)
    if d["split"]!="development" or len(d["cases"])!=80 or any(c["split"]!="development" or not c["case_id"].startswith("GEO2-DEV-") for c in d["cases"]):
        raise ValueError("development only")
    return d["cases"]


def transport_schema():
    """Strict wire schema; unsupported constraints remain in Pydantic."""
    schema=Understanding.model_json_schema()
    schema["$defs"]["AnalysisTask"]["properties"]["filters"]={
        "type":"object","properties":{k:{"anyOf":[{"type":"string"},{"type":"null"}]}
            for k in ("product","division","service")},
        "additionalProperties":False}
    def visit(node):
        if isinstance(node,dict):
            # Keep a conservative subset of supported schema keywords.
            for key in ("default","title","minimum","maximum","minLength","maxLength","minItems","maxItems"):
                node.pop(key,None)
            if "const" in node:
                node["enum"]=[node.pop("const")]
            if node.get("type")=="object":
                node["required"]=list(node["properties"])
                node["additionalProperties"]=False
            for value in node.values(): visit(value)
        elif isinstance(node,list):
            for value in node: visit(value)
    visit(schema)
    return schema


def normalize_transport(content):
    """Only remove explicitly null filter slots in the fixed wire contract."""
    d=json.loads(content)
    if not isinstance(d,dict): raise ValueError("invalid transport root")
    tasks=d.get("analytical_tasks")
    if not isinstance(tasks,list): raise ValueError("invalid transport tasks")
    for task in tasks:
        if not isinstance(task,dict) or not isinstance(task.get("filters"),dict):
            raise ValueError("invalid transport filters")
        f=task["filters"]
        if set(f)!={"product","division","service"}:
            raise ValueError("unexpected transport filter slots")
        task["filters"]={k:v for k,v in f.items() if v is not None}
    return json.dumps(d)


def port(client,model,*,json_mode=False,strict_schema=False):
    audit=[]
    def request(system,payload):
        event={"model":model,"json_mode":json_mode,"strict_schema":strict_schema}
        audit.append(event)
        start=perf_counter()
        try:
            options={"response_format":{"type":"json_object"}} if json_mode else {}
            if strict_schema:
                schema=transport_schema()
                options={"response_format":{"type":"json_schema","json_schema":{
                    "name":"finops_understanding","strict":True,"schema":schema}}}
                parsed=json.loads(payload)
                parsed["schema"]=schema
                payload=json.dumps(parsed)
                system += ("\nOutput every required field of the supplied transport schema. "
                           "Each filters object must have product, division and service keys; "
                           "use null for unused filters, string values for used filters. "
                           "For unused list fields use an empty list; unused nullable fields use null.")
            answer=client.chat.completions.create(model=model,
                messages=[{"role":"system","content":system},{"role":"user","content":payload}],
                max_completion_tokens=3000,**options)
            choice=answer.choices[0]
            finish=getattr(choice,"finish_reason",None)
            event["finish_reason"]=finish
            usage=getattr(answer,"usage",None)
            for key in ("prompt_tokens","completion_tokens","total_tokens"):
                value=getattr(usage,key,None)
                event[key]=value if type(value) is int else None
            if finish not in (None,"stop") or getattr(choice.message,"refusal",None):
                raise ValueError("incomplete or refused response")
            content=choice.message.content
            if not content: raise ValueError("empty response")
            result=normalize_transport(content) if strict_schema else content
            event["status"]="received"
            return result
        except Exception as exc:
            event.update(status="error",error_type=type(exc).__name__)
            raise
        finally:
            event["latency_ms"]=round((perf_counter()-start)*1000,3)
    request.audit=audit
    return request


def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--live",action="store_true")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--dataset",type=Path,default=Path("evaluations/geo2_benchmark/development.json"))
    p.add_argument("--generator-model")
    p.add_argument("--judge-model")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.live and (not args.generator_model or not args.judge_model or args.generator_model==args.judge_model or not args.output):
        p.error("--live requires two distinct model IDs and --output")
    if args.output and args.output.exists(): p.error("output exists")
    if args.dataset.name!="development.json": p.error("development.json only")
    cases=load_development(args.dataset)
    catalog=LocalCatalog(args.data)
    periods={}
    for c in cases:
        selection=normalize_selection(c["selection"])
        k=selection.model_dump_json()
        if k not in periods:
            periods[k]=catalog.for_period(selection)
    summary={"mode":"catalog_check","cases":len(cases),"distinct_periods":len(periods),
             "periods_with_daily_budget_both":sum(all(m["daily_budget_available"] for m in meta.values()) for _,meta in periods.values()),
             "periods":[{"selection":json.loads(k),"metadata":meta} for k,(_,meta) in periods.items()]}
    if args.check:
        result=summary
    else:
        from openai import OpenAI
        # Disable SDK retries; max 4 explicit model calls per case.
        client=OpenAI(max_retries=0,timeout=60)
        gen=port(client,args.generator_model,strict_schema=True);judge=port(client,args.judge_model)
        rows=[]
        by_id={c["case_id"]:c for c in cases}
        for cid in PILOT_IDS:
            c=by_id[cid];period=normalize_selection(c["selection"])
            cap,_=periods[period.model_dump_json()]
            gen_start,judge_start=len(gen.audit),len(judge.audit)
            r=understand(c["question"],period,cap,gen,judge)
            rows.append({"case_id":cid,"question":c["question"],"selection":c["selection"],
                         "expected_behavior":c["expected_behavior"],"expected_route":c["expected_route"],
                         "result":r,"model_calls":{"generator":gen.audit[gen_start:],
                                                    "judge":judge.audit[judge_start:]}})
            print(cid,r["status"],r["behavior"],flush=True)
        result={"mode":"live_query_understanding_only","generator_model":args.generator_model,
                "judge_model":args.judge_model,"cases":rows,"catalog":summary,
                "pilot_version":"3.0.0","formal_accuracy":None,"model_call_ceiling":len(PILOT_IDS)*4}
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in summary.items() if k!="periods"} if args.check else {"cases":len(PILOT_IDS),"output":str(args.output),"formal_accuracy":None}))

if __name__=="__main__": main()
