"""V4 transport and capabilities; reuses unmodified V3 Pydantic/gate core."""
from __future__ import annotations
from copy import deepcopy
from datetime import date
import json
from time import perf_counter
from operator_runtime.query_understanding import Understanding
from operator_runtime.query_catalog import selected


COMMON=("dataset","operation","period","metrics","filters")
SPECIAL={"aggregate":("budget_source",),"rank":("group_by","sort","limit"),
         "compare":("baseline_week","comparison_week"),"share":("denominator",)}
METRICS={"aggregate":["actual_cost","allocated_budget","variance_usd","variance_pct"],
         "rank":["actual_cost"],"compare":["actual_cost","actual_cost_change","actual_cost_change_pct"],
         "share":["actual_cost","cost_share_pct"]}
GEN_RULES="""
V4 operation schemas: each analytical task uses exactly the fields for its operation.
Do NOT add rank fields to other operations, including null fields or zero limits.
Comparison: baseline_week is earlier; comparison_week later; actual_cost returns both
period values, actual_cost_change means later minus earlier, actual_cost_change_pct
uses earlier actual cost. No denominator field on comparison.
Share: use denominator=dataset_total; actual_cost and cost_share_pct together
request numerator, denominator and share. Prefer one share task to redundant aggregates.
Budget aggregate: budget_source='daily' only for budget or variance metrics; otherwise null.
For rank, group_by/sort/limit are required non-null. Supply fixed filters with null
for unused product/division/service; each used filter is one exact string.
Catalog capabilities are authoritative: a missing metric, provider, or unavailable
calendar date means abstain; a missing user choice among supported scopes, metrics
or periods means clarify. Do not ask the user to provide a metric that the catalog
explicitly cannot measure. Request only the missing information and mention when
a confirmed baseline requires expanding the selected period. No assumptions about
reporting cadence or scope. Do not omit independent knowledge requests even if they
precede the financial request. Keep knowledge questions standalone and preserve their
original meaning without narrowing them to an unrelated service or dataset.
"""
JUDGE_RULES="""
V4 contract semantics (authoritative for evaluating intent, not calculated answers):
compare returns both week costs when actual_cost is requested; actual_cost_change
means later minus earlier; actual_cost_change_pct uses earlier actual cost. The
baseline_week and comparison_week encode this direction. Never demand a denominator
field on compare, extra subtraction expressions or duplicate week tasks.
share with dataset_total means filtered numerator and unfiltered dataset total;
it can return numerator, denominator and share via the share operation.
rank fields belong only to rank. Products scope excludes internal scope and vice versa.
Daily budget source supports only unfiltered aggregate in this contract.
Use actual calendar bounds and week mappings in capabilities rather than assuming dates.
Selected period is a hard execution limit, not evidence that a previous reporting
cycle is weekly. If comparator, scope or metric is materially ambiguous, approve a
concise clarification of missing choices (not already supplied facts), and if needed
note that explicitly choosing a period outside selection requires changing selection.
Do not force inference of prior week. If data/metric is explicitly unavailable,
require abstain rather than asking for information that cannot change availability.
This stage validates interpretation, not retrieval, answer wording, policy support
or financial computation. A valid knowledge question is sufficient now; grounding
is checked after retrieval. For hybrid, both independent parts must be present.
Do not approve a plan missing a part or adding unsupported assumptions.
"""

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


def specialized_schema():
    schema=transport_schema()
    base=schema["$defs"]["AnalysisTask"]
    variants=[]
    for op,fields in SPECIAL.items():
        props={k:deepcopy(base["properties"][k]) for k in COMMON+fields}
        props["operation"]={"type":"string","enum":[op]}
        props["metrics"]["items"]["enum"]=METRICS[op]
        for field in fields:
            value=props[field]
            if field!="budget_source" and "anyOf" in value:
                props[field]=deepcopy(next(v for v in value["anyOf"] if v.get("type")!="null"))
        variants.append({"type":"object","properties":props,"required":list(props),"additionalProperties":False})
    schema["$defs"]["AnalysisTask"]={"anyOf":variants}
    return schema


def normalize_specialized(content):
    d=json.loads(content)
    if not isinstance(d,dict) or set(d)!={"behavior","route","analytical_tasks","knowledge_questions","user_message"}:
        raise ValueError("unexpected root fields")
    if not isinstance(d["analytical_tasks"],list):
        raise ValueError("invalid tasks")
    for task in d["analytical_tasks"]:
        if not isinstance(task,dict) or task.get("operation") not in SPECIAL:
            raise ValueError("unknown operation")
        if set(task)!=set(COMMON+SPECIAL[task["operation"]]):
            raise ValueError("unexpected operation fields")
        f=task["filters"]
        if not isinstance(f,dict) or set(f)!={"product","division","service"}:
            raise ValueError("unexpected filter fields")
        task["filters"]={k:v for k,v in f.items() if v is not None}
        # No coercion or removal of illegal operation fields; Pydantic remains final.
    return json.dumps(d)


def date_bounds(rows):
    if not rows: return None
    try:
        days=[date.fromisoformat(r["date"][:10]) for r in rows]
    except (ValueError,KeyError,TypeError):
        return None
    return {"start":min(days).isoformat(),"end":max(days).isoformat(),"observed_days":len(set(days))}


def capabilities(local,period):
    bounds={}
    for scope in ("products","internal"):
        all_rows=local.rows[scope]
        chosen=[r for r,w in zip(all_rows,local.weeks[scope]) if selected(r,period,w)]
        week_map={}
        for week in sorted({w for w in local.weeks[scope]}):
            b=date_bounds([r for r,w in zip(all_rows,local.weeks[scope]) if w==week])
            if b is not None:week_map[str(week)]=b
        bounds[scope]={"available_dates":date_bounds(all_rows),"selected_dates":date_bounds(chosen),"week_dates":week_map}
    return {"provider":"AWS only","date_bounds":bounds,
            "analytical_metrics_by_operation":METRICS,
            "daily_budget_scope":"unfiltered aggregate only, when catalog budget_daily is true",
            "unavailable_data":["carbon emissions or emissions factors","tax or support billing line items",
               "pipeline execution counts","active customer counts or customer-attributed costs",
               "Savings Plans covered costs or commitment coverage records","future exact spend"],
            "availability_note":"Only observed local usage, pricing and daily budget records; dates outside observed/selected bounds are not available. Null date bounds mean date parsing not verified.",
            "knowledge_capability":"Stand-alone documentary questions delegated to retrieval; sources and support verified after planning, not presumed true here.",
            "compare_contract":"each week cost when actual_cost is requested; later-minus-earlier; percentage uses earlier actual cost",
            "share_contract":"filtered numerator, unfiltered dataset total denominator, share; requested denominator will be returned by a conforming downstream executor (executor not yet implemented)"}


def make_port(client,model,capability,*,generator):
    audit=[]
    def request(system,payload):
        event={"model":model,"strict_schema":generator}
        audit.append(event);start=perf_counter()
        try:
            data=json.loads(payload)
            data["capabilities"]=capability
            options={}
            if generator:
                schema=specialized_schema()
                data["schema"]=schema
                options={"response_format":{"type":"json_schema","json_schema":{
                    "name":"finops_intent_v4","strict":True,"schema":schema}}}
            system += GEN_RULES if generator else JUDGE_RULES
            answer=client.chat.completions.create(model=model,
                messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(data)}],
                max_completion_tokens=3000,**options)
            c=answer.choices[0]
            event["finish_reason"]=getattr(c,"finish_reason",None)
            usage=getattr(answer,"usage",None)
            for k in ("prompt_tokens","completion_tokens","total_tokens"):
                v=getattr(usage,k,None);event[k]=v if type(v) is int else None
            if event["finish_reason"] not in (None,"stop") or getattr(c.message,"refusal",None):
                raise ValueError("incomplete or refused")
            raw=c.message.content
            if not raw: raise ValueError("empty output")
            result=normalize_specialized(raw) if generator else raw
            event["status"]="received";return result
        except Exception as exc:
            event.update(status="error",error_type=type(exc).__name__);raise
        finally:event["latency_ms"]=round((perf_counter()-start)*1000,3)
    request.audit=audit
    return request
