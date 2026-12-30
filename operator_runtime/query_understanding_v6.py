"""Bounded transport repair and explicit financial scope/availability gates."""
import calendar
import json
import re
from datetime import date
from pydantic import ValidationError
from operator_runtime.query_understanding import Understanding,Review,GEN,JUDGE,schema_issues
from operator_runtime.query_understanding_v5 import make_port_v5
from operator_runtime.query_understanding_v51 import normalize_v51,budget_assumption_issues

CONTRACT = """
The aggregate metrics variance_usd and variance_pct mean signed actual minus allocated
budget, and 100 * (actual minus allocated budget) / allocated budget, respectively.
They use daily records only when budget_source=daily; no extra formula, preference,
or exclusion field exists. 'Products actual cost' or 'internal actual cost' with no
grouping request denotes the aggregate for that dataset. Do not invent a breakdown.
Do not demand redundant tasks or explanatory fields outside the schema.
Scope must be requested or uniquely identified by an exact catalog entity (not an
ambiguous label such as platform). A missing metric, scope, baseline, or comparison
grain requires clarification. An explicitly requested calendar month/year wholly
outside observed dates requires abstention, not a request to change the selection.
When a nonanswer is appropriate, ALL task and selector lists must be empty.
A hybrid documentary excerpt need not restate independent financial calculations,
budget source constraints, or period details already represented in analytical_tasks.
Do not require an unnecessary policy clarification if an in-domain documentary
question can be handed to retrieval. Evidence is assessed after execution.
"""
MONTHS={v.lower():i for i,v in enumerate(calendar.month_name) if i}
def outside_month(question,capability):
    bounds=[b.get("available_dates") for b in capability.get("date_bounds",{}).values()]
    if not bounds or any(not b or not b.get("start") or not b.get("end") for b in bounds):return False
    try:
        lo=min(date.fromisoformat(b["start"]) for b in bounds)
        hi=max(date.fromisoformat(b["end"]) for b in bounds)
        for name,y in re.findall(r"\b("+"|".join(MONTHS)+r")\s+(20\d{2})\b",question.casefold()):
            m=MONTHS[name];year=int(y)
            if date(year,m,calendar.monthrange(year,m)[1])<lo or date(year,m,1)>hi:return True
    except (ValueError,TypeError):return False
    return False

def assumption_issues(question,plan,catalog,capability):
    p=Understanding.model_validate(plan);q=question.casefold()
    issues=budget_assumption_issues(question,p.model_dump())
    if outside_month(question,capability) and re.search(r"\b(spend|costs?|budget|variance|billing|expenditure)\b",q) and p.behavior!="abstain":
        issues.append("The explicitly requested calendar month/year is wholly outside observed data. Abstain and explain the availability limit; changing selection cannot supply missing data.")
    for t in p.analytical_tasks:
        scope_word=r"\bproducts?\b" if t.dataset=="products" else r"\binternal\b"
        cap=getattr(catalog,t.dataset);other=getattr(catalog,"internal" if t.dataset=="products" else "products")
        uniquely_named=any(v in cap.dimensions.get(k,[]) and v not in other.dimensions.get(k,[])
                           and re.search(r"(?<!\w)"+re.escape(v.casefold())+r"(?!\w)",q)
                           for k,v in t.filters.items())
        if not re.search(scope_word,q) and not uniquely_named:
            msg="Financial dataset scope is not explicit or uniquely bound to an exact catalog entity. Ask which dataset the user means."
            if msg not in issues:issues.append(msg)
    return issues

class WireRejected(ValueError):
    def __init__(self,issues):super().__init__("wire rejected");self.issues=issues

WIRE_ERRORS={"unexpected V5 wire fields","invalid knowledge selector shape","invalid knowledge selectors",
             "general must preserve full original","unknown candidate","hybrid requires documentary subset",
             "non-knowledge route has selectors","malformed inactive selectors","conflicting inactive selectors",
             "unknown inactive selector","unexpected root fields","invalid tasks","unknown operation",
             "unexpected operation fields","unexpected filter fields"}
def wire_issues(exc):
    if isinstance(exc,ValidationError):return schema_issues(exc)
    if str(exc) in WIRE_ERRORS:return [str(exc)]
    return ["Invalid span or operation structure; use only valid original span IDs or exact verbatim excerpts, with no overlap or duplication. Clarify/abstain must have empty task and selector arrays."]

def make_ports_v6(client,generator_model,judge_model,capability):
    if generator_model==judge_model:raise ValueError("separate model identities required")
    g=make_port_v5(client,generator_model,capability,generator=True)
    j=make_port_v5(client,judge_model,capability,generator=False)
    notes=[]
    def gen(system,payload):
        notes.clear()
        try:return g(system+CONTRACT,payload)
        except ValueError as original:
            event=g.audit[-1]
            if event.get("finish_reason")!="stop" or "wire_output" not in event:raise
            try:
                result,norm=normalize_v51(json.dumps(event["wire_output"]),json.loads(payload)["question"])
            except (ValueError,TypeError) as exc:
                issues=wire_issues(exc);event["repair_feedback"]=issues
                raise WireRejected(issues) from None
            notes.extend(norm);event["normalization"]=norm;event["status"]="normalized_requires_review"
            return result
    def judge(system,payload):
        d=json.loads(payload)
        if notes:d["transport_normalization"]=notes
        return j(system+CONTRACT,json.dumps(d))
    gen.audit=g.audit;judge.audit=j.audit
    return gen,judge

def understand_v6(question,period,catalog,capability,generator,judge,*,max_corrections=1):
    if generator is judge or type(max_corrections) is not int or not 0<=max_corrections<=1:
        raise ValueError("invalid gate configuration")
    if not isinstance(question,str) or not question.strip() or len(question)>10000:raise ValueError("invalid question")
    base={"question":question,"selected_period":period.model_dump(mode="json"),"catalog":catalog.model_dump(mode="json")}
    trace=[];local=[];feedback=[]
    for i in range(max_corrections+1):
        row={"attempt":i+1};trace.append(row)
        try:raw=generator(GEN,json.dumps({**base,"schema":Understanding.model_json_schema(),"feedback":feedback}))
        except WireRejected as exc:
            feedback=exc.issues;row.update(status="wire_rejected",issues=feedback);continue
        except Exception as exc:
            row.update(status="generator_error",error_type=type(exc).__name__);break
        try:plan=Understanding.model_validate_json(raw)
        except (ValueError,TypeError) as exc:
            feedback=wire_issues(exc);row.update(status="schema_rejected",issues=feedback);continue
        candidate=plan.model_dump(mode="json");row["candidate"]=candidate
        issues=catalog.errors(plan,period)+assumption_issues(question,candidate,catalog,capability)
        if issues:
            feedback=issues;local.append({"verdict":"revise","issues":issues})
            row.update(status="local_rejected",issues=issues);continue
        try:review=Review.model_validate_json(judge(JUDGE,json.dumps({**base,"candidate":candidate,"schema":Review.model_json_schema()})))
        except Exception as exc:
            row.update(status="judge_error",error_type=type(exc).__name__);break
        row.update(status=review.verdict,issues=review.issues)
        if review.verdict=="pass":
            return {"status":"validated","behavior":plan.behavior,"executable":plan.behavior=="answer","plan":candidate,"trace":trace,"local_reviews":local}
        feedback=review.issues
    return {"status":"blocked","behavior":None,"executable":False,"plan":None,"trace":trace,"local_reviews":local}
