"""Narrow V5 transport recovery and conservative budget-assumption veto."""
import json
import re
from operator_runtime.query_understanding import Understanding
from operator_runtime.query_understanding_v5 import normalize_v5,span_candidates,make_port_v5
from operator_runtime.knowledge_span_extraction import checked_spans

def normalize_v51(raw,question):
    options=span_candidates(question)
    d=json.loads(raw)
    notes=[]
    if isinstance(d,dict) and d.get("behavior")=="answer" and d.get("route") in {"analytical","general"}:
        ids=d.get("knowledge_span_ids");quotes=d.get("knowledge_verbatim_spans")
        if not isinstance(ids,list) or not isinstance(quotes,list) or len(ids)>8 or len(quotes)>8 or any(type(i) is not int for i in ids) or any(type(s) is not str for s in quotes):
            raise ValueError("malformed inactive selectors")
        if ids and quotes or len(set(ids))!=len(ids):raise ValueError("conflicting inactive selectors")
        lookup={x["id"]:x["text"] for x in options}
        if any(i not in lookup for i in ids):raise ValueError("unknown inactive selector")
        selected=[lookup[i] for i in ids] if ids else quotes
        if selected:
            checked_spans(question,selected)
            notes.append({"code":"inactive_selectors_canonicalized","route":d["route"],"original_selectors":selected,
                          "requires_semantic_review":True})
            d["knowledge_span_ids"]=[];d["knowledge_verbatim_spans"]=[]
    return normalize_v5(json.dumps(d),question,options),notes

def budget_assumption_issues(question,plan):
    """Conservative check for budget aggregates; deliberately not universal NLU.
    A selected period is not permission to infer financial scope or baseline.
    """
    plan=Understanding.model_validate(plan)
    if plan.behavior!="answer":return []
    q=question.casefold()
    issues=[]
    for t in plan.analytical_tasks:
        if not set(t.metrics)&{"allocated_budget","variance_usd","variance_pct"}:continue
        scope_pattern=r"\bproducts?\b" if t.dataset=="products" else r"\binternal\b"
        if not re.search(scope_pattern,q):
            msg=f"Budget calculation requires an explicit {t.dataset} scope; ask which dataset the user intends."
            if msg not in issues:issues.append(msg)
        if not re.search(r"\bbudget(?:s|ed|ary)?\b",q):
            msg="Budget baseline is not explicitly requested; clarify what expectation or comparator the user means."
            if msg not in issues:issues.append(msg)
    return issues

def make_ports_v51(client,generator_model,judge_model,capability):
    if generator_model==judge_model:raise ValueError("separate model identities required")
    base_g=make_port_v5(client,generator_model,capability,generator=True)
    base_j=make_port_v5(client,judge_model,capability,generator=False)
    local_reviews=[]
    def gen(system,payload):
        q=json.loads(payload)["question"]
        try:return base_g(system,payload)
        except ValueError:
            event=base_g.audit[-1]
            if "wire_output" not in event:raise
            result,notes=normalize_v51(json.dumps(event["wire_output"]),q)
            if not notes:raise
            event["status"]="normalized_requires_review";event["normalization"]=notes
            return result
    def judge(system,payload):
        data=json.loads(payload)
        issues=budget_assumption_issues(data["question"],data["candidate"])
        if issues:
            local_reviews.append({"verdict":"revise","issues":issues})
            return json.dumps({"verdict":"revise","issues":issues})
        # Make discarded selectors visible; require review of entire original request.
        notes=base_g.audit[-1].get("normalization",[])
        if notes:
            data["transport_normalization"]=notes
            system+="\nCheck the original question carefully for missing independent knowledge requests. Inactive transport selectors were canonicalized; do not approve an analytical-only plan if the user actually asked for knowledge too."
        return base_j(system,json.dumps(data))
    gen.audit=base_g.audit;judge.audit=base_j.audit;judge.local_reviews=local_reviews
    return gen,judge
