"""Bounded generator fallback; same V6 gate on every attempt."""
import json
from operator_runtime.query_understanding import Understanding
from operator_runtime.query_understanding_v6 import make_ports_v6, understand_v6

PRIMARY="gpt-4.1-mini-2025-04-14"
FALLBACK="gpt-5.4-mini-2026-03-17"
JUDGE="gpt-5.4-2026-03-05"
RULES='\nBefore writing the JSON plan, independently check:\n- identify every requested operation, scope, time grain, comparator and documentary clause;\n- distinguish missing user choices from genuinely unavailable data. Do not decide for the user.\n  When a comparison lacks a reporting grain, metric, dataset or comparator, ask for all\n  materially missing choices. Explain that an outside-selection comparator requires\n  changing the selection, without assuming its identity or widening it yourself.\n- budget and budget variance are only supported as unfiltered daily-record aggregates.\n  A request for a team-level or otherwise filtered budget cannot be silently mapped\n  to a different entity or dropped to an aggregate. Clarify the intended scope\n  and the supported aggregate alternative unless the metric is explicitly unavailable.\n- an explicitly named dataset with no requested filter or grouping means its aggregate;\n  never ask for unnecessary product, service or division filters.\n- documentary questions, including policy KPIs, are delegated to retrieval, not rejected\n  because numerical datasets lack the answer. Preserve every independent documentary\n  facet as original spans. If both tasks are supported, answer via the hybrid route.\n- for clarify/abstain, route is null, all executable tasks and span selectors empty;\n  the message must cover the actual material ambiguity or availability limitation.\n- on correction, re-evaluate the entire original request and all prior feedback.\n  Do not repeat a rejected task; do not replace a valid answerable request with\n  an unnecessary clarification. Check the wire schema before emitting.\n'

RETRYABLE={"wire_rejected","schema_rejected","local_rejected","revise"}
def approved(gate):
    if gate.get("status")!="validated":return False
    plan=Understanding.model_validate(gate["plan"])
    trace=gate.get("trace",[])
    if (not trace or trace[-1].get("status")!="pass"
        or trace[-1].get("candidate")!=gate["plan"]
        or plan.behavior!=gate.get("behavior")
        or gate.get("executable") is not (plan.behavior=="answer")):
        raise ValueError("invalid approved gate")
    return True

def fallback_allowed(gate):
    # Do not retry provider errors or a judge outage as if they were semantic rejections.
    trace=gate.get("trace",[])
    return (gate.get("status")=="blocked" and gate.get("plan") is None
        and gate.get("executable") is False and len(trace)==2
        and all(t.get("status") in RETRYABLE for t in trace))

def choose(primary, fallback=None):
    """Pure, label-free policy used in runtime and offline replay."""
    if approved(primary):return primary,"primary"
    if fallback_allowed(primary) and fallback is not None:
        if approved(fallback):return fallback,"fallback"
        return fallback,"blocked"
    return primary,"blocked"

def make_enriched_ports(client,model,capability):
    g,j=make_ports_v6(client,model,JUDGE,capability)
    def generator(system,payload):return g(system+RULES,payload)
    generator.audit=g.audit
    return generator,j

def run_cascade(question,period,catalog,capability,client,*,port_factory=make_enriched_ports):
    """Run at most two V6 attempts per model; no execution or downstream side effects."""
    gates={};calls={}
    def stage(label,model):
        g,j=port_factory(client,model,capability)
        calls[label+"_generator"]=g.audit;calls[label+"_judge"]=j.audit
        result=understand_v6(question,period,catalog,capability,g,j,max_corrections=1)
        gates[label]=result
        return result
    primary=stage("primary",PRIMARY)
    secondary=None
    if fallback_allowed(primary):secondary=stage("fallback",FALLBACK)
    gate,selected=choose(primary,secondary)
    return {"gate":gate,"selected":selected,"cascade_gates":gates,"model_calls":calls}
