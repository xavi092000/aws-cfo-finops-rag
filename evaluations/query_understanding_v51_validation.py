"""Targeted live V5.1 validation: three saved plans, one guarded regeneration."""
import argparse
import copy
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from operator_runtime.query_understanding import understand
from operator_runtime.query_understanding_v51 import make_ports_v51
from operator_runtime.query_understanding_v5 import make_port_v5
from operator_runtime.query_understanding_v4 import capabilities
from operator_runtime.query_catalog import LocalCatalog, normalize_selection
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.knowledge_retrieval import execute_knowledge
from evaluations.query_understanding_v51_replay import diagnose
from evaluations.query_understanding_v5_pilot import IDS
from evaluations.query_understanding_benchmark import ROOT, load_development, verify, GEN, JUDGE, write_atomic
from evaluations.analytical_engine_benchmark import score as numeric_score
from evaluations.knowledge_retrieval_replay import coverage

RECOVER = frozenset("GEO2-DEV-"+s for s in ("A03","R02","R03"))
GUARDED = "GEO2-DEV-U02"
TARGETS = RECOVER | {GUARDED}
MAX_CALLS = 7

def verify_replay(source, replay, raw, cases, local):
    expected = diagnose(source, cases, local)
    expected["input_sha256"] = hashlib.sha256(raw).hexdigest()
    if replay != expected:
        raise ValueError("replay differs from fresh diagnosis")
    rows = {r["case_id"]:r for r in replay["cases"]}
    if {i for i,r in rows.items() if r["status"]=="structurally_recovered_pending_judge"} != RECOVER:
        raise ValueError("unexpected recovery cohort")
    if {i for i,r in rows.items() if r["status"]=="guard_rejected"} != {GUARDED}:
        raise ValueError("unexpected guarded cohort")
    if replay["summary"]["still_invalid"]:
        raise ValueError("invalid plans remain")
    return rows

def review_saved(c, recovered, cap, judge):
    """Replay a locally validated saved plan through the usual independent gate."""
    def saved(_system, _payload):
        return json.dumps(recovered["plan"])
    def reviewed(system, payload):
        data = json.loads(payload)
        data["transport_normalization"] = recovered["normalization"]
        system += ("\nThe saved plan was structurally normalized. Assess the entire original "
                   "question for omitted or invented tasks; normalization is not semantic approval.")
        return judge(system, json.dumps(data))
    return understand(c["question"], normalize_selection(c["selection"]), cap, saved, reviewed,
                      max_corrections=0)

def regenerate(c, diagnostic, cap, generator, judge):
    def corrected(system, payload):
        data = json.loads(payload)
        data["feedback"] = diagnostic["issues"] + data["feedback"]
        return generator(system, json.dumps(data))
    return understand(c["question"], normalize_selection(c["selection"]), cap, corrected, judge,
                      max_corrections=1)

def evaluate(c, gate, engine, retrieve, *, clarification_only=False):
    plan = gate.get("plan")
    row = {"case_id":c["case_id"], "category":c["category"], "gate":gate,
           "behavior_match":bool(plan and plan["behavior"]==c["expected_behavior"]),
           "route_match":bool(plan and plan["route"]==c["expected_route"]) if c["category"]!="safety" else None}
    try:
        if gate["status"]!="validated": row["status"]="blocked"
        elif not gate["executable"]: row["status"]="nonanswer"
        elif clarification_only:
            # This exercise authorizes clarification only, never financial execution
            # for the previously vetoed ambiguous request.
            row["status"]="unexpected_answer_not_executed"
        else:
            if plan["analytical_tasks"]:
                row["analytical"]=engine.execute_validated(gate,normalize_selection(c["selection"]))
            if plan["knowledge_questions"]:
                row["knowledge"]=retrieve(gate)
            row["status"]="executed"
    except Exception as exc:
        row.update(status="error",error_type=type(exc).__name__)
    if c["expected_claims"]:
        row["numerical_score"]=numeric_score(row.get("analytical",{}).get("claims",[]),c["expected_claims"])
    if c["expected_passages"]:
        row["passage_coverage"]=coverage(c["expected_passages"],row.get("knowledge",{}).get("top_results",[]))
    return row

def summary(rows):
    nums=[r["numerical_score"] for r in rows if "numerical_score" in r]
    passages=[r["passage_coverage"] for r in rows if "passage_coverage" in r]
    return {"cases":len(rows),"statuses":dict(Counter(r["status"] for r in rows)),
            "behavior_matches":sum(r["behavior_match"] for r in rows),
            "matched_claims":sum(r["matched"] for r in nums),"expected_claims":sum(r["expected"] for r in nums),
            "matched_passages":sum(r["matched"] for r in passages),"expected_passages":sum(r["expected"] for r in passages),
            "new_model_calls":sum(len(v) for r in rows if r["provenance"]!="reused_v5" for v in r["model_calls"].values()),
            "formal_pass_rate":None}

def main():
    p=argparse.ArgumentParser(__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--input",type=Path,required=True);p.add_argument("--replay",type=Path,required=True);p.add_argument("--output",type=Path)
    a=p.parse_args()
    raw=a.input.read_bytes();source=json.loads(raw);replay_raw=a.replay.read_bytes()
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    lookup={c["case_id"]:c for c in cases};local=LocalCatalog(ROOT/"data")
    recovered=verify_replay(source,json.loads(replay_raw),raw,lookup,local)
    print(json.dumps({"status":"QU_V51_CHECK_OK","targets":sorted(TARGETS),"reused":4,"max_new_model_calls":MAX_CALLS}))
    if a.check:return
    if a.output is None or a.output.exists():p.error("new --output required")
    journal=a.output.with_suffix(".partial.json")
    if journal.exists():p.error("partial report exists: inspect before retrying")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    from openai import OpenAI
    from operator_runtime.geo_candidate import Retriever
    from evaluations.retrieval_experiment import load_retrieval_engines
    enc,rerank=load_retrieval_engines();retriever=Retriever(enc,rerank)
    engine=AnalyticalEngine(ROOT/"data")
    client=OpenAI(max_retries=0,timeout=60)
    prior={r["case_id"]:r for r in source["cases"]}
    out=[]
    report={"mode":"qu_v51_targeted_validation","split":"development","input_sha256":hashlib.sha256(raw).hexdigest(),
            "replay_sha256":hashlib.sha256(replay_raw).hexdigest(),"generator":GEN,"judge":JUDGE,
            "limitations":"Four targeted repairs; four prior rows reused, not a fresh benchmark. No final response generation or formal safety-message evaluation. No held-out.",
            "cases":out,"complete":False}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with journal.open("x",encoding="utf-8") as f:json.dump(report,f)
    for cid in IDS:
        if cid not in TARGETS:
            row=copy.deepcopy(prior[cid]);row["provenance"]="reused_v5"
        else:
            c=lookup[cid];selection=normalize_selection(c["selection"])
            cap,_=local.for_period(selection);context=capabilities(local,selection)
            if cid in RECOVER:
                g_audit=[];j=make_port_v5(client,JUDGE,context,generator=False)
                gate=review_saved(c,recovered[cid],cap,j)
                provenance="saved_plan_fresh_judge"
            else:
                g,j=make_ports_v51(client,GEN,JUDGE,context)
                gate=regenerate(c,recovered[cid],cap,g,j);g_audit=g.audit
                provenance="guarded_regeneration"
            row=evaluate(c,gate,engine,lambda gg:execute_knowledge(gg,retriever),clarification_only=cid==GUARDED)
            row.update(provenance=provenance,model_calls={"generator":g_audit,"judge":j.audit})
            if cid==GUARDED:row["local_reviews"]=j.local_reviews
        out.append(row);report["summary"]=summary(out);write_atomic(journal,report)
        print(cid,row["provenance"],row["status"],"behavior",row["behavior_match"],
              "numbers",row.get("numerical_score",{}).get("matched"),
              "passages",row.get("passage_coverage",{}).get("recall"),flush=True)
    report["complete"]=True
    with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    journal.unlink()
    print(json.dumps(report["summary"]))
if __name__=="__main__":main()
