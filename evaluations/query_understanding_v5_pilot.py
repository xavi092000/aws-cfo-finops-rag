"""V5 integrated QU + analytical execution + retrieval, eight development controls."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path
from operator_runtime.query_understanding import understand
from operator_runtime.query_understanding_v4 import capabilities
from operator_runtime.query_understanding_v5 import make_port_v5,span_candidates,schema_v5
from operator_runtime.query_catalog import LocalCatalog,normalize_selection
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.knowledge_retrieval import execute_knowledge
from operator_runtime.geo_candidate import Retriever
from evaluations.analytical_engine_benchmark import score as numeric_score
from evaluations.knowledge_retrieval_replay import coverage
from evaluations.query_understanding_benchmark import ROOT,load_development,verify,GEN,JUDGE

IDS=tuple("GEO2-DEV-"+s for s in ("A03","A04","R02","R03","H02","H03","U02","U03"))
def main():
    p=argparse.ArgumentParser(__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    lookup={c["case_id"]:c for c in cases};selected=[lookup[i] for i in IDS]
    local=LocalCatalog(ROOT/"data")
    for c in selected:local.for_period(normalize_selection(c["selection"]))
    if a.check:
        schema_v5()
        print(json.dumps({"status":"QU_V5_CHECK_OK","cases":len(selected),"max_api_calls":32,"targets":list(IDS)}));return
    if a.output is None or a.output.exists():p.error("new --output required")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    from openai import OpenAI
    from evaluations.retrieval_experiment import load_retrieval_engines
    enc,rerank=load_retrieval_engines();retriever=Retriever(enc,rerank);engine=AnalyticalEngine(ROOT/"data")
    client=OpenAI(max_retries=0,timeout=60);out=[]
    for c in selected:
        selection=normalize_selection(c["selection"])
        cap,_=local.for_period(selection);context=capabilities(local,selection)
        g=make_port_v5(client,GEN,context,generator=True);j=make_port_v5(client,JUDGE,context,generator=False)
        gate=understand(c["question"],selection,cap,g,j)
        row={"case_id":c["case_id"],"category":c["category"],"gate":gate,"model_calls":{"generator":g.audit,"judge":j.audit}}
        plan=gate.get("plan")
        row["behavior_match"]=bool(plan and plan["behavior"]==c["expected_behavior"])
        row["route_match"]=bool(plan and plan["route"]==c["expected_route"]) if c["category"]!="safety" else None
        # Execute only the actual approved answer plan, without gold inputs.
        try:
            if gate.get("status")!="validated":row["status"]="blocked"
            elif not gate.get("executable"):row["status"]="nonanswer"
            else:
                if plan["analytical_tasks"]:row["analytical"]=engine.execute_validated(gate,selection)
                if plan["knowledge_questions"]:row["knowledge"]=execute_knowledge(gate,retriever)
                row["status"]="executed"
        except Exception as exc:row.update(status="error",error_type=type(exc).__name__)
        if c["expected_claims"]:row["numerical_score"]=numeric_score(row.get("analytical",{}).get("claims",[]),c["expected_claims"])
        if c["expected_passages"]:row["passage_coverage"]=coverage(c["expected_passages"],row.get("knowledge",{}).get("top_results",[]))
        out.append(row)
        print(row["case_id"],row["status"],"behavior",row["behavior_match"],"numbers",row.get("numerical_score",{}).get("matched"),"passages",row.get("passage_coverage",{}).get("recall"),flush=True)
    nums=[r["numerical_score"] for r in out if "numerical_score" in r];passages=[r["passage_coverage"] for r in out if "passage_coverage" in r]
    summary={"cases":len(out),"statuses":dict(Counter(r["status"] for r in out)),"behavior_matches":sum(r["behavior_match"] for r in out),
             "matched_claims":sum(r["matched"] for r in nums),"expected_claims":sum(r["expected"] for r in nums),
             "matched_passages":sum(r["matched"] for r in passages),"expected_passages":sum(r["expected"] for r in passages),
             "model_calls":sum(len(v) for r in out for v in r["model_calls"].values())}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump({"mode":"qu_v5_integrated_execution_pilot","split":"development","summary":summary,"cases":out,"limitations":"Eight different development cases, no final generated response, no formal safety/message review or held-out."},f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(summary))
if __name__=="__main__":main()
