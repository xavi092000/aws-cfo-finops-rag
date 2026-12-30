"""Free replay of the recorded V5 failures; recovered plans are NOT approved."""
import argparse
import json
import hashlib
from pathlib import Path
from operator_runtime.query_understanding import Understanding
from operator_runtime.query_understanding_v51 import normalize_v51,budget_assumption_issues
from operator_runtime.query_catalog import LocalCatalog,normalize_selection
from evaluations.query_understanding_benchmark import ROOT,load_development,verify
from evaluations.query_understanding_v5_pilot import IDS

def diagnose(source,cases,local=None):
    if source.get("mode")!="qu_v5_integrated_execution_pilot" or source.get("split")!="development":
        raise ValueError("expected recorded V5 development pilot")
    rows=source["cases"];ids=[r["case_id"] for r in rows]
    if len(ids)!=len(IDS) or set(ids)!=set(IDS):raise ValueError("unexpected pilot cohort")
    out=[]
    for r in rows:
        c=cases[r["case_id"]];gate=r["gate"]
        row={"case_id":r["case_id"],"original_status":gate["status"]}
        if gate["status"]=="blocked":
            traces=r["model_calls"]["generator"]
            raw=traces[-1].get("wire_output") if traces else None
            if raw is None:row["status"]="no_saved_wire_output"
            else:
                try:
                    text,notes=normalize_v51(json.dumps(raw),c["question"])
                    plan=Understanding.model_validate_json(text)
                    issues=budget_assumption_issues(c["question"],plan.model_dump())
                    if local:
                        period=normalize_selection(c["selection"])
                        cap,_=local.for_period(period);issues+=cap.errors(plan,period)
                    row.update(status="guard_rejected" if issues else "structurally_recovered_pending_judge",
                               plan=plan.model_dump(mode="json"),normalization=notes,issues=issues,execution_authorized=False)
                except Exception as exc:row.update(status="still_invalid",error_type=type(exc).__name__,execution_authorized=False)
        elif gate.get("executable"):
            issues=budget_assumption_issues(c["question"],gate["plan"])
            row.update(status="guard_rejected" if issues else "unchanged_prior_approval",issues=issues,
                       execution_authorized=False)
        else:row.update(status="unchanged_nonanswer",execution_authorized=False)
        out.append(row)
    return {"mode":"offline_v51_transport_replay","split":"development","new_model_calls":0,"executed_cases":0,
            "summary":{"cases":len(out),"structurally_recovered":sum(r["status"]=="structurally_recovered_pending_judge" for r in out),
                       "guard_rejected":sum(r["status"]=="guard_rejected" for r in out),
                       "still_invalid":sum(r["status"]=="still_invalid" for r in out)},
            "cases":out,"limitations":"No semantic approval for recovered plans; no execution. Budget veto is a conservative lexical control, not full semantic scope validation."}

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("output exists")
    raw=a.input.read_bytes()
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(cases)
    local=LocalCatalog(ROOT/"data")
    result=diagnose(json.loads(raw),{c["case_id"]:c for c in cases},local)
    result["input_sha256"]=hashlib.sha256(raw).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,ensure_ascii=False)
    for r in result["cases"]:print(r["case_id"],r["status"],"; ".join(r.get("issues",[])))
    print(json.dumps(result["summary"]))
if __name__=="__main__":main()
