"""Replay saved GEO2 V4 gate decisions through the deterministic engine, offline."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.query_catalog import normalize_selection
from evaluations.analytical_engine_benchmark import score
from evaluations.query_understanding_benchmark import ROOT, load_development, verify

V4_IDS=frozenset("GEO2-DEV-"+s for s in (
    "A07 A16 A29 H09 H10 H11 A06 U01 U05 U06 U09 U13 A01 R01 H01 U11".split()))
NUMERIC={"analytical","hybrid"}

def validate_report(report,cases):
    """Require the complete targeted development cohort; never accept held-out."""
    if report.get("status")!="complete" or report.get("completed")!=16 or report.get("remaining")!=0 or report.get("interrupted"):
        raise ValueError("expected complete V4 targeted regression")
    rows=report.get("cases",[])
    ids=[r["case_id"] for r in rows]
    if len(ids)!=len(V4_IDS) or set(ids)!=V4_IDS:
        raise ValueError("unexpected, duplicate or missing V4 case ID")
    for row in rows:
        c=cases[row["case_id"]]
        if c["split"]!="development" or row["category"]!=c["category"] or row["question"]!=c["question"]:
            raise ValueError("case identity mismatch")
    return rows

def authorize(gate):
    """Check internal consistency of recorded gate output, not cryptographic provenance."""
    if not isinstance(gate,dict) or gate.get("status")!="validated" or gate.get("behavior")!="answer" or gate.get("executable") is not True:
        return False
    trace=gate.get("trace")
    if not isinstance(trace,list) or not trace: return False
    last=trace[-1]
    return isinstance(last,dict) and last.get("status")=="pass" and last.get("issues")==[] and isinstance(gate.get("plan"),dict) and last.get("candidate")==gate["plan"]

def replay(report,cases,engine):
    rows=validate_report(report,cases)
    out=[]
    for saved in rows:
        c=cases[saved["case_id"]]
        gate=saved["result"]
        row={"case_id":c["case_id"],"category":c["category"],
             "recorded_gate_status":gate.get("status"),"recorded_behavior":gate.get("behavior"),
             "recorded_route":(gate.get("plan") or {}).get("route"),
             "expected_route":c["expected_route"]}
        # Do not send reference data or expected answers to the executor.
        expected=c["expected_claims"]
        if c["category"] not in NUMERIC:
            row.update(status="not_analytical",reason="knowledge/safety not scored by this replay")
            # Record whether the saved plan attempted a financial task (do not execute it).
            row["unexpected_analytical_tasks"]=bool((gate.get("plan") or {}).get("analytical_tasks"))
        elif not authorize(gate):
            row.update(status="blocked",expected=len(expected),matched=0,reason="no consistent recorded approval of an answer")
        else:
            try:
                result=engine.execute_validated(gate,normalize_selection(c["selection"]))
                numerical=score(result["claims"],expected)
                route_ok=result["route"]==c["expected_route"]
                row.update(status="pass" if numerical["status"]=="pass" and route_ok else "fail",
                           route_match=route_ok,expected=numerical["expected"],matched=numerical["matched"],
                           numerical_score=numerical,result=result,executed_plan=gate["plan"])
            except Exception as exc:
                row.update(status="error",expected=len(expected),matched=0,error_type=type(exc).__name__,error=str(exc)[:500])
        out.append(row)
    relevant=[r for r in out if r["category"] in NUMERIC]
    def summarize(seq):
        counts=Counter(r["status"] for r in seq)
        return {"cases":len(seq),"pass":counts["pass"],"fail":counts["fail"],"blocked":counts["blocked"],"error":counts["error"],
                "expected_claims":sum(r["expected"] for r in seq),"matched_claims":sum(r["matched"] for r in seq)}
    return {"mode":"recorded_v4_plan_to_analytical_executor","split":"development","new_model_calls":0,
            "saved_cases":len(out),"nonanalytical_not_scored":len(out)-len(relevant),
            "summary":summarize(relevant),"by_category":{k:summarize([r for r in relevant if r["category"]==k]) for k in sorted(NUMERIC)},
            "cases":out,"limitations":"Selected V4 regression only, not generalization. Saved approvals are replayed, not independently regenerated. Hybrid knowledge tasks remain pending. No final-answer, safety, semantic or held-out score."}

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("output exists")
    raw=a.input.read_bytes()
    report=json.loads(raw)
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json")
    verify(cases)
    lookup={c["case_id"]:c for c in cases}
    validate_report(report,lookup)
    result=replay(report,lookup,AnalyticalEngine(ROOT/"data"))
    result["input_sha256"]=hashlib.sha256(raw).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,ensure_ascii=False)
    for r in result["cases"]:
        print(r["case_id"],r["status"],f"{r['matched']}/{r['expected']}" if "expected" in r else "")
    print(json.dumps(result["summary"]))
    print("Non-analytical excluded:",result["nonanalytical_not_scored"],"; new LLM calls: 0")
if __name__=="__main__":main()
