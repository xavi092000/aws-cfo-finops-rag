"""Offline oracle benchmark. Evaluates executor alone; no LLM or held-out."""
import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from operator_runtime.analytical_engine import AnalyticalEngine, claim_key
from operator_runtime.query_catalog import normalize_selection
from evaluations.query_understanding_benchmark import ROOT, verify, load_development

def score(actual,expected):
    a={claim_key(c):c for c in actual}
    e={claim_key(c):c for c in expected}
    if len(a)!=len(actual) or len(e)!=len(expected): raise ValueError("duplicate claim keys")
    matched=[]; wrong=[]; missing=[]; extra=[]
    for k,c in e.items():
        if k not in a: missing.append(c); continue
        error=abs(Decimal(str(a[k]["value"]))-Decimal(str(c["value"])))
        if error<=Decimal(str(c["tolerance"])): matched.append(c)
        else: wrong.append({"expected":c,"actual":a[k]})
    extra=[c for k,c in a.items() if k not in e]
    return {"status":"pass" if not(wrong or missing or extra) else "fail",
            "expected":len(e),"matched":len(matched),"wrong":wrong,"missing":missing,"extra":extra}

def run(root=ROOT):
    cases=load_development(root/"evaluations/geo2_benchmark/development.json")
    refs=verify(cases)
    engine=AnalyticalEngine(root/"data")
    rows=[]
    for c in cases:
        if c["category"] not in {"analytical","hybrid"}: continue
        ref=refs[c["case_id"]]
        plan={"behavior":"answer","route":ref["route"],"analytical_tasks":ref["analytical_tasks"],
              "knowledge_questions":[ref["knowledge_question"]] if ref["knowledge_question"] else []}
        row={"case_id":c["case_id"],"category":c["category"]}
        try:
            result=engine.execute_plan(plan,normalize_selection(c["selection"]))
            row.update(result=result,score=score(result["claims"],c["expected_claims"]))
        except Exception as exc:
            row["score"]={"status":"error","expected":len(c["expected_claims"]),"matched":0}
            row["error"]={"type":type(exc).__name__,"message":str(exc)[:500]}
        rows.append(row)
        print(row["case_id"],row["score"]["status"],row["score"]["matched"],"/",row["score"]["expected"])
    def summarize(seq):
        count=Counter(x["score"]["status"] for x in seq)
        return {"cases":len(seq),"pass":count["pass"],"fail":count["fail"],"error":count["error"],
                "expected_claims":sum(x["score"]["expected"] for x in seq),
                "matched_claims":sum(x["score"]["matched"] for x in seq)}
    return {"mode":"oracle_executor_only","split":"development","model_calls":0,
            "summary":summarize(rows),"by_category":{k:summarize([x for x in rows if x["category"]==k]) for k in ("analytical","hybrid")},
            "cases":rows,"limitations":"Reference plans supplied directly; no interpretation, retrieval, generation or semantic evaluation measured."}

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--oracle",action="store_true",required=True)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.output.exists(): p.error("output exists")
    report=run()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report["summary"]))
    if report["summary"]["fail"] or report["summary"]["error"]: raise SystemExit(1)

if __name__=="__main__": main()
