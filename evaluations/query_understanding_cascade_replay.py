"""Replay paired development runs without new model calls; never tune on held-out."""
import argparse
import json
from pathlib import Path
from operator_runtime.query_understanding_cascade import PRIMARY,FALLBACK,JUDGE,choose,fallback_allowed
from evaluations.query_understanding_model_comparison import IDS,evaluate,metrics
from evaluations.query_understanding_benchmark import ROOT,REF_PATH,load_development,verify,sha,write_atomic

def inspect_arm(path,model,dev,refs):
    manifest=json.loads((path/"manifest.json").read_bytes())
    if (manifest.get("version")!="qu-model-comparison-v1" or manifest.get("split")!="development"
        or manifest.get("generator")!=model or manifest.get("judge")!=JUDGE or manifest.get("order")!=list(IDS)):
        raise ValueError("invalid arm manifest")
    if manifest["development_sha256"]!=sha(ROOT/"evaluations/geo2_benchmark/development.json") or manifest["reference_sha256"]!=sha(REF_PATH):
        raise ValueError("benchmark drift")
    for name,digest in manifest["source_sha256"].items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT.resolve()) or sha(p)!=digest:raise ValueError("source drift")
    result=json.loads((path/"results.json").read_bytes())
    rows=result["cases"];lookup={r["case_id"]:r for r in rows}
    if result["completed"]!=len(IDS) or result["remaining"] or result["interrupted"] or len(rows)!=len(IDS) or set(lookup)!=set(IDS):
        raise ValueError("incomplete arm")
    for cid,r in lookup.items():
        if r["question"]!=dev[cid]["question"] or r["reference"]!=refs[cid]:raise ValueError("case drift")
        for role,events in r["model_calls"].items():
            if role not in ("generator","judge") or len(events)>2 or any(e["model"]!=(model if role=="generator" else JUDGE) for e in events):
                raise ValueError("model audit mismatch")
    return manifest,lookup

def replay(primary,secondary,dev,refs):
    rows=[]
    for cid in IDS:
        a,b=primary[cid],secondary[cid]
        use=fallback_allowed(a["result"])
        gate,selected=choose(a["result"],b["result"] if use else None)
        calls={role:a["model_calls"][role]+(b["model_calls"][role] if use else []) for role in ("generator","judge")}
        row=evaluate(dev[cid],refs[cid],gate,calls)
        row.update(selected=selected,fallback_attempted=use)
        rows.append(row)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--input-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error("output exists")
    cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json");refs=verify(cases);dev={c["case_id"]:c for c in cases}
    ma,primary=inspect_arm(a.input_dir/"mini41",PRIMARY,dev,refs)
    mb,secondary=inspect_arm(a.input_dir/"mini54",FALLBACK,dev,refs)
    if {k:v for k,v in ma.items() if k!="generator"}!={k:v for k,v in mb.items() if k!="generator"}:raise ValueError("arms not comparable")
    rows=replay(primary,secondary,dev,refs)
    for r in rows:print(r["case_id"],r["selected"],r["evaluation"]["final"]["status"])
    result={"mode":"offline_cascade_replay","split":"development","new_model_calls":0,
            "fallback_attempted":sum(r["fallback_attempted"] for r in rows),"summary":metrics(rows),"cases":rows,
            "limitations":"Replay of two previously measured model runs; selected paths only; reported tokens and calls are simulated cascade usage from recorded events. Not a fresh live execution or independent semantic assessment."}
    a.output.parent.mkdir(parents=True,exist_ok=True);write_atomic(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"}))
if __name__=="__main__":main()
