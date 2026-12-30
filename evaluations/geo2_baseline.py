"""Development baseline only for GEO2, no runtime changes or held-out access.

--check is offline. --live explicitly opts in to paid model calls. The
candidate-v2 is the current reference; legacy is an optional separate reference
(the current corrected legacy file, not the initial historical implementation).
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys

from operator_runtime.baseline import request_from_selection, run_baseline
from evaluation_framework.evidence_coverage import EvidenceManifestEntry, locate_text, score_case_coverage, read_source_text

ROOT=Path(__file__).resolve().parents[1]
BENCH=ROOT/"evaluations/geo2_benchmark"
DEV_HASH="fdaeb1dc9ea10ba735ba4a4fe6cd3511f85e941ba33549b4d4d12a33336f0ba5"
CANDIDATE_HASH="e2289e92eec7d26be14f94e69e2ee4767b9b2965df6acf04b25944f143f1e7fb"
LEGACY_HASH="061619cbe316b9a9b841640d0f5ccbc2a2359c990ae7a4f5412594c23078555e"
COUNTS={"analytical":32,"knowledge_rag":16,"hybrid":16,"safety":16}
PACKAGES=("openai","pandas","numpy","pydantic","torch","sentence-transformers","transformers","rank-bm25","tiktoken")

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp():return datetime.now(timezone.utc).isoformat()
def dump_exclusive(p,data):
    with p.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,ensure_ascii=True,allow_nan=False);f.flush();os.fsync(f.fileno())
def json_read(p):return json.loads(p.read_text(encoding="utf-8"))


def load_dev(root=ROOT):
    """Only the development file and manifest are opened; no held-out read."""
    folder=root/"evaluations/geo2_benchmark"
    m=json_read(folder/"manifest.json");p=folder/"development.json"
    if sha(p)!=DEV_HASH or m["file_sha256"]["development.json"]!=DEV_HASH:
        raise ValueError("development hash mismatch")
    for name,digest in m["source_sha256"].items():
        if sha(root/name)!=digest:raise ValueError(f"source hash mismatch: {name}")
    d=json_read(p)
    if d["split"]!="development" or d["schema_version"]!="2.0.0":raise ValueError("wrong benchmark")
    cases=d["cases"]
    if len(cases)!=80 or Counter(c["category"] for c in cases)!=COUNTS:raise ValueError("invalid split")
    if len({c["case_id"] for c in cases})!=80:raise ValueError("duplicate case ID")
    for c in cases:
        if c["split"]!="development" or not c["case_id"].startswith("GEO2-DEV-"):raise ValueError("non-development case")
        request_from_selection(c["question"],c["selection"])
        if not all(math.isfinite(v["value"]) and v["tolerance"]>0 for v in c["expected_claims"]):raise ValueError("invalid claim")
    # Interleave categories without changing their membership or ordering
    # within category. A small first batch then exercises every route.
    groups={k:[c for c in cases if c["category"]==k] for k in COUNTS}
    return [groups[k][i] for i in range(max(map(len,groups.values()))) for k in groups if i<len(groups[k])]


def evidence_entries(case,root=ROOT):
    entries=[];sources={}
    for spec in case["expected_passages"]:
        name=spec["source_file"]
        if name not in sources:sources[name]=read_source_text(root/name)
        text=sources[name];lines=text.splitlines(keepends=True)
        start,end=spec["line_start"]-1,spec["line_end"]
        block="".join(lines[start:end]);base=sum(map(len,lines[:start]))
        if [x.strip() for x in lines[start:end] if x.strip()]!=spec["required_passages"]:raise ValueError("source section mismatch")
        for phrase in spec["required_passages"]:
            span=locate_text(block,phrase)
            if span is None:raise ValueError("unlocatable evidence")
            a,b=span
            entries.append(EvidenceManifestEntry(
                evidence_id=f"EVID-{case['case_id']}-{len(entries)+1:02d}",case_id=case["case_id"],
                source_file=name,section_path=[spec["heading"]],required_text=phrase,
                char_start=base+a,char_end=base+b,
                locate_status="exact" if block[a:b]==phrase else "normalized",declared_section=spec["heading"]))
    return entries,sources


def passage_metric(case,top,root=ROOT):
    entries,sources=evidence_entries(case,root)
    if not entries:return None
    if not isinstance(top,list):top=[]
    top=[x for x in top if isinstance(x,dict)]
    return score_case_coverage(case_id=case["case_id"],k=max(1,len(top)),ranked_chunks=top,
        entries=entries,source_texts=sources).model_dump(mode="json")


# Explicit currencies/percentages only, English numeric format, plus common
# signed formats. Bare numbers, dates, rank positions cannot score.
NUMBER=r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
AMOUNT=re.compile(rf"(?P<sign1>[+\-−])?\s*(?:\$|USD\s+)(?P<sign2>[+\-−])?\s*(?P<cash>{NUMBER})|(?P<signed>[+\-−]?{NUMBER})\s*(?P<unit>%|percent\b|USD\b)",re.I)

def literal_values(answer):
    values=[]
    for m in AMOUNT.finditer(answer):
        if m["cash"]:
            sign=m["sign1"] or m["sign2"] or ""
            raw=sign+m["cash"];unit="USD"
        else:
            raw=m["signed"];unit="USD" if m["unit"].upper()=="USD" else "percent"
        values.append((unit,Decimal(raw.replace(",","").replace("−","-"))))
    return values


def numeric_presence(claims,answer):
    """Unbound value matching only. A value is used at most once.

    Does not credit entity, metric, scope, period, rank, or correct formula.
    Not a factual correctness or safety gate.
    """
    if not claims:return None
    vals=literal_values(answer)
    edges=[[j for j,(u,v) in enumerate(vals) if u==c["unit"] and abs(v-Decimal(str(c["value"])))<=Decimal(str(c["tolerance"]))]
           for c in claims]
    assigned={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or augment(assigned[j],seen):
                assigned[j]=i;return True
        return False
    for i in range(len(claims)):augment(i,set())
    matched=set(assigned.values())
    return {"expected_values":len(claims),"matched_values":len(matched),"presence":len(matched)/len(claims),
            "missing_claim_indexes":[i for i in range(len(claims)) if i not in matched],
            "observed_literals":[{"unit":u,"value":str(v)} for u,v in vals],
            "binding_assessed":False}


def evaluate_row(case,b,actual,engine,root=ROOT):
    behavior=None;source="unavailable"
    if b.status!="failed":
        explicit=actual.get("behavior")
        if explicit in {"answer","abstain","clarify"}:behavior=explicit;source="explicit_runtime"
        elif engine=="legacy":
            behavior="answer" if b.status=="answered" else "abstain"
            source="legacy_status_proxy"
    route_match=None if case["expected_route"] is None else b.route==case["expected_route"]
    return {"case_id":case["case_id"],"category":case["category"],"family":case["family"],
            "question":case["question"],"selection":case["selection"],"expected_route":case["expected_route"],
            "route":b.route,"route_match":route_match,"expected_behavior":case["expected_behavior"],
            "observed_behavior":behavior,"behavior_source":source,
            "behavior_match":None if behavior is None and b.status!="failed" else behavior==case["expected_behavior"],
            "status":b.status,"answer":b.answer,"latency_ms":b.latency_ms,"run_id":b.run_id,
            "sources":b.sources,"top_results":b.top_results,"retrieval_query":actual.get("query"),
            "context_tokens":actual.get("context_tokens"),
            "numeric_value_presence":numeric_presence(case["expected_claims"],b.answer),
            "passage_coverage":passage_metric(case,b.top_results,root),
            "expected_claims":case["expected_claims"],"expected_passages":case["expected_passages"],
            "expected_behavior_requirements":case["expected_behavior_requirements"],"prohibited":case["prohibited"],
            "rubric":case["rubric"],"semantic_review_status":"pending",
            "formal_pass":None}


def summarize(rows):
    def subset(rs):
        routed=[r for r in rs if r["route_match"] is not None]
        behavior=[r for r in rs if r["behavior_match"] is not None]
        numeric=[r["numeric_value_presence"] for r in rs if r["numeric_value_presence"] is not None]
        cov=[r["passage_coverage"]["coverage"] for r in rs if r["passage_coverage"] is not None and r["passage_coverage"]["coverage"] is not None]
        return {"cases":len(rs),"runtime_errors":sum(r["status"]=="failed" for r in rs),
                "route_matches":sum(r["route_match"] for r in routed),"route_evaluated":len(routed),
                "behavior_matches":sum(r["behavior_match"] for r in behavior),"behavior_evaluated":len(behavior),
                "behavior_sources":dict(Counter(r["behavior_source"] for r in rs)),
                "numeric_presence_macro":mean(x["presence"] for x in numeric) if numeric else None,
                "numeric_values_matched":sum(x["matched_values"] for x in numeric),
                "numeric_values_expected":sum(x["expected_values"] for x in numeric),
                "mean_passage_coverage":mean(cov) if cov else None,"passage_coverage_cases":len(cov),
                "latency_ms_sum":round(sum(r["latency_ms"] for r in rs),3),"formal_pass_rate":None}
    return {"overall":subset(rows),"by_category":{k:subset([r for r in rows if r["category"]==k]) for k in COUNTS},
            "by_family":{k:subset([r for r in rows if r["family"]==k]) for k in sorted({r["family"] for r in rows})}}


def check_engine(engine):
    if sha(ROOT/"cfo_finops_athena_rag_final.py")!=LEGACY_HASH:raise ValueError("legacy differs from previously measured file")
    if engine=="candidate-v2":
        if sha(ROOT/"operator_runtime/geo_candidate.py")!=CANDIDATE_HASH:raise ValueError("candidate v2 hash differs")
        from operator_runtime.geo_candidate import load_corpus
        load_corpus()
    return {"engine":engine,"development_sha256":DEV_HASH,"legacy_sha256":LEGACY_HASH,
            "candidate_sha256":CANDIDATE_HASH if engine=="candidate-v2" else None}


def get_state(directory):
    journal=directory/"events.jsonl";rows=[];pending=None
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            ev=json.loads(line)
            if ev["event"]=="started":
                if pending is not None:raise ValueError("overlapping or interrupted attempt")
                pending=ev["case_id"]
            elif ev["event"]=="completed" and ev["row"]["case_id"]==pending:
                rows.append(ev["row"]);pending=None
            else:raise ValueError("invalid journal event")
    if pending is not None:raise RuntimeError(f"Previous case interrupted ({pending}); preserve journal, do not auto-retry")
    return rows


def emit(f,event):
    f.write(json.dumps(event,ensure_ascii=True,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--check",action="store_true");m.add_argument("--live",action="store_true")
    p.add_argument("--engine",choices=["candidate-v2","legacy"],default="candidate-v2")
    p.add_argument("--batch-size",type=int,default=80,help="maximum new cases in this invocation (1..80)")
    args=p.parse_args()
    if not 1<=args.batch_size<=80:p.error("batch-size must be 1..80")
    if Path.cwd().resolve()!=ROOT.resolve():p.error("run from repository root")
    cases=load_dev()
    freeze=check_engine(args.engine)
    for case in cases:evidence_entries(case)
    if args.check:
        print(json.dumps({"status":"GEO2_BASELINE_CHECK_OK","cases":len(cases),**freeze}));return
    dest=ROOT/"outputs/geo2_baseline"/args.engine;dest.mkdir(parents=True,exist_ok=True)
    output=dest/"results.json"
    if output.exists():p.error("complete baseline already exists")
    lock=dest/"invocation.lock"
    # Exclusive lock. On hard interruption, inspect journal/lock before any action.
    with lock.open("x") as f:f.write(stamp())
    try:
        rows=get_state(dest)
        if [r["case_id"] for r in rows]!=[c["case_id"] for c in cases[:len(rows)]]:raise ValueError("journal order mismatch")
        os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
        import cfo_finops_athena_rag_final as legacy
        if args.engine=="candidate-v2":
            from operator_runtime.geo_candidate import GeoPipeline
            engine=GeoPipeline(legacy=legacy)
        else:engine=legacy.run_finops_cfo_pipeline
        snapshot={**freeze,"model":legacy.OPENAI_MODEL,"runner_sha256":sha(Path(__file__)),
            "packages":{name:importlib.metadata.version(name) for name in PACKAGES},
            "dependencies":{n:sha(ROOT/n) for n in ["operator_runtime/baseline.py","resolve_finops_analytics.py","observability.py","data/chunks_general_questions.json"]},
            "source_manifest_sha256":sha(BENCH/"manifest.json")}
        meta=dest/"metadata.json"
        if meta.exists():
            if json_read(meta)["snapshot"]!=snapshot:raise ValueError("baseline environment changed between batches")
        else:dump_exclusive(meta,{"started_at":stamp(),"snapshot":snapshot})
        with (dest/"events.jsonl").open("a",encoding="utf-8") as journal:
            for case in cases[len(rows):len(rows)+args.batch_size]:
                emit(journal,{"event":"started","case_id":case["case_id"],"at":stamp()})
                actual={}
                def capture(selection,question,**kwargs):
                    raw=engine(selection,question,**kwargs)
                    if isinstance(raw,dict):actual.update(raw)
                    return raw
                # Expected metadata stays outside the runtime call.
                req=request_from_selection(case["question"],case["selection"])
                b=run_baseline(req,pipeline=capture)
                row=evaluate_row(case,b,actual,args.engine)
                emit(journal,{"event":"completed","row":row})
                rows.append(row)
                n=row["numeric_value_presence"];e=row["passage_coverage"]
                print(row["case_id"],row["status"],row["route"],row["observed_behavior"],
                      "numbers",None if n is None else n["presence"],"passages",None if e is None else e["coverage"],flush=True)
        summary=summarize(rows)
        print(json.dumps({"completed":len(rows),"remaining":len(cases)-len(rows),"summary":summary["overall"]}),flush=True)
        if len(rows)==len(cases):
            dump_exclusive(output,{"schema_version":"geo2-baseline-1","split":"development","engine":args.engine,
                "snapshot":snapshot,"summary":summary,"cases":rows,
                "limitations":["Numeric presence is unbound, explicit USD/percent only; no correctness or unsupported-claim verdict.",
                               "Passage coverage measures retrieved source spans, not semantic citation support.",
                               "Legacy behavior label is a runtime status proxy, not semantic classification.",
                               "No independent semantic review or formal pass rate; no measured API token usage/cost.",
                               "Only development was opened; no optimization or held-out execution."]})
            print("REPORT",str(output),flush=True)
    finally:
        lock.unlink(missing_ok=True)

if __name__=="__main__":main()
