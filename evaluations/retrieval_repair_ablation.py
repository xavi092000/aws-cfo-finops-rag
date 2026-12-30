"""Offline retrieval ablation against saved development plans; no model API calls."""
import argparse
import json
import math
import os
import re
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from operator_runtime.geo_candidate import Retriever,format_context,CONTEXT_K,CONTEXT_BUDGET
from operator_runtime.knowledge_retrieval import execute_knowledge
from evaluations.query_understanding_benchmark import ROOT,load_development,verify,sha
from evaluations.knowledge_retrieval_replay import coverage

def words(t):return re.findall(r"[a-z0-9]+",t.casefold())

def headings(text):
    return [words(m) for m in re.findall(r"^\s*\\?#{1,6}\s+(.+)$",text,re.M)]

def heading_scores(question,headers):
    q=set(words(question))
    stop={"what","which","when","how","who","is","are","a","an","the","of","to","for","and","in","according","should","does","be","finops","cost"}
    q-=stop
    df=Counter(w for hs in headers for w in set(w for h in hs for w in h))
    n=len(headers);scores=[]
    for hs in headers:
        best=0.0
        for h in hs:
            terms=set(h)-stop
            if not terms:continue
            overlap=terms&q
            score=sum(math.log(1+n/(1+df[w])) for w in overlap)/math.sqrt(len(terms))
            if overlap==terms and len(terms)>1:score+=1.0
            best=max(best,score)
        scores.append(best)
    return np.array(scores)

class ExpandedRetriever:
    def __init__(self,base,mode):
        from rank_bm25 import BM25Okapi
        self.base=base;self.mode=mode;self.chunks=base.chunks
        self.bm=BM25Okapi([words(c["text"]) for c in self.chunks])
        self.headers=[headings(c["text"]) for c in self.chunks]
    def count(self,t):return self.base.count(t)
    def retrieve(self,q):
        if self.mode not in ("expanded","heading_boost"):raise ValueError("unknown mode")
        vec=np.asarray(self.base.embedding.encode(q,normalize_embeddings=True),dtype=np.float32)
        sem=self.base.matrix@vec;lex=self.bm.get_scores(words(q));hs=heading_scores(q,self.headers)
        a=np.argsort(sem)[-10:][::-1].tolist();b=np.argsort(lex)[-10:][::-1].tolist()
        h=[int(i) for i in np.argsort(hs)[-6:][::-1] if hs[i]>0]
        # Candidate pool identical between expanded and heading boost.
        ids=list(dict.fromkeys(a+b+h))
        raw=np.asarray(self.base.reranker.predict([(q,self.chunks[i]["text"]) for i in ids])).reshape(-1)
        if len(raw)!=len(ids) or not np.isfinite(raw).all():raise ValueError("invalid reranking")
        boost=hs/(max(hs) or 1.0)*2.0 if self.mode=="heading_boost" else np.zeros(len(hs))
        ranked=sorted(zip(ids,raw),key=lambda p:-(float(p[1])+float(boost[p[0]])))
        # Preserve the original hard cap; skip an oversized candidate rather than dropping all later ones.
        top=[]
        for i,s in ranked:
            r={**self.chunks[i],"index":i,"semantic_score":float(sem[i]),"bm25_score":float(lex[i]),"rerank_score":float(s),"heading_bonus":float(boost[i])}
            if len(top)<CONTEXT_K and self.count(format_context(top+[r]))<=CONTEXT_BUDGET:top.append(r)
            if len(top)==CONTEXT_K:break
        ctx=format_context(top)
        return {"query":q,"bm25":b,"semantic":a,"heading":h,"reranked":[i for i,_ in ranked],"top_results":top,"context":ctx,"context_tokens":self.count(ctx)}

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("--input",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():p.error("output exists")
    d=json.loads(a.input.read_bytes());dev=load_development(ROOT/"evaluations/geo2_benchmark/development.json");verify(dev)
    lookup={c["case_id"]:c for c in dev}
    if d.get("mode")!="fresh_e2e_development" or d.get("status")!="complete" or d.get("split")!="development" or len(d["cases"])!=80 or {r["case_id"] for r in d["cases"]}!=set(lookup):raise ValueError("development report required")
    rows=[r for r in d["cases"] if r.get("trace",{}).get("knowledge",{}).get("status")=="retrieved" and "retrieval_coverage" in r]
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    from evaluations.retrieval_experiment import load_retrieval_engines
    enc,rerank=load_retrieval_engines();base=Retriever(enc,rerank)
    configs={"baseline":base,"expanded":ExpandedRetriever(base,"expanded"),"heading_boost":ExpandedRetriever(base,"heading_boost")}
    out=[]
    for r in rows:
        cid=r["case_id"];c=lookup[cid]
        if r["question"]!=c["question"]:raise ValueError("question mismatch")
        record={"case_id":cid,"configurations":{}}
        for name,retriever in configs.items():
            start=perf_counter();result=execute_knowledge(r["trace"]["gate"],retriever)
            elapsed=(perf_counter()-start)*1000
            cov=coverage(c["expected_passages"],result["top_results"])
            record["configurations"][name]={"coverage":cov,"tokens":result["context_tokens"],"latency_ms":round(elapsed,2),"retrieved":result["top_results"]}
        out.append(record)
        print(cid,{k:v["coverage"]["recall"] for k,v in record["configurations"].items()},flush=True)
    stats={}
    for name in configs:
        v=[r["configurations"][name] for r in out]
        stats[name]={"cases":len(v),"matched":sum(x["coverage"]["matched"] for x in v),"expected":sum(x["coverage"]["expected"] for x in v),
                     "fully_covered":sum(x["coverage"]["recall"]==1 for x in v),"mean_recall":sum(x["coverage"]["recall"] for x in v)/len(v),
                     "total_context_tokens":sum(x["tokens"] for x in v),"mean_latency_ms":sum(x["latency_ms"] for x in v)/len(v)}
    report={"mode":"development_retrieval_ablation","input_sha256":sha(a.input),"summary":stats,"cases":out,
            "limitations":"Conditional on earlier approved plans. Fixed corpus and context cap. Expanded/heading variants tested only; no production changes or knowledge of held-out. No API requests."}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(stats))
if __name__=="__main__":main()
