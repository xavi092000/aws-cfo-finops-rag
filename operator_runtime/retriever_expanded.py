"""Expanded retrieval candidate, identical to measured development ablation. """
import math
import re
from collections import Counter
import numpy as np
from operator_runtime.geo_candidate import format_context,CONTEXT_K,CONTEXT_BUDGET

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

