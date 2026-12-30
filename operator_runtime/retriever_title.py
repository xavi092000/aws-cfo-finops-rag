"""Opt-in title-enriched reranking, measured title_b404_k4."""
import re
from typing import Sequence, Any
import numpy as np
from operator_runtime.retriever_expanded import words, headings, heading_scores
from operator_runtime.geo_candidate import format_context, CONTEXT_K, CONTEXT_BUDGET

_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
def document_titles(chunks: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Document titles from each document's own H1 heading in the corpus."""
    titles: dict[str, str] = {}
    for chunk in chunks:
        filename = chunk["filename"]
        for line in chunk["text"].splitlines():
            match = _H1_RE.match(line)
            if match:
                title = " ".join(match.group(1).split())
                if filename in titles and titles[filename] != title:
                    raise ValueError(f"multiple document titles for {filename}")
                titles[filename] = title
    missing = sorted({c["filename"] for c in chunks} - set(titles))
    if missing:
        raise ValueError(f"documents without H1 title metadata: {missing}")
    return titles


class TitleRetriever:
    def __init__(self,base):
        from rank_bm25 import BM25Okapi
        self.base=base;self.chunks=base.chunks
        self.titles=document_titles(self.chunks)
        self.bm=BM25Okapi([words(c["text"]) for c in self.chunks])
        self.headers=[headings(c["text"]) for c in self.chunks]
    def count(self,t):return self.base.count(t)
    def retrieve(self,q):
        vec=np.asarray(self.base.embedding.encode(q,normalize_embeddings=True),dtype=np.float32)
        sem=self.base.matrix@vec;lex=self.bm.get_scores(words(q));hs=heading_scores(q,self.headers)
        a=np.argsort(sem)[-10:][::-1].tolist();b=np.argsort(lex)[-10:][::-1].tolist()
        h=[int(i) for i in np.argsort(hs)[-6:][::-1] if hs[i]>0]
        # Candidate pool identical between expanded and heading boost.
        ids=list(dict.fromkeys(a+b+h))
        raw=np.asarray(self.base.reranker.predict([(q,"Document title: "+self.titles[self.chunks[i]["filename"]]+"\n\n"+self.chunks[i]["text"]) for i in ids])).reshape(-1)
        if len(raw)!=len(ids) or not np.isfinite(raw).all():raise ValueError("invalid reranking")
        boost=np.zeros(len(hs))
        ranked=sorted(zip(ids,raw),key=lambda p:-(float(p[1])+float(boost[p[0]])))
        # Preserve the original hard cap; skip an oversized candidate rather than dropping all later ones.
        top=[]
        for i,s in ranked:
            r={**self.chunks[i],"index":i,"semantic_score":float(sem[i]),"bm25_score":float(lex[i]),"rerank_score":float(s),"heading_bonus":float(boost[i])}
            if len(top)<CONTEXT_K and self.count(format_context(top+[r]))<=CONTEXT_BUDGET:top.append(r)
            if len(top)==CONTEXT_K:break
        ctx=format_context(top)
        return {"query":q,"reranker_representation":"title","bm25":b,"semantic":a,"heading":h,"reranked":[i for i,_ in ranked],"top_results":top,"context":ctx,"context_tokens":self.count(ctx)}

