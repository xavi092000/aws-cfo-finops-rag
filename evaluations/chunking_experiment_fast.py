"""E-015 alternatives, independent of prior E-014 source code changes."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from pathlib import Path

import numpy as np

from evaluations.retrieval_optimization import (
    ROOT, TARGETS, Params, SearchWorkspace, development_queries, read_json, sha, fuse, select_context,
)
from evaluations.query_decomposition_experiment import knowledge_query


def recursive_windows(text, size=800, overlap=100):
    if not 0 <= overlap < size:
        raise ValueError("invalid overlap")
    pieces = []
    start = 0
    while start < len(text):
        end = min(start+size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, start + max(size//2, overlap+1), end)
                if cut >= 0:
                    end = cut+len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end == len(text):
            break
        start = max(start+1, end-overlap)
    return pieces


def semantic_windows(text, embedder, size=800, percentile=75):
    # Exact substrings of the source; boundary whitespace may be stripped.
    boundaries = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", text)] + [len(text)]
    units = []
    for start,end in zip(boundaries,boundaries[1:]):
        segment=text[start:end]
        if segment.strip():
            if len(segment)>size:
                units.extend(recursive_windows(segment, size, 0))
            else:
                units.append(segment)
    # Oversized split may trim spaces; restore each original substring by
    # locating units in order, so combined groups never invent separators.
    spans=[];cursor=0
    for unit in units:
        s=text.find(unit,cursor)
        if s<0:
            raise ValueError("semantic unit is not a source substring")
        spans.append((s,s+len(unit)));cursor=s+len(unit)
    if not spans:return []
    vec=np.asarray(embedder.encode([text[s:e] for s,e in spans],normalize_embeddings=True))
    if len(spans)>1:
        dist=1.-np.sum(vec[:-1]*vec[1:],axis=1)
        threshold=float(np.percentile(dist,percentile))
    else:
        dist=[];threshold=float("inf")
    out=[];s=spans[0][0];e=spans[0][1]
    for i,(ns,ne) in enumerate(spans[1:]):
        if ne-s>size or (dist[i]>=threshold and dist[i]>0):
            out.append(text[s:e].strip());s=ns
        e=ne
    out.append(text[s:e].strip())
    return out


def chunk_documents(documents, split):
    result=[]
    for name,text in documents.items():
        for i,piece in enumerate(split(text),1):
            result.append({"filename":name,"chunk_id":str(i),"text":piece})
    return result


def parent_children(parents, size=300):
    children=[]; counts={}
    for pid,p in enumerate(parents):
        for piece in recursive_windows(p["text"],size,0):
            name=p["filename"];counts[name]=counts.get(name,0)+1
            children.append({"filename":name,"chunk_id":str(counts[name]),"text":piece,"parent_index":pid})
    return children


def parent_rank(children, rank):
    return list(dict.fromkeys(children[i]["parent_index"] for i in rank))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error("output exists")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    import tiktoken
    from evaluations import chunking_comparison as cc
    from evaluations.retrieval_experiment import load_retrieval_engines
    from evaluation_framework.evidence_coverage import EvidenceManifest, score_case_coverage
    ds=ROOT/"evaluations/golden_dataset_v1_1.json";mp=ROOT/"evaluations/evidence_manifest_development.json"
    manifest=EvidenceManifest.model_validate(read_json(mp))
    ref=read_json(ROOT/"evaluations/experiments/chunking_comparison/results.json")
    if manifest.dataset_sha256!=sha(ds) or ref["dataset_sha256"]!=sha(ds) or ref["manifest_sha256"]!=sha(mp):
        raise ValueError("reference hash mismatch")
    for d in ref["source_documents"]:
        if sha(ROOT/d["file"])!=d["sha256"]:raise ValueError("source hash mismatch")
    qs=development_queries(ds)
    cats={c["case_id"]:c["category"] for c in read_json(ds)["cases"]
          if c.get("split")=="development" and c["case_id"] in TARGETS}
    budgets={r["case_id"]:r["budget_tokens"] for r in ref["budget_recall"]
             if r["config"]=="A" and r["budget_k"]==4 and r["case_id"] in qs}
    sources=cc.load_source_texts()
    docs={Path(name).name:cc.clean_text(t) for name,t in sources.items()}
    for e in manifest.entries:
        if e.case_id in TARGETS and sources[e.source_file][e.char_start:e.char_end]!=e.required_text:
            raise ValueError("invalid evidence offsets")
    enc=tiktoken.get_encoding("cl100k_base")
    count=lambda s:len(enc.encode(s))
    emb,rer=load_retrieval_engines()
    emb.encode("warmup",normalize_embeddings=True);rer.predict([("warmup","warmup")])
    configs=cc.build_configs()
    for name in ("A","B","C"):
        if cc.chunk_list_sha256(configs[name])!=ref["configs"][name]["chunk_list_sha256"]:
            raise ValueError("E-014 configuration mismatch")
    configs["D"]=chunk_documents(docs,recursive_windows)
    configs["E"]=chunk_documents(docs,lambda t:semantic_windows(t,emb))
    configs["F"]=parent_children(configs["B"])
    params=Params()
    results={}
    for name,chunks in configs.items():
        delivery=configs["B"] if name=="F" else chunks
        coverage=cc.source_content_coverage(delivery,sources)
        max_tokens=max(len(emb.tokenizer(c["text"],truncation=False)["input_ids"]) for c in chunks)
        model_limit=int(emb.get_max_seq_length())
        if max_tokens>model_limit:raise ValueError(f"{name} exceeds embedding token limit: {max_tokens}")
        unique_queries={}
        mapping={}
        for cid,q in qs.items():
            d=knowledge_query(q,cats[cid])
            unique_queries[cid+":original"]=q
            mapping[(cid,"original")]=cid+":original"
            if d==q:mapping[(cid,"decomposed")]=cid+":original"
            else:
                unique_queries[cid+":decomposed"]=d
                mapping[(cid,"decomposed")]=cid+":decomposed"
        ws=SearchWorkspace(chunks,unique_queries,emb,rer,count,lambda *_:None)
        ranks={}
        stage_orders={}
        for key,q in unique_queries.items():
            lex=ws.lexical(q,params);sem=ws.semantic(key,params)
            candidates=fuse(sem,lex,"union")[:params.rerank_top_k]
            # Refuse truncation of candidate query/chunk pairs.
            max_pair=max(len(rer.tokenizer(q,chunks[i]["text"],truncation=False)["input_ids"]) for i in candidates)
            if max_pair>int(rer.max_seq_length):raise ValueError(f"{name} reranker pair exceeds limit")
            rank=ws.rerank(key,candidates)
            ranks[key]=rank
            stage_orders[key]={"bm25":lex,"semantic":sem,"reranked":rank}
        modes={}
        for mode in ("original","decomposed"):
            rows=[]
            for cid in qs:
                rank=ranks[mapping[(cid,mode)]]
                # F: select child prefix and expand unique parent chunks.
                # A–E: use direct retrieved chunks. Both use max four hits
                # and fixed per-case A/k4 context-token budget.
                if name=="F":
                    full_rank=parent_rank(chunks,rank[:4])
                else:full_rank=rank
                selected,tokens=select_context(delivery,full_rank,4,budgets[cid],count)
                evidence=score_case_coverage(case_id=cid,k=max(1,len(selected)),
                    ranked_chunks=[{"filename":delivery[i]["filename"],"text":cc.score_view(delivery[i])} for i in selected],
                    entries=manifest.entries,source_texts=sources)
                rows.append({"case_id":cid,"recall":evidence.coverage,"context_tokens":tokens,
                             "selected":selected,"unmatched_chunks":evidence.unmatched_chunks,
                             "retrieved_order":rank})
            modes[mode]={"recall":statistics.mean(r["recall"] for r in rows),
                         "tokens":sum(r["context_tokens"] for r in rows),"rows":rows}
        results[name]={"chunk_count":len(chunks),"delivery_count":len(delivery),
                       "chunk_hash":cc.chunk_list_sha256(chunks),"source_coverage":coverage["overall"],
                       "unlocated_chunks":coverage["unlocated_chunks"],
                       "max_embedding_tokens":max_tokens,"embedding_limit":model_limit,
                       "embedding_prepare_ms":ws.embedding_prepare_ms,
                       "stage_orders":stage_orders,"modes":modes}
        print(name,json.dumps({"chunks":len(chunks),"coverage":coverage["overall"]["coverage"],
                              "original":modes["original"]["recall"],"decomposed":modes["decomposed"]["recall"],
                              "tokens_decomposed":modes["decomposed"]["tokens"]}),flush=True)
    output={"kind":"E015_chunking_fast_development","dataset_sha256":sha(ds),"manifest_sha256":sha(mp),
            "params":{"D_size_chars":800,"D_overlap_chars":100,"E_size_chars":800,"E_percentile":75,
                      "F_child_chars":300,"F_parent":"B","retrieval":params.__dict__},
            "budgets":budgets,"configs":results,"corpora":configs,
            "limitations":["four development cases; partial evidence","not the OpenCode E015 design implementation",
                           "character-based sizes with explicit embedding and pair checks",
                           "F selects up to four child hits, expands unique parents before token cap",
                           "same fixed A/k4 token budgets and four-hit cap for all conditions",
                           "no generation, held-out evaluation, or end-to-end latency benchmark"]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:json.dump(output,f,indent=2,allow_nan=False)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
