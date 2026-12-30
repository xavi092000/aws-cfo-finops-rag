"""Replay saved query rankings; no embedding, reranker, LLM or AWS calls."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
from statistics import mean
from evaluations.retrieval_optimization import ROOT, TARGETS, fuse, read_json, select_context, sha


def rankings(original, decomposed):
    rrf = fuse(original, decomposed, "rrf", 60)
    alternate = list(dict.fromkeys(i for pair in itertools.zip_longest(original, decomposed)
                                   for i in pair if i is not None))
    anchored = list(dict.fromkeys(original[:1] + decomposed[:1] + rrf))
    return {"rrf": rrf, "alternate": alternate, "anchored_rrf": anchored}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("output exists")
    import tiktoken
    from evaluations import chunking_comparison as cc
    from evaluation_framework.evidence_coverage import EvidenceManifest, score_case_coverage
    a = read_json(args.input)
    if a["kind"] != "query_decomposition_development" or a["config"] != "C":
        raise ValueError("unexpected input")
    mp = ROOT / "evaluations/evidence_manifest_development.json"
    ds = ROOT / "evaluations/golden_dataset_v1_1.json"
    if sha(mp) != a["manifest_sha256"] or sha(ds) != a["dataset_sha256"]:
        raise ValueError("reference hash mismatch")
    manifest = EvidenceManifest.model_validate(read_json(mp))
    chunks = cc.build_config_c()
    if cc.chunk_list_sha256(chunks) != a["chunk_hash"]:
        raise ValueError("chunk hash mismatch")
    source_texts = cc.load_source_texts()
    for e in manifest.entries:
        if e.case_id in TARGETS and source_texts[e.source_file][e.char_start:e.char_end] != e.required_text:
            raise ValueError("evidence offset mismatch")
    enc = tiktoken.get_encoding("cl100k_base")
    original = {x["case_id"]:x for x in a["comparison"]["original"]["rows"]}
    decomposed = {x["case_id"]:x for x in a["comparison"]["decomposed"]["rows"]}
    if set(original) != set(TARGETS) or set(decomposed) != set(TARGETS):
        raise ValueError("unexpected case scope")
    result = {}
    for cid in TARGETS:
        x,y = original[cid],decomposed[cid]
        if x["budget_tokens"] != y["budget_tokens"]:
            raise ValueError("budget mismatch")
        for mode, rank in rankings(x["reranked"], y["reranked"]).items():
            selected,tokens = select_context(chunks,rank,4,x["budget_tokens"],lambda s:len(enc.encode(s)))
            score=score_case_coverage(case_id=cid,k=max(1,len(selected)),entries=manifest.entries,
                 ranked_chunks=[{"filename":chunks[i]["filename"],"text":cc.score_view(chunks[i])} for i in selected],
                 source_texts=source_texts)
            if score.unmatched_chunks or score.coverage is None:
                raise ValueError("unscoreable context")
            result.setdefault(mode,[]).append({"case_id":cid,"rank":rank,"selected":selected,
                 "tokens":tokens,"budget":x["budget_tokens"],"coverage":score.coverage})
    summary={k:{"recall":mean(r["coverage"] for r in rows),
                "tokens":sum(r["tokens"] for r in rows),"cases":{r["case_id"]:r["coverage"] for r in rows}}
             for k,rows in result.items()}
    output={"kind":"query_fusion_replay_development","input_sha256":sha(args.input),
            "chunk_hash":a["chunk_hash"],"context_cap":4,"summary":summary,"rows":result,
            "limitations":["partial labels on four development cases","replayed reranked lists only",
                           "no answer generation, timing or held-out evaluation"]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:json.dump(output,f,indent=2,allow_nan=False)
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
