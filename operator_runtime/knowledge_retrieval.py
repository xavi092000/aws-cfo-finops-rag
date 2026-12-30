"""Knowledge branch of the validated-plan pipeline; reuse GEO candidate V2."""
from operator_runtime.geo_candidate import format_context, CONTEXT_BUDGET, CONTEXT_K
from operator_runtime.query_understanding import Understanding

def execute_knowledge(gate,retriever):
    if gate.get("status")!="validated" or gate.get("executable") is not True or gate.get("behavior")!="answer":
        raise ValueError("answer gate required")
    plan=Understanding.model_validate(gate["plan"])
    if plan.behavior!="answer" or not plan.knowledge_questions:
        raise ValueError("no authorized knowledge questions")
    queries=list(dict.fromkeys(plan.knowledge_questions))
    # Single question: preserve candidate output exactly. Multiple independent
    # questions: joint query + per-question retrieval with one shared context cap.
    search_queries=queries if len(queries)==1 else [" ".join(queries)]+queries
    traces=[retriever.retrieve(q) for q in search_queries]
    selected=[];seen=set()
    if len(traces)==1:
        selected=list(traces[0]["top_results"])
    else:
        # Round-robin ranks; joint query first, then individual questions.
        for rank in range(max(len(t["top_results"]) for t in traces)):
            for t in traces:
                if rank>=len(t["top_results"]):continue
                row=t["top_results"][rank]
                key=(row["filename"],str(row["chunk_id"]))
                if key in seen:continue
                seen.add(key)
                if len(selected)>=CONTEXT_K:break
                if retriever.count(format_context(selected+[row]))<=CONTEXT_BUDGET:
                    selected.append(row)
            if len(selected)>=CONTEXT_K:break
    context=format_context(selected); tokens=retriever.count(context)
    if len(selected)>CONTEXT_K or tokens>CONTEXT_BUDGET:
        raise ValueError("context limit exceeded")
    if not selected:
        return {"status":"insufficient_evidence","queries":queries,"search_queries":search_queries,
                "top_results":[],"context":"","context_tokens":0,"retrieval_traces":traces}
    return {"status":"retrieved","queries":queries,"search_queries":search_queries,
            "top_results":selected,"context":context,"context_tokens":tokens,"retrieval_traces":traces}
