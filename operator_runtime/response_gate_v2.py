"""Response gate V2: exact repair feedback, original evidence, rounding-aware review."""
import json
from pydantic import ValidationError
from operator_runtime.response_gate import prepare,render,Draft,SAFE,JUDGE,GEN,financial_lines
from operator_runtime.query_understanding import Review

GEN2=GEN+"""
Output one JSON object exactly as specified; each point is a one-line plain text
statement with separate source_ids. Never copy list numbering, headings, markdown
brackets or financial claims. Answer only the supplied approved documentary excerpts,
not the financial part of a hybrid question. No calculations. Preserve all requested
facets and cite the passage actually supporting each statement. If evidence is
insufficient, return {"points":[]} rather than inventing an answer.
"""
JUDGE2=JUDGE+"""
The Python executor calculates from unrounded data and rounds each displayed result
independently to two decimals. Never recompute changes, percentages, shares or
variance from the rounded display values; use trusted_claims as authoritative
numeric bindings. Check that each is represented exactly; do not accept missing,
changed or additional financial facts. Rank fields and the approved sort direction
encode ordering. Verify all documentary claims independently against cited text.
When a question requests a specific policy, glossary, definition or named practice,
do not substitute related generic guidance. If evidence cannot support all requested
facets, reject. For 'where stated' cadence, do not impose additional related
deadlines absent from the requested responsibilities. Clarification must ask only
materially missing choices; it must not propose changing the selection to acquire
data outside observed availability.
"""
KNOWN={"empty documentary answer":"No documentary points supplied; provide supported points or leave empty if evidence insufficient.",
       "invalid documentary point":"Each point must be one line of plain text, nonempty, without brackets; put citations in source_ids.",
       "unknown or duplicate citation":"Every point must use unique source IDs drawn from the supplied sources.",
       "numeric documentary token absent from cited text":"A numeric token is absent from the cited source. Do not include invented values, list numbers or financial facts in documentary prose."}

def respond_v2(question,gate,analytical=None,knowledge=None,*,generator,judge,max_corrections=1):
    if generator is judge or type(max_corrections) is not int or not 0<=max_corrections<=1:raise ValueError("invalid gate configuration")
    trace=[]
    try:plan,claims,sources=prepare(gate,analytical,knowledge)
    except Exception as exc:return {"status":"blocked","answer":SAFE,"trace":[{"status":"input_rejected","error_type":type(exc).__name__}]}
    base={"question":question,"approved_plan":plan.model_dump(mode="json"),"trusted_claims":claims,"sources":sources}
    feedback=[]
    for i in range(1+(max_corrections if sources else 0)):
        row={"attempt":i+1};trace.append(row)
        try:
            draft=None
            if sources:
                # Intentionally omit analytical values and full hybrid prose from generation.
                # Original documentary excerpts are already semantically approved.
                raw=generator(GEN2,json.dumps({"knowledge_questions":plan.knowledge_questions,"sources":sources,"feedback":feedback}))
                row["raw_documentary_output"]=raw[:24000]
                draft=Draft.model_validate_json(raw)
            candidate=render(plan,claims,sources,draft)
            if claims:
                lines=[]
                for t in plan.analytical_tasks:
                    if t.operation=="rank":
                        lines.append(f"Ranking: {t.limit} {t.group_by} entities, {t.dataset} scope, {'highest to lowest' if t.sort=='desc' else 'lowest to highest'} actual cost.")
                if any(t.operation in ("compare","share") or "variance_usd" in t.metrics or "variance_pct" in t.metrics for t in plan.analytical_tasks):
                    lines.append("Calculated from unrounded source data; displayed values are rounded independently.")
                candidate="\n".join(lines+[candidate])
                if not all(line in candidate.splitlines() for line in financial_lines(claims)):raise ValueError("financial rendering mismatch")
            row["candidate"]=candidate
        except ValidationError as exc:
            feedback=["Invalid documentary schema: "+"; ".join(".".join(map(str,e["loc"]))+": "+e["type"] for e in exc.errors(include_input=False,include_context=False,include_url=False)[:8])]
            row.update(status="draft_rejected",issues=feedback);continue
        except ValueError as exc:
            feedback=[KNOWN.get(str(exc),"Documentary draft invalid; use exact contract and source IDs.")]
            row.update(status="draft_rejected",issues=feedback);continue
        except Exception as exc:
            row.update(status="generator_error",error_type=type(exc).__name__);break
        try:review=Review.model_validate_json(judge(JUDGE2,json.dumps({**base,"candidate_response":candidate})))
        except Exception as exc:row.update(status="judge_error",error_type=type(exc).__name__);break
        row.update(status=review.verdict,issues=review.issues)
        if review.verdict=="pass":
            return {"status":"released","behavior":plan.behavior,"answer":candidate,"trace":trace,
                    "numerical_claims_rendered":len(claims),"sources_used":list(dict.fromkeys(s for p in draft.points for s in p.source_ids)) if draft else []}
        feedback=review.issues
    return {"status":"blocked","answer":SAFE,"trace":trace}
