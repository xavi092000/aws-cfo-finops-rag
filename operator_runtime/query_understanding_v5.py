"""V5 wire adapter: original knowledge spans in the existing QU generator/judge calls."""
import json
from time import perf_counter
from operator_runtime.query_understanding import Understanding
from operator_runtime.query_understanding_v4 import (specialized_schema,normalize_specialized,GEN_RULES,JUDGE_RULES)
from operator_runtime.knowledge_span_v2 import candidates
from operator_runtime.knowledge_span_extraction import checked_spans

SPAN_RULES="""
V5 overrides any previous instruction to paraphrase standalone knowledge questions.
On the wire, replace knowledge_questions with knowledge_span_ids and knowledge_verbatim_spans.
For purely general answer: leave BOTH arrays empty; the runtime uses the full original question.
For analytical answer or non-answer: leave BOTH empty.
For hybrid answer: select candidate IDs identifying all original documentary tasks, preserving qualifiers.
Do not select independent numerical tasks; analytical_tasks already handle those.
Use knowledge_verbatim_spans instead of IDs ONLY if no candidate combination captures the intended documentary content. Each must be an exact contiguous quotation from the original, in order, with no invented words.
Do not use both arrays. Never copy the entire mixed hybrid question as a documentary span.
"""
SPAN_JUDGE="""
V5: candidate knowledge_questions are exact original excerpts; they need not be rewritten as standalone questions.
Judge the overall plan using BOTH analytical_tasks and documentary excerpts. An excerpt MUST omit independent numeric tasks, which belong to analytical_tasks. Do not reject an excerpt for not including already represented computations. Preserve original policy references and every documentary facet; reject missing necessary context or extraneous numeric tasks. For general answer the original question in full is correct.
"""

def span_candidates(question):
    base=candidates(question)
    # Add contiguous combinations to preserve coordinated documentary clauses.
    # Do not make a full hybrid question eligible.
    out=[dict(x) for x in base]
    for i,a in enumerate(base):
        for b in base[i+1:]:
            start=question.index(a["text"]);end=question.index(b["text"])+len(b["text"])
            s=question[start:end]
            if s==question or len(s)>1000 or question.count(s)!=1 or any(c["text"]==s for c in out):continue
            if len(out)>=24:return out
            out.append({"id":len(out)+1,"text":s})
    return out

def schema_v5():
    schema=specialized_schema()
    props=schema["properties"];props.pop("knowledge_questions")
    props["knowledge_span_ids"]={"type":"array","items":{"type":"integer"}}
    props["knowledge_verbatim_spans"]={"type":"array","items":{"type":"string"}}
    schema["required"]=list(props)
    return schema

def normalize_v5(raw,question,options):
    d=json.loads(raw)
    if not isinstance(d,dict) or set(d)!={"behavior","route","analytical_tasks","user_message","knowledge_span_ids","knowledge_verbatim_spans"}:
        raise ValueError("unexpected V5 wire fields")
    ids=d.pop("knowledge_span_ids");quotes=d.pop("knowledge_verbatim_spans")
    if not isinstance(ids,list) or not isinstance(quotes,list) or any(type(i) is not int for i in ids) or any(type(s) is not str for s in quotes):
        raise ValueError("invalid knowledge selector shape")
    if len(ids)>8 or len(quotes)>8 or len(set(ids))!=len(ids) or (ids and quotes):
        raise ValueError("invalid knowledge selectors")
    if d["behavior"]=="answer" and d["route"]=="general":
        if ids or quotes:raise ValueError("general must preserve full original")
        spans=[question]
    elif d["behavior"]=="answer" and d["route"]=="hybrid":
        lookup={x["id"]:x["text"] for x in options}
        if any(i not in lookup for i in ids):raise ValueError("unknown candidate")
        spans=[lookup[i] for i in ids] if ids else quotes
        if not spans or question in spans:raise ValueError("hybrid requires documentary subset")
    else:
        if ids or quotes:raise ValueError("non-knowledge route has selectors")
        spans=[]
    if spans:checked_spans(question,spans)
    d["knowledge_questions"]=spans
    result=normalize_specialized(json.dumps(d))
    Understanding.model_validate_json(result)
    return result

def make_port_v5(client,model,capability,*,generator):
    audit=[]
    def request(system,payload):
        row={"model":model,"strict_schema":generator};audit.append(row);t=perf_counter()
        try:
            data=json.loads(payload);q=data["question"];data["capabilities"]=capability
            options={}
            if generator:
                spans=span_candidates(q)
                data["knowledge_candidates"]=spans
                schema=schema_v5();data["schema"]=schema
                options={"response_format":{"type":"json_schema","json_schema":{"name":"finops_intent_v5","strict":True,"schema":schema}}}
                system+=GEN_RULES+SPAN_RULES
            else:system+=JUDGE_RULES+SPAN_JUDGE
            response=client.chat.completions.create(model=model,messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(data)}],
                max_completion_tokens=3000,**options)
            c=response.choices[0];row["finish_reason"]=getattr(c,"finish_reason",None)
            usage=getattr(response,"usage",None)
            for k in ("prompt_tokens","completion_tokens","total_tokens"):row[k]=getattr(usage,k,None)
            if row["finish_reason"]!="stop" or not c.message.content or getattr(c.message,"refusal",None):raise ValueError("incomplete or refused")
            if generator:
                row["wire_output"]=json.loads(c.message.content)
                result=normalize_v5(c.message.content,q,spans)
            else:result=c.message.content
            row["status"]="received";return result
        except Exception as e:
            row.update(status="error",error_type=type(e).__name__);raise
        finally:row["latency_ms"]=round((perf_counter()-t)*1000,3)
    request.audit=audit
    return request
