"""Single-question FinOps orchestrator, with injectable model ports and executors."""
from time import perf_counter
from operator_runtime.query_catalog import normalize_selection
from operator_runtime.query_understanding import Understanding
from operator_runtime.query_understanding_v6 import assumption_issues
from operator_runtime.query_understanding_cascade import approved
from operator_runtime.query_understanding_v4 import capabilities

from operator_runtime.knowledge_retrieval import execute_knowledge
from operator_runtime.response_gate_v2 import respond_v2
from operator_runtime.response_gate import SAFE

class FinOpsOperatorV3:
    def __init__(self,*,catalog,engine,retriever,understanding_runner,response_ports):
        self.catalog=catalog;self.engine=engine;self.retriever=retriever
        self.understanding_runner=understanding_runner;self.response_ports=response_ports

    def run(self,question,selection):
        trace={};timings={};calls={};start=perf_counter()
        stage="query_understanding"
        def done():
            trace["stage_latency_ms"]=timings
            trace["model_calls"]=calls
            trace["latency_ms"]=round((perf_counter()-start)*1000,3)
            return trace
        def blocked(reason):
            trace["result"]={"status":"blocked","answer":SAFE,"behavior":None,"block_stage":stage,"reason":reason}
            return done()
        def track_ports(g,j,prefix):
            calls[prefix+"_generator"]=g.audit
            calls[prefix+"_judge"]=j.audit
        try:
            t=perf_counter()
            period=normalize_selection(selection)
            cap,_=self.catalog.for_period(period)
            context=capabilities(self.catalog,period)
            outcome=self.understanding_runner(question,period,cap,context)
            calls.update({"qu_"+k:v for k,v in outcome["model_calls"].items()})
            gate=outcome["gate"]
            trace["cascade_selected"]=outcome["selected"]
            trace["cascade_gates"]=outcome["cascade_gates"]
            trace["gate"]=gate
            trace["local_reviews"]=gate.get("local_reviews",[])
            timings[stage]=round((perf_counter()-t)*1000,3)
            if not approved(gate):return blocked("query understanding rejected")
            plan=Understanding.model_validate(gate["plan"])
            if plan.behavior!=gate.get("behavior") or gate.get("executable") is not (plan.behavior=="answer"):
                return blocked("inconsistent intent gate")
            if cap.errors(plan,period) or assumption_issues(question,plan,cap,context):
                return blocked("local intent check rejected")
            analytical=None;knowledge=None
            if plan.analytical_tasks:
                stage="analytical_execution";t=perf_counter()
                analytical=self.engine.execute_validated(gate,period)
                trace["analytical"]=analytical;timings[stage]=round((perf_counter()-t)*1000,3)
                if analytical.get("status")!="analytical_complete":return blocked("analytical execution incomplete")
            if plan.knowledge_questions:
                stage="knowledge_retrieval";t=perf_counter()
                knowledge=execute_knowledge(gate,self.retriever)
                trace["knowledge"]=knowledge;timings[stage]=round((perf_counter()-t)*1000,3)
                if knowledge.get("status")!="retrieved":return blocked("documentary evidence unavailable")
            stage="response_gate";t=perf_counter()
            g,j=self.response_ports();track_ports(g,j,"response")
            result=respond_v2(question,gate,analytical,knowledge,generator=g,judge=j)
            trace["result"]=result;timings[stage]=round((perf_counter()-t)*1000,3)
            if result["status"]!="released":result["block_stage"]=stage
            return done()
        except Exception as exc:
            trace["error_type"]=type(exc).__name__
            return blocked("stage execution error")
