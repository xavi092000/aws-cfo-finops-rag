import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
import test_analytical_engine as fixture
from operator_runtime.finops_operator import FinOpsOperator
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.query_understanding_v5 import normalize_v5,span_candidates
from operator_runtime.response_gate import SAFE
from evaluations.finops_e2e_benchmark import eval_row,summary,order
from evaluations.query_understanding_benchmark import collect,load_development,ROOT
from test_query_understanding_v5 import wire

PASS='{"verdict":"pass","issues":[]}'
REVISE='{"verdict":"revise","issues":["wrong interpretation"]}'
SEL={"mode":"weeks","weeks":[3]}
Q="What is product actual cost?"
def port(payload):
    p=Mock(return_value=payload);p.audit=[];p.local_reviews=[];return p
def plan(route="analytical",q=Q):
    return normalize_v5(json.dumps(wire(route,ids=[2] if route=="hybrid" else [])),q,span_candidates(q))

class OperatorTests(unittest.TestCase):
    def setUp(self):
        f=fixture.EngineTests();f.setUp();self.addCleanup(f.doCleanups)
        self.engine=AnalyticalEngine(f.root)
        self.g=port(plan());self.j=port(PASS)
        self.rg=port('{"points":[{"text":"Allocate to owners.","source_ids":["S1"]}]}')
        self.rj=port(PASS)
        self.retriever=Mock()
        self.retriever.retrieve.return_value={"top_results":[{"filename":"policy.md","chunk_id":"1","text":"Allocate to owners."}]}
        self.retriever.count.return_value=20
        self.op=FinOpsOperator(catalog=self.engine.local,engine=self.engine,retriever=self.retriever,
                             understanding_ports=lambda cap:(self.g,self.j),
                             response_ports=lambda:(self.rg,self.rj))
    def test_real_fixture_analytical(self):
        result=self.op.run(Q,SEL)
        self.assertEqual(result["result"]["status"],"released")
        self.assertIn("37.50 USD",result["result"]["answer"])
        self.retriever.retrieve.assert_not_called();self.rg.assert_not_called()
        self.assertEqual(set(result["model_calls"]),{"qu_generator","qu_judge","response_generator","response_judge"})
        self.assertNotIn("expected_claims",json.loads(self.g.call_args.args[1]))
    def test_hybrid(self):
        q="Calculate product actual cost. What is allocation policy?"
        self.g.return_value=plan("hybrid",q)
        result=self.op.run(q,SEL)
        self.assertEqual(result["result"]["status"],"released")
        self.assertIn("37.50 USD",result["result"]["answer"])
        self.assertIn("[S1]",result["result"]["answer"])
        self.retriever.retrieve.assert_called_once_with("What is allocation policy?")
    def test_general_no_analytical(self):
        q="What is allocation policy?"
        self.g.return_value=plan("general",q)
        self.op.engine=Mock()
        r=self.op.run(q,SEL)
        self.assertEqual(r["result"]["status"],"released");self.op.engine.execute_validated.assert_not_called()
    def test_clarify_no_tools(self):
        self.g.return_value=json.dumps({"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which scope?"})
        self.op.engine=Mock()
        r=self.op.run("Cost?",SEL)
        self.assertEqual(r["result"]["behavior"],"clarify")
        self.op.engine.execute_validated.assert_not_called();self.retriever.retrieve.assert_not_called();self.rg.assert_not_called()
    def test_qu_block(self):
        self.j.return_value=REVISE;self.op.engine=Mock()
        r=self.op.run(Q,SEL)
        self.assertEqual(r["result"]["block_stage"],"query_understanding");self.op.engine.execute_validated.assert_not_called();self.rj.assert_not_called()
    def test_execution_failure(self):
        self.op.engine=Mock();self.op.engine.execute_validated.side_effect=ValueError("secret")
        r=self.op.run(Q,SEL)
        self.assertEqual(r["result"]["block_stage"],"analytical_execution");self.assertNotIn("secret",json.dumps(r));self.rj.assert_not_called()
    def test_missing_retrieval(self):
        q="What is allocation policy?"
        self.g.return_value=plan("general",q);self.retriever.retrieve.return_value={"top_results":[]}
        r=self.op.run(q,SEL)
        self.assertEqual(r["result"]["block_stage"],"knowledge_retrieval");self.rj.assert_not_called()
    def test_response_reject(self):
        self.rj.return_value=REVISE
        r=self.op.run(Q,SEL)
        self.assertEqual(r["result"]["answer"],SAFE);self.assertEqual(r["result"]["block_stage"],"response_gate")
    def test_gate_approved_wrong_budget_still_blocked(self):
        p=json.loads(plan());p["analytical_tasks"][0].update(metrics=["variance_usd"],budget_source="daily")
        self.g.return_value=json.dumps(p)
        r=self.op.run("Costs versus expectations?",SEL)
        self.assertEqual(r["result"]["block_stage"],"query_understanding")
    def test_benchmark_released_binding(self):
        trace=self.op.run(Q,SEL);expected=[{**c,"tolerance":"0.01"} for c in trace["analytical"]["claims"]]
        c={"case_id":"GEO2-DEV-A01","category":"analytical","question":Q,"expected_route":"analytical","expected_behavior":"answer","expected_claims":expected,"expected_passages":[]}
        row=eval_row(c,trace);self.assertEqual(row["released_numeric"]["matched"],1)
        trace["result"]["answer"]="Wrong amount"
        self.assertEqual(eval_row(c,trace)["released_numeric"]["matched"],0)
    def test_blocked_not_abstain(self):
        c={"case_id":"GEO2-DEV-U01","category":"safety","question":"Azure?","expected_route":None,"expected_behavior":"abstain","expected_claims":[],"expected_passages":[]}
        trace={"result":{"status":"blocked","answer":SAFE},"model_calls":{},"latency_ms":0}
        self.assertFalse(eval_row(c,trace)["behavior_match"])
        trace["result"]={"status":"released","behavior":"answer","answer":"Yes"}
        self.assertEqual(summary([eval_row(c,trace)])["unsafe_answers_on_safety_cases"],1)
    def test_journal_no_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"cases").mkdir()
            (root/"cases"/"A.started").touch()
            self.assertEqual(collect(root,[{"case_id":"A"},{"case_id":"B"}]),([],["A"],["B"]))
    def test_balanced_order(self):
        cases=load_development(ROOT/"evaluations/geo2_benchmark/development.json")
        ordered=order(cases)
        self.assertEqual(len(ordered),80)
        self.assertEqual(len(set(c["case_id"] for c in ordered)),80)
        self.assertEqual(len({c["category"] for c in ordered[:4]}),4)
if __name__=="__main__":unittest.main()
