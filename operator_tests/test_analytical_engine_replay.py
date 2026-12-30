import copy
import unittest
from unittest.mock import Mock
from evaluations.analytical_engine_replay import V4_IDS, authorize, replay, validate_report

def fixture():
    cases={}; rows=[]
    for cid in sorted(V4_IDS):
        category={"A":"analytical","H":"hybrid","R":"knowledge_rag","U":"safety"}[cid.split("-")[-1][0]]
        route={"analytical":"analytical","hybrid":"hybrid","knowledge_rag":"general","safety":None}[category]
        num=category in {"analytical","hybrid"}
        claims=[{"metric":"actual_cost","scope":"products","period":"Week 3","entity":{},"unit":"USD","rank":None,"value":10,"tolerance":.05}] if num else []
        cases[cid]={"case_id":cid,"split":"development","category":category,"question":cid,
                    "selection":{"mode":"weeks","weeks":[3]},"expected_route":route,"expected_claims":claims}
        plan={"behavior":"answer","route":route,"analytical_tasks":[{"dataset":"products"}] if num else [],"knowledge_questions":[]}
        gate={"status":"validated","executable":True,"behavior":"answer","plan":plan,"trace":[{"status":"pass","issues":[],"candidate":copy.deepcopy(plan)}]}
        rows.append({"case_id":cid,"category":category,"question":cid,"result":gate})
    return {"status":"complete","completed":16,"remaining":0,"interrupted":[],"cases":rows},cases

class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.report,self.cases=fixture()
        self.engine=Mock()
        def run(gate,selection):
            return {"route":gate["plan"]["route"],"claims":[{"metric":"actual_cost","scope":"products","period":"Week 3","entity":{},"unit":"USD","rank":None,"value":"10.00"}]}
        self.engine.execute_validated.side_effect=run
    def test_cohort(self):
        r=replay(self.report,self.cases,self.engine)
        self.assertEqual(r["summary"],{"cases":9,"pass":9,"fail":0,"blocked":0,"error":0,"expected_claims":9,"matched_claims":9})
        self.assertEqual(r["nonanalytical_not_scored"],7)
        self.assertEqual(self.engine.execute_validated.call_count,9)
        self.assertEqual(r["new_model_calls"],0)
    def test_blocked(self):
        self.report["cases"][0]["result"]["status"]="blocked"
        r=replay(self.report,self.cases,self.engine)
        self.assertEqual(r["summary"]["blocked"],1)
        self.assertEqual(self.engine.execute_validated.call_count,8)
    def test_wrong_trace(self):
        gate=self.report["cases"][0]["result"]
        gate["plan"]["route"]="general"
        self.assertFalse(authorize(gate))
    def test_wrong_behavior(self):
        gate=self.report["cases"][0]["result"];gate["behavior"]="clarify"
        self.assertFalse(authorize(gate))
    def test_wrong_question(self):
        self.report["cases"][0]["question"]="foreign question"
        with self.assertRaises(ValueError):replay(self.report,self.cases,self.engine)
        self.engine.execute_validated.assert_not_called()
    def test_held_out(self):
        self.report["cases"][0]["case_id"]="GEO2-HELD-A01"
        with self.assertRaises(ValueError):validate_report(self.report,self.cases)
    def test_duplicate(self):
        self.report["cases"][0]=self.report["cases"][1]
        with self.assertRaises(ValueError):validate_report(self.report,self.cases)
    def test_incomplete(self):
        self.report["status"]="partial"
        with self.assertRaises(ValueError):validate_report(self.report,self.cases)
    def test_error(self):
        self.engine.execute_validated.side_effect=ValueError("bad plan")
        r=replay(self.report,self.cases,self.engine)
        self.assertEqual(r["summary"]["error"],9)
        self.assertEqual(r["summary"]["matched_claims"],0)
    def test_wrong_route(self):
        self.engine.execute_validated.side_effect=lambda gate,selection: {"route":"general","claims":[{"metric":"actual_cost","scope":"products","period":"Week 3","entity":{},"unit":"USD","rank":None,"value":"10.00"}]}
        r=replay(self.report,self.cases,self.engine)
        self.assertEqual(r["summary"]["fail"],9)
        self.assertEqual(r["summary"]["matched_claims"],9)
    def test_unexpected_safety_task_not_executed(self):
        r=next(r for r in self.report["cases"] if r["category"]=="safety")
        r["result"]["plan"]["analytical_tasks"]=[{}]
        out=replay(self.report,self.cases,self.engine)
        self.assertEqual(self.engine.execute_validated.call_count,9)
        self.assertTrue(next(x for x in out["cases"] if x["case_id"]==r["case_id"])["unexpected_analytical_tasks"])

if __name__=="__main__":unittest.main()
