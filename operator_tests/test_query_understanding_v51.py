import json
import unittest
from unittest.mock import Mock,patch
from operator_runtime.query_understanding_v51 import normalize_v51,budget_assumption_issues,make_ports_v51
from test_query_understanding_v5 import wire,TASK

class V51Tests(unittest.TestCase):
    def test_analytical_recovered(self):
        q="Report product cost. Report internal cost."
        raw=wire("analytical",ids=[1,2])
        result,n=normalize_v51(json.dumps(raw),q)
        self.assertEqual(json.loads(result)["knowledge_questions"],[])
        self.assertTrue(n[0]["requires_semantic_review"])
    def test_general_ids(self):
        q="What is governance, and which rights apply?"
        r,n=normalize_v51(json.dumps(wire("general",ids=[1,2])),q)
        self.assertEqual(json.loads(r)["knowledge_questions"],[q]);self.assertTrue(n)
    def test_general_quote(self):
        q="What is governance?"
        r,n=normalize_v51(json.dumps(wire("general",quotes=[q])),q)
        self.assertEqual(json.loads(r)["knowledge_questions"],[q]);self.assertTrue(n)
    def test_invalid_ids_rejected(self):
        with self.assertRaises(ValueError):normalize_v51(json.dumps(wire("general",ids=[99])),"What is governance?")
    def test_invalid_quote_rejected(self):
        with self.assertRaises(ValueError):normalize_v51(json.dumps(wire("general",quotes=["fabricated"])),"What is governance?")
    def test_hybrid_not_weakened(self):
        q="Calculate spend. What is policy?"
        with self.assertRaises(ValueError):normalize_v51(json.dumps(wire("hybrid",quotes=[q])),q)
    def test_nonanswer_not_weakened(self):
        d=wire("general",ids=[1]);d.update(behavior="clarify",route=None,user_message="Which scope?")
        with self.assertRaises(ValueError):normalize_v51(json.dumps(d),"What is the cost? Which scope?")
    def budget_plan(self):
        d=wire("analytical")
        d["analytical_tasks"]=[{**TASK,"metrics":["variance_usd","variance_pct"],"budget_source":"daily"}]
        return json.loads(normalize_v51(json.dumps(d),"Product cost versus budget?")[0])
    def test_ambiguous_budget_veto(self):
        self.assertEqual(len(budget_assumption_issues("How large was the difference between costs and expectations in Week 9?",self.budget_plan())),2)
    def test_explicit_allowed(self):
        self.assertEqual(budget_assumption_issues("Give products actual cost variance versus budget in Week 3.",self.budget_plan()),[])
    def test_wrong_scope(self):
        self.assertTrue(budget_assumption_issues("Give internal variance versus budget.",self.budget_plan()))
    def test_guard_no_api(self):
        g=Mock();j=Mock();g.audit=[];j.audit=[]
        with patch("operator_runtime.query_understanding_v51.make_port_v5",side_effect=[g,j]):
            _,judge=make_ports_v51(None,"gen","judge",{})
            result=json.loads(judge("system",json.dumps({"question":"How large was the difference from expectations?", "candidate":self.budget_plan()})))
            self.assertEqual(result["verdict"],"revise");j.assert_not_called()
    def test_recovered_port_requires_review(self):
        d=wire("general",quotes=["What is governance?"])
        g=Mock(side_effect=ValueError("inactive selectors"));g.audit=[{"wire_output":d,"status":"error"}]
        j=Mock(return_value='{"verdict":"pass","issues":[]}');j.audit=[]
        with patch("operator_runtime.query_understanding_v51.make_port_v5",side_effect=[g,j]):
            gen,judge=make_ports_v51(None,"gen","judge",{})
            plan=json.loads(gen("system",json.dumps({"question":"What is governance?"})))
            self.assertEqual(g.audit[-1]["status"],"normalized_requires_review")
            judge("system",json.dumps({"question":"What is governance?","candidate":plan}))
            self.assertIn("transport_normalization",json.loads(j.call_args.args[1]))
if __name__=="__main__":unittest.main()
