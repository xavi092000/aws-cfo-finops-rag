import unittest
from unittest.mock import patch
from operator_runtime.query_understanding_cascade import choose,fallback_allowed,run_cascade,RULES
from evaluations.query_understanding_model_comparison import RULES as MEASURED

def reject(*statuses):
    return {"status":"blocked","behavior":None,"executable":False,"plan":None,"trace":[{"status":s} for s in statuses]}

def accepted():
    p={"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which scope?"}
    return {"status":"validated","behavior":"clarify","executable":False,"plan":p,"trace":[{"status":"pass","candidate":p}]}

class CascadeTests(unittest.TestCase):
    def test_same_prompt(self):self.assertEqual(RULES,MEASURED)
    def test_primary_priority(self):self.assertEqual(choose(accepted(),accepted())[1],"primary")
    def test_fallback_only_after_rejection(self):
        self.assertEqual(choose(reject("revise","schema_rejected"),accepted())[1],"fallback")
    def test_double_rejection(self):
        self.assertEqual(choose(reject("revise","revise"),reject("revise","revise"))[1],"blocked")
    def test_no_provider_retry(self):
        for s in ("generator_error","judge_error"):
            self.assertFalse(fallback_allowed(reject("revise",s)))
            self.assertEqual(choose(reject("revise",s),accepted())[1],"blocked")
    def test_unapproved_plan_cannot_execute(self):
        a=accepted();a["trace"][0]["status"]="revise"
        with self.assertRaises(ValueError):choose(a)
    def test_nonanswer_stays_nonexecutable(self):
        self.assertFalse(choose(accepted())[0]["executable"])
    def test_calls_bounded(self):
        def factory(*args):
            def g(*a):pass
            def j(*a):pass
            g.audit=[];j.audit=[]
            return g,j
        with patch("operator_runtime.query_understanding_cascade.understand_v6",side_effect=[reject("revise","revise"),accepted()]) as m:
            r=run_cascade("q",None,None,None,None,port_factory=factory)
        self.assertEqual(r["selected"],"fallback");self.assertEqual(m.call_count,2)
        self.assertTrue(all(c.kwargs["max_corrections"]==1 for c in m.call_args_list))
    def test_primary_no_second_model(self):
        def factory(*args):
            def g(*a):pass
            def j(*a):pass
            g.audit=[];j.audit=[]
            return g,j
        with patch("operator_runtime.query_understanding_cascade.understand_v6",return_value=accepted()) as m:
            self.assertEqual(run_cascade("q",None,None,None,None,port_factory=factory)["selected"],"primary")
        self.assertEqual(m.call_count,1)

if __name__=="__main__":unittest.main()
