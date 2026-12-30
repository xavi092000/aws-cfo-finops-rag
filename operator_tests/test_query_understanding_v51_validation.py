import json
import unittest
from unittest.mock import Mock
from operator_runtime.query_understanding import Catalog
from evaluations.query_understanding_v51_validation import review_saved,regenerate,evaluate,summary
from operator_runtime.query_understanding_v5 import normalize_v5,span_candidates
from test_query_understanding_v5 import wire

Q="What is the policy?"
SEL={"mode":"weeks","weeks":[3]}
C={"case_id":"GEO2-DEV-R02","question":Q,"selection":SEL,"category":"knowledge_rag","expected_behavior":"answer","expected_route":"general","expected_claims":[],"expected_passages":[]}
CAP=Catalog.model_validate({"products":{"dimensions":{},"budget_daily":False},"internal":{"dimensions":{},"budget_daily":False}})
PLAN=json.loads(normalize_v5(json.dumps(wire("general")),Q,span_candidates(Q)))
REC={"plan":PLAN,"normalization":[{"code":"inactive_selectors_canonicalized"}]}
PASS='{"verdict":"pass","issues":[]}'

class ValidationTests(unittest.TestCase):
    def test_saved_requires_fresh_judge(self):
        j=Mock(return_value=PASS);r=review_saved(C,REC,CAP,j)
        self.assertTrue(r["executable"]);j.assert_called_once()
        payload=json.loads(j.call_args.args[1])
        self.assertEqual(payload["candidate"],PLAN)
        self.assertIn("transport_normalization",payload)
        self.assertNotIn("expected_behavior",payload)
    def test_rejected_saved_plan_never_executes(self):
        j=Mock(return_value='{"verdict":"revise","issues":["missing request"]}')
        gate=review_saved(C,REC,CAP,j)
        e=Mock();r=Mock()
        self.assertEqual(evaluate(C,gate,e,r)["status"],"blocked")
        e.assert_not_called();r.assert_not_called();j.assert_called_once()
    def test_malformed_judge(self):
        self.assertEqual(review_saved(C,REC,CAP,Mock(return_value="broken"))["status"],"blocked")
    def test_guard_feedback(self):
        g=Mock(return_value=json.dumps({"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which dataset and comparator?"}))
        j=Mock(return_value=PASS)
        result=regenerate(C,{"issues":["Missing comparator"]},CAP,g,j)
        self.assertEqual(result["behavior"],"clarify")
        self.assertIn("Missing comparator",json.loads(g.call_args.args[1])["feedback"])
    def test_unexpected_answer_not_executed(self):
        gate=review_saved(C,REC,CAP,Mock(return_value=PASS));r=Mock()
        row=evaluate(C,gate,Mock(),r,clarification_only=True)
        self.assertEqual(row["status"],"unexpected_answer_not_executed");r.assert_not_called()
    def test_counts_only_new_calls(self):
        row={"status":"executed","behavior_match":True,"model_calls":{"generator":[{}],"judge":[{}]}}
        self.assertEqual(summary([{**row,"provenance":"reused_v5"},{**row,"provenance":"fresh"}])["new_model_calls"],2)
if __name__=="__main__":unittest.main()
