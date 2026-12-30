import copy
import unittest
from types import SimpleNamespace
from test_query_understanding import PLAN, PASS, PERIOD, CAT, Port
from operator_runtime.query_understanding import understand
from evaluations.query_understanding_pilot import port

class V2Tests(unittest.TestCase):
    def run_stage(self,g,j):
        return understand("Evaluate intent",PERIOD,CAT,g,j)
    def test_general(self):
        r=self.run_stage(Port({"behavior":"answer","route":"general","knowledge_questions":["What is the policy?"]}),Port(PASS))
        self.assertTrue(r["executable"])
    def test_schema_feedback_specific(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["limit"]="three"
        g=Port(bad,PLAN);r=self.run_stage(g,Port(PASS))
        self.assertIn("analytical_tasks.0.limit: int_type",r["trace"][0]["issues"])
        self.assertEqual(g.calls[1]["feedback"],r["trace"][0]["issues"])
        self.assertTrue(r["executable"])
    def test_root_invalid_shape(self):
        bad={"behavior":"clarify","route":"analytical","user_message":"Which scope?"}
        g=Port(bad,{"behavior":"clarify","route":None,"user_message":"Which scope?"})
        r=self.run_stage(g,Port(PASS))
        self.assertEqual(r["behavior"],"clarify");self.assertFalse(r["executable"])
        self.assertEqual(r["trace"][0]["issues"],["<root>: value_error (non-answer requires message and no executable tasks)"])
    def test_catalog_reject_keeps_candidate(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["filters"]={"product":"Nonexistent"}
        r=self.run_stage(Port(bad,bad),Port())
        self.assertEqual(r["trace"][0]["candidate"]["analytical_tasks"][0]["filters"],{"product":"Nonexistent"})
        self.assertIsNone(r["plan"])
    def test_json_mode_telemetry(self):
        calls=[]
        def create(**kw):
            calls.append(kw)
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content="{}"))],
                usage=SimpleNamespace(prompt_tokens=10,completion_tokens=8,total_tokens=18))
        p=port(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),"test",json_mode=True)
        self.assertEqual(p("JSON","{}"),"{}")
        self.assertEqual(calls[0]["response_format"],{"type":"json_object"})
        self.assertEqual(p.audit[0]["total_tokens"],18)
    def test_truncation_block(self):
        def create(**kw):
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="length",message=SimpleNamespace(content="{}"))])
        p=port(SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),"test")
        with self.assertRaises(ValueError): p("JSON","{}")
        self.assertEqual(p.audit[0]["finish_reason"],"length")
        self.assertEqual(p.audit[0]["status"],"error")
    def test_input_not_in_schema_errors(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["limit"]="PRIVATE_TEST_VALUE"
        r=self.run_stage(Port(bad,bad),Port())
        self.assertNotIn("PRIVATE_TEST_VALUE",str(r))
if __name__=="__main__": unittest.main()
