import unittest
from unittest.mock import patch
from evaluations.query_understanding_model_comparison import IDS, TARGETS, CONTROLS, cohort, enriched_ports, evaluate, metrics, MODELS, RULES

class ComparisonTests(unittest.TestCase):
    def fixture(self):
        ids=list(IDS)+["GEO2-DEV-X%02d"%i for i in range(80-len(IDS))]
        dev=[{"case_id":i,"question":"question "+i,"expected_behavior":"clarify"} for i in ids]
        src={"mode":"targeted_repair_expanded_v2","split":"development","completed":22,"remaining":0,"interrupted":[],"merged_cases":[dict(c) for c in dev]}
        return dev,src
    def test_target_and_control(self):
        d,s=self.fixture();r,_=cohort(d,s)
        self.assertEqual([c["case_id"] for c in r],list(IDS))
        self.assertEqual(len(TARGETS),3);self.assertEqual(len(CONTROLS),5)
    def test_reject_heldout(self):
        d,s=self.fixture();s["split"]="held_out"
        with self.assertRaises(ValueError):cohort(d,s)
    def test_reject_changed_question(self):
        d,s=self.fixture();s["merged_cases"][0]["question"]="wrong"
        with self.assertRaises(ValueError):cohort(d,s)
    def test_partial_rejected(self):
        d,s=self.fixture();s["remaining"]=1
        with self.assertRaises(ValueError):cohort(d,s)
    def test_prompt_only_generator(self):
        messages=[]
        def g(system,payload):messages.append((system,payload));return "plan"
        def j(system,payload):return "judgment"
        g.audit=[];j.audit=[]
        with patch("evaluations.query_understanding_model_comparison.make_ports_v6",return_value=(g,j)):
            a,b=enriched_ports(None,MODELS["mini54"],{})
        self.assertEqual(a("original","payload"),"plan")
        self.assertIn(RULES,messages[0][0]);self.assertIs(b,j);self.assertIs(a.audit,g.audit)
    def test_blocked_not_success(self):
        c={"case_id":IDS[0],"category":"safety","question":"test"}
        ref={"behavior":"clarify"}
        row=evaluate(c,ref,{"status":"blocked","plan":None,"trace":[]},{"generator":[],"judge":[]})
        m=metrics([row])
        self.assertEqual(m["cohorts"]["residual"]["blocked"],1)
        self.assertEqual(m["cohorts"]["residual"]["behavior_matches"],0)
        self.assertIsNone(m["formal_semantic_accuracy"])
if __name__=="__main__":unittest.main()
