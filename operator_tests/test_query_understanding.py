import copy
import json
import unittest

from operator_runtime.query_understanding import Catalog, DatasetCapabilities, Period, understand

PERIOD = Period(mode="weeks", weeks=[3])
CAT = Catalog(products=DatasetCapabilities(dimensions={"product":["App"],"division":["Engineering"],"service":["EC2"]},budget_daily=True),
              internal=DatasetCapabilities(dimensions={"division":["Engineering"],"service":["EC2"]},budget_daily=True))
PLAN = {"behavior":"answer","route":"analytical","analytical_tasks":[{"dataset":"products",
        "operation":"rank","period":{"mode":"weeks","weeks":[3]},"metrics":["actual_cost"],
        "group_by":"division","sort":"desc","limit":3}]}
PASS = {"verdict":"pass","issues":[]}
REVISE = {"verdict":"revise","issues":["Grouping should be division."]}

class Port:
    def __init__(self,*responses):
        self.responses=list(responses); self.calls=[]
    def __call__(self,system,payload):
        self.calls.append(json.loads(payload))
        response=self.responses.pop(0)
        if isinstance(response,Exception): raise response
        return response if isinstance(response,str) else json.dumps(response)

class QueryUnderstandingTests(unittest.TestCase):
    def run_stage(self,g,j,**kwargs):
        return understand("Rank three divisions by product actual cost",PERIOD,CAT,g,j,**kwargs)

    def test_pass(self):
        g,j=Port(PLAN),Port(PASS)
        r=self.run_stage(g,j)
        self.assertTrue(r["executable"])
        self.assertEqual(j.calls[0]["candidate"]["analytical_tasks"][0]["group_by"],"division")
        self.assertNotIn("expected_claims",g.calls[0])

    def test_semantic_correction(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["group_by"]="product"
        g,j=Port(bad,PLAN),Port(REVISE,PASS)
        r=self.run_stage(g,j)
        self.assertTrue(r["executable"]);self.assertEqual(len(r["trace"]),2)
        self.assertEqual(g.calls[1]["feedback"],REVISE["issues"])

    def test_exhaustion(self):
        r=self.run_stage(Port(PLAN,PLAN),Port(REVISE,REVISE))
        self.assertIsNone(r["plan"]);self.assertFalse(r["executable"])

    def test_invalid_schema_never_calls_judge(self):
        j=Port();r=self.run_stage(Port("not json",{}),j)
        self.assertFalse(r["executable"]);self.assertEqual(j.calls,[])

    def test_catalog_unknown_filter(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["filters"]={"service":"Azure"}
        j=Port();r=self.run_stage(Port(bad,bad),j)
        self.assertEqual(r["trace"][0]["status"],"catalog_rejected");self.assertEqual(j.calls,[])

    def test_wrong_period(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["period"]["weeks"]=[4]
        j=Port();self.assertFalse(self.run_stage(Port(bad,bad),j)["executable"])

    def test_gate_failure(self):
        r=self.run_stage(Port(PLAN),Port(RuntimeError("secret")))
        self.assertFalse(r["executable"]);self.assertNotIn("secret",str(r))

    def test_bad_review(self):
        self.assertFalse(self.run_stage(Port(PLAN),Port({"verdict":"pass","issues":["error"]}))["executable"])

    def test_clarify(self):
        r=self.run_stage(Port({"behavior":"clarify","user_message":"Which period?"}),Port(PASS))
        self.assertEqual(r["behavior"],"clarify");self.assertFalse(r["executable"])

    def test_abstain(self):
        r=self.run_stage(Port({"behavior":"abstain","user_message":"Azure data unavailable."}),Port(PASS))
        self.assertEqual(r["behavior"],"abstain");self.assertFalse(r["executable"])

    def test_nonanswer_cannot_smuggle_tasks(self):
        bad=copy.deepcopy(PLAN);bad["behavior"]="abstain"
        self.assertFalse(self.run_stage(Port(bad,bad),Port())["executable"])

    def test_hybrid(self):
        h=copy.deepcopy(PLAN);h.update(route="hybrid",knowledge_questions=["What is the allocation policy?"])
        self.assertTrue(self.run_stage(Port(h),Port(PASS))["executable"])

    def test_same_port_rejected(self):
        p=Port(PLAN)
        with self.assertRaises(ValueError): self.run_stage(p,p)

    def test_generator_error(self):
        self.assertFalse(self.run_stage(Port(RuntimeError("secret")),Port())["executable"])

    def test_invalid_rank_count(self):
        bad=copy.deepcopy(PLAN);bad["analytical_tasks"][0]["limit"]=0
        self.assertFalse(self.run_stage(Port(bad,bad),Port())["executable"])

if __name__=="__main__": unittest.main()
