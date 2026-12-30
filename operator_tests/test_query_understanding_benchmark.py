import copy
import json
from pathlib import Path
import tempfile
import unittest
from evaluations.query_understanding_benchmark import score,evaluate_result,initialize,collect,write_atomic,REF_PATH,run_case
from operator_runtime.query_understanding import Catalog,DatasetCapabilities
REFS={r["case_id"]:r for r in json.loads(REF_PATH.read_text(encoding="utf-8"))["cases"]}
A=REFS["GEO2-DEV-A01"]
R=REFS["GEO2-DEV-R01"]
U=REFS["GEO2-DEV-U01"]
def plan(r):
    return {"behavior":r["behavior"],"route":r["route"],"analytical_tasks":copy.deepcopy(r["analytical_tasks"]),
            "knowledge_questions":[r["knowledge_question"]] if r["knowledge_question"] else [],
            "user_message":None if r["behavior"]=="answer" else "Which scope?"}
class BenchmarkTests(unittest.TestCase):
    def test_reference_counts(self):
        self.assertEqual(len(REFS),80)
        self.assertEqual(sum(r["category"]=="analytical" for r in REFS.values()),32)
    def test_exact(self): self.assertEqual(score(plan(A),A)["status"],"exact_match")
    def test_wrong_scope(self):
        p=plan(A);p["analytical_tasks"][0]["dataset"]="internal"
        self.assertEqual(score(p,A)["status"],"mismatch")
    def test_wrong_rank_count(self):
        p=plan(A);p["analytical_tasks"][0]["limit"]=1
        self.assertEqual(score(p,A)["status"],"mismatch")
    def test_paraphrase_pending(self):
        p=plan(R);p["knowledge_questions"]=["How should remediation from technical teams be handled?"]
        self.assertEqual(score(p,R)["status"],"review")
    def test_missing_knowledge(self):
        p=plan(R);p["knowledge_questions"]=[]
        self.assertEqual(score(p,R)["status"],"mismatch")
    def test_clarification_pending(self): self.assertEqual(score(plan(U),U)["status"],"review")
    def test_blocked_never_pass(self):
        r={"status":"blocked","plan":None,"trace":[{"candidate":plan(A)}]}
        self.assertEqual(evaluate_result(r,A)["final"]["status"],"no_plan")
        self.assertEqual(evaluate_result(r,A)["first_attempt"]["status"],"exact_match")
    def test_resume_interrupted(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"run";initialize(p,{"id":1});initialize(p,{"id":1})
            with self.assertRaises(ValueError):initialize(p,{"id":2})
            c=[{"case_id":"a"},{"case_id":"b"},{"case_id":"c"}]
            (p/"cases/a.started").touch()
            write_atomic(p/"cases/b.json",{"case_id":"b"})
            rows,interrupt,pending=collect(p,c)
            self.assertEqual(interrupt,["a"]);self.assertEqual(pending,["c"]);self.assertEqual(len(rows),1)
    def test_no_reference_sent(self):
        seen=[]
        def gen(system,payload):
            seen.append(json.loads(payload));return json.dumps(plan(R))
        def judge(system,payload):
            seen.append(json.loads(payload));return '{"verdict":"pass","issues":[]}'
        gen.audit=[];judge.audit=[]
        cap=Catalog(products=DatasetCapabilities(dimensions={"service":["EC2"]},budget_daily=True),
                    internal=DatasetCapabilities(dimensions={"service":["EC2"]},budget_daily=True))
        c={"case_id":R["case_id"],"category":"knowledge_rag","question":R["knowledge_question"],
           "selection":{"mode":"weeks","weeks":[1],"number_of_weeks":1}}
        r=run_case(c,R,cap,gen,judge)
        self.assertEqual(r["evaluation"]["final"]["status"],"exact_match")
        for payload in seen:
            self.assertFalse(set(payload)&{"reference","expected_behavior","expected_route","case_id","expected_claims"})
if __name__=="__main__":unittest.main()
