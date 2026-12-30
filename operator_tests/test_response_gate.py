import copy
import json
import unittest
from unittest.mock import Mock
from operator_runtime.response_gate import respond, SAFE, financial_lines, prepare
from operator_runtime.query_understanding_v5 import normalize_v5,span_candidates
from test_query_understanding_v5 import wire

Q="What is allocation policy?"
def gate(route="general",question=Q):
    d=wire(route,ids=[2] if route=="hybrid" else [])
    p=json.loads(normalize_v5(json.dumps(d),question,span_candidates(question)))
    return {"status":"validated","behavior":"answer","executable":True,"plan":p}
def knowledge(q=Q):
    return {"status":"retrieved","queries":[q],"top_results":[{"filename":"policy.md","chunk_id":"1","text":"Allocate costs to accountable owners. Review each month."}]}
CLAIM={"metric":"actual_cost","scope":"products","period":"Week 3","entity":{"service":"Lambda"},"unit":"USD","rank":None,"value":"123.45"}
def analytics(route="analytical"):
    return {"status":"analytical_complete","route":route,"claims":[copy.deepcopy(CLAIM)]}
def draft(text="Allocate costs to accountable owners.",sources=None):
    return json.dumps({"points":[{"text":text,"source_ids":sources or ["S1"]}]})
PASS='{"verdict":"pass","issues":[]}'
REVISE='{"verdict":"revise","issues":["Incomplete policy"]}'

class ResponseTests(unittest.TestCase):
    def test_analytical_deterministic(self):
        g=Mock();j=Mock(return_value=PASS)
        r=respond("Product Lambda cost?",gate("analytical","Product Lambda cost?"),analytics(),generator=g,judge=j)
        self.assertEqual(r["status"],"released");self.assertIn("123.45 USD",r["answer"]);self.assertIn("service: Lambda",r["answer"]);g.assert_not_called()
    def test_signed_variance(self):
        self.assertIn("-123.45 USD",financial_lines([{**CLAIM,"metric":"budget_variance","value":"-123.45"}])[0])
    def test_rank_and_period(self):
        self.assertIn("Week 3 | service: Lambda | rank 2",financial_lines([{**CLAIM,"rank":2}])[0])
    def test_duplicate_claim(self):
        with self.assertRaises(ValueError):financial_lines([CLAIM,CLAIM])
    def test_unit_rejected(self):
        with self.assertRaises(ValueError):financial_lines([{**CLAIM,"unit":"percent"}])
    def test_grounded(self):
        g=Mock(return_value=draft());j=Mock(return_value=PASS)
        r=respond(Q,gate(),knowledge=knowledge(),generator=g,judge=j)
        self.assertEqual(r["status"],"released");self.assertIn("[S1] policy.md",r["answer"])
        payload=json.loads(j.call_args.args[1]);self.assertIn("candidate_response",payload);self.assertNotIn("expected_claims",payload)
    def test_citation_rejected(self):
        g=Mock(return_value=draft(sources=["S9"]));j=Mock()
        r=respond(Q,gate(),knowledge=knowledge(),generator=g,judge=j)
        self.assertEqual(r["answer"],SAFE);j.assert_not_called();self.assertEqual(g.call_count,2)
    def test_numeric_invention(self):
        g=Mock(return_value=draft("Allocate $800."));j=Mock()
        r=respond(Q,gate(),knowledge=knowledge(),generator=g,judge=j)
        self.assertEqual(r["status"],"blocked");j.assert_not_called()
    def test_semantic_reject(self):
        g=Mock(return_value=draft());j=Mock(return_value=REVISE)
        r=respond(Q,gate(),knowledge=knowledge(),generator=g,judge=j)
        self.assertEqual(r["answer"],SAFE);self.assertEqual(j.call_count,2)
    def test_repair(self):
        g=Mock(side_effect=[draft(),draft("Allocate costs to accountable owners. Review each month.")]);j=Mock(side_effect=[REVISE,PASS])
        r=respond(Q,gate(),knowledge=knowledge(),generator=g,judge=j)
        self.assertEqual(r["status"],"released");self.assertIn("Review each month",r["answer"])
        self.assertIn("Incomplete policy",json.loads(g.call_args.args[1])["feedback"])
    def test_missing_evidence(self):
        g=Mock();j=Mock()
        self.assertEqual(respond(Q,gate(),generator=g,judge=j)["status"],"blocked");g.assert_not_called();j.assert_not_called()
    def test_wrong_query(self):
        with self.assertRaises(ValueError):prepare(gate(),knowledge=knowledge("unrelated"))
    def test_blocked_gate(self):
        g=Mock();j=Mock()
        self.assertEqual(respond(Q,{"status":"blocked"},generator=g,judge=j)["answer"],SAFE);g.assert_not_called();j.assert_not_called()
    def test_judge_error(self):
        r=respond(Q,gate(),knowledge=knowledge(),generator=Mock(return_value=draft()),judge=Mock(return_value="bad"))
        self.assertEqual(r["answer"],SAFE)
    def test_clarify(self):
        p={"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which dataset and comparator?"}
        gt={"status":"validated","behavior":"clarify","executable":False,"plan":p}
        g=Mock();j=Mock(return_value=PASS)
        r=respond("Costs versus expectations?",gt,generator=g,judge=j)
        self.assertEqual(r["answer"],p["user_message"]);g.assert_not_called();j.assert_called_once()
    def test_hybrid(self):
        q="Calculate product Lambda cost. What is allocation policy?"
        gt=gate("hybrid",q);k=knowledge(gt["plan"]["knowledge_questions"][0])
        r=respond(q,gt,analytics("hybrid"),k,generator=Mock(return_value=draft()),judge=Mock(return_value=PASS))
        self.assertEqual(r["status"],"released");self.assertIn("123.45 USD",r["answer"]);self.assertIn("[S1]",r["answer"])
if __name__=="__main__":unittest.main()
