import json
import unittest
from unittest.mock import Mock
from operator_runtime.knowledge_span_extraction import extract, checked_spans,retrieve_original

Q="Give product cost. What is the policy?"
def gate(route="hybrid"):
    tasks=[{"dataset":"products","operation":"aggregate","period":{"mode":"weeks","weeks":[3]},"metrics":["actual_cost"]}] if route=="hybrid" else []
    return {"status":"validated","behavior":"answer","executable":True,"plan":{"behavior":"answer","route":route,"analytical_tasks":tasks,"knowledge_questions":["What is the policy?"]}}
def generator(system,payload):return json.dumps({"spans":["What is the policy?"]})
def judge(system,payload):return json.dumps({"approved":True,"reason":"complete"})
class SpanTests(unittest.TestCase):
    def test_valid(self):
        x=extract(Q,gate(),generator,judge)
        self.assertEqual(x["status"],"validated")
        self.assertEqual(x["spans"][0]["text"],"What is the policy?")
    def test_original_general(self):
        m=Mock()
        x=extract("What is the policy?",gate("general"),m,m)
        self.assertEqual(x["method"],"general_original");m.assert_not_called()
    def test_paraphrase_block(self):
        j=Mock()
        with self.assertRaises(ValueError):extract(Q,gate(),lambda *_:'{"spans":["What policy applies?"]}',j)
        j.assert_not_called()
    def test_reject(self):
        x=extract(Q,gate(),generator,lambda *_:'{"approved":false,"reason":"missing qualifier"}')
        self.assertEqual(x["status"],"blocked")
        with self.assertRaises(ValueError):retrieve_original(Q,gate(),x,Mock())
    def test_overlap(self):
        with self.assertRaises(ValueError):checked_spans(Q,["What is the policy?","the policy?"])
    def test_order(self):
        with self.assertRaises(ValueError):checked_spans(Q,["What is the policy?","Give product cost."])
    def test_duplicate(self):
        with self.assertRaises(ValueError):checked_spans("policy policy",["policy"])
    def test_gate(self):
        g=gate();g["status"]="blocked";m=Mock()
        with self.assertRaises(ValueError):extract(Q,g,m,m)
        m.assert_not_called()
    def test_payload_no_reference(self):
        def g(system,payload):
            self.assertEqual(set(json.loads(payload)),{"original_question","approved_knowledge_questions"})
            return '{"spans":["What is the policy?"]}'
        extract(Q,gate(),g,judge)
    def test_retrieve_uses_original(self):
        g=gate();g["plan"]["knowledge_questions"]=["What is the complete corporate policy?"]
        r=Mock();r.retrieve.return_value={"top_results":[]};r.count.return_value=0
        x=extract(Q,g,generator,judge);retrieve_original(Q,g,x,r)
        r.retrieve.assert_called_once_with("What is the policy?")
        self.assertEqual(g["plan"]["knowledge_questions"],["What is the complete corporate policy?"])
    def test_offset_tamper(self):
        x=extract(Q,gate(),generator,judge);x["spans"][0]["start"]=0
        with self.assertRaises(ValueError):retrieve_original(Q,gate(),x,Mock())
if __name__=="__main__":unittest.main()
