import json
import unittest
from unittest.mock import Mock
from operator_runtime.knowledge_span_v2 import candidates,extract_v2
from test_knowledge_span_extraction import gate
class V2Tests(unittest.TestCase):
    def test_policy_context_preserved(self):
        q="Calculate spend, and in the policy context, how is ownership assigned?"
        self.assertEqual(candidates(q)[1]["text"],"in the policy context, how is ownership assigned?")
    def test_semicolon(self):
        self.assertEqual(candidates("Calculate spend; also, what is governance?")[1]["text"],"what is governance?")
    def test_question_first(self):
        self.assertEqual(candidates("What is governance? Calculate spend.")[0]["text"],"What is governance?")
    def test_separate(self):
        self.assertEqual(candidates("Calculate spend. Separately, What is governance?")[1]["text"],"What is governance?")
    def test_no_boundary(self):
        m=Mock()
        x=extract_v2("ambiguous hybrid question",gate(),m,lambda *_:"")
        self.assertEqual(x["status"],"blocked");m.assert_not_called()
    def test_choice(self):
        g=lambda *_:'{"ids":[2]}'
        def judge(system,payload):
            p=json.loads(payload)
            self.assertIn("analytical_tasks",p);self.assertIn("knowledge_questions",p)
            self.assertEqual(p["selected_spans"],["What is governance?"])
            return '{"approved":true,"reason":"valid subset"}'
        x=extract_v2("Calculate spend. What is governance?",gate(),g,judge)
        self.assertEqual(x["status"],"validated")
    def test_unknown_id(self):
        j=Mock()
        with self.assertRaises(ValueError):extract_v2("Calculate spend. What is governance?",gate(),lambda *_:'{"ids":[99]}',j)
        j.assert_not_called()
    def test_general_no_calls(self):
        m=Mock();self.assertEqual(extract_v2("What is governance?",gate("general"),m,m)["method"],"general_original");m.assert_not_called()
if __name__=="__main__":unittest.main()
