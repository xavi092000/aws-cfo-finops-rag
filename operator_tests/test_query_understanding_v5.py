import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from operator_runtime.query_understanding_v5 import schema_v5,normalize_v5,span_candidates,make_port_v5
from operator_runtime.query_understanding import Understanding

Q="Calculate spend. Who owns policy, and which rights apply?"
TASK={"dataset":"products","operation":"aggregate","period":{"mode":"weeks","weeks":[3],"week":None,"day_labels":[],"monthly_block":None},"metrics":["actual_cost"],
      "filters":{"product":None,"division":None,"service":None},"budget_source":None}
def wire(route="hybrid",ids=None,quotes=None):
    return {"behavior":"answer","route":route,"analytical_tasks":[TASK] if route in ("analytical","hybrid") else [],
            "user_message":None,"knowledge_span_ids":ids or [],"knowledge_verbatim_spans":quotes or []}
def parse(d,q=Q):
    return Understanding.model_validate_json(normalize_v5(json.dumps(d),q,span_candidates(q)))
class V5Tests(unittest.TestCase):
    def test_schema(self):
        s=schema_v5()
        self.assertNotIn("knowledge_questions",s["properties"])
        self.assertEqual(set(s["properties"]),set(s["required"]))
        self.assertIn("knowledge_span_ids",s["properties"])
    def test_candidate_combo(self):
        spans=span_candidates(Q)
        self.assertIn("Who owns policy, and which rights apply?",[s["text"] for s in spans])
        self.assertNotIn(Q,[s["text"] for s in spans])
    def test_hybrid(self):
        q="Calculate spend. What is governance?"
        p=parse(wire(ids=[2]),q)
        self.assertEqual(p.knowledge_questions,["What is governance?"])
        self.assertEqual(len(p.analytical_tasks),1)
    def test_general(self):
        q="Who owns policy, and which rights apply?"
        self.assertEqual(parse(wire("general"),q).knowledge_questions,[q])
    def test_analytical(self):
        self.assertEqual(parse(wire("analytical")).knowledge_questions,[])
        with self.assertRaises(ValueError):parse(wire("analytical",ids=[1]))
    def test_nonanswer(self):
        d=wire("general");d.update(behavior="clarify",route=None,user_message="Which scope?",analytical_tasks=[])
        self.assertEqual(parse(d).behavior,"clarify")
        d["knowledge_span_ids"]=[1]
        with self.assertRaises(ValueError):parse(d)
    def test_verbatim_fallback(self):
        self.assertEqual(parse(wire(quotes=["Who owns policy, and which rights apply?"])).knowledge_questions,["Who owns policy, and which rights apply?"])
        with self.assertRaises(ValueError):parse(wire(quotes=["Who is in charge?"]))
    def test_full_hybrid_rejected(self):
        with self.assertRaises(ValueError):parse(wire(quotes=[Q]))
    def test_ids(self):
        for ids in ([99],[2,2],[True]):
            with self.subTest(ids=ids),self.assertRaises(ValueError):parse(wire(ids=ids))
    def test_both_rejected(self):
        with self.assertRaises(ValueError):parse(wire(ids=[2],quotes=["Who owns policy"]))
    def test_port(self):
        q="Calculate spend. What is governance?"
        c=SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=json.dumps(wire(ids=[2])),refusal=None))
        create=Mock(return_value=SimpleNamespace(choices=[c],usage=None))
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        g=make_port_v5(client,"mock",{},generator=True)
        p=json.loads(g("system",json.dumps({"question":q})))
        self.assertEqual(p["knowledge_questions"],["What is governance?"])
        payload=json.loads(create.call_args.kwargs["messages"][1]["content"])
        self.assertIn("knowledge_candidates",payload)
        self.assertNotIn("expected_claims",payload)
        self.assertEqual(create.call_count,1)
if __name__=="__main__":unittest.main()
