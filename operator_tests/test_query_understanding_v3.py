import copy
import json
import unittest
from types import SimpleNamespace
from evaluations.query_understanding_pilot import transport_schema, normalize_transport, port
from operator_runtime.query_understanding import Understanding
from test_query_understanding import PLAN

class V3Tests(unittest.TestCase):
    def test_required_closed_objects(self):
        def visit(n):
            if isinstance(n,dict):
                if n.get("type")=="object":
                    self.assertEqual(set(n["required"]),set(n["properties"]))
                    self.assertIs(n["additionalProperties"],False)
                self.assertNotIn("default",n)
                for v in n.values(): visit(v)
            elif isinstance(n,list):
                for v in n: visit(v)
        visit(transport_schema())
    def test_behavior_and_route_separate(self):
        s=transport_schema()["properties"]
        self.assertEqual(s["behavior"]["enum"],["answer","clarify","abstain"])
        self.assertEqual(s["route"]["anyOf"][0]["enum"],["analytical","general","hybrid"])
    def test_filter_roundtrip(self):
        d=Understanding.model_validate(PLAN).model_dump(mode="json")
        d["analytical_tasks"][0]["filters"]={"product":None,"division":None,"service":"EC2"}
        parsed=Understanding.model_validate_json(normalize_transport(json.dumps(d)))
        self.assertEqual(parsed.analytical_tasks[0].filters,{"service":"EC2"})
    def test_unknown_filter_rejected_even_null(self):
        d=copy.deepcopy(PLAN)
        d["analytical_tasks"][0]["filters"]={"product":None,"division":None,"service":None,"bogus":None}
        with self.assertRaises(ValueError): normalize_transport(json.dumps(d))
    def test_no_array_coercion(self):
        d=copy.deepcopy(PLAN)
        d["analytical_tasks"][0]["filters"]={"product":None,"division":None,"service":["EC2"]}
        with self.assertRaises(ValueError): Understanding.model_validate_json(normalize_transport(json.dumps(d)))
    def test_no_tasks_nonanswer(self):
        d={"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which scope?"}
        self.assertEqual(Understanding.model_validate_json(normalize_transport(json.dumps(d))).behavior,"clarify")
    def test_strict_port(self):
        calls=[]
        def create(**kw):
            calls.append(kw)
            d=Understanding.model_validate(PLAN).model_dump(mode="json")
            d["analytical_tasks"][0]["filters"]={"product":None,"division":None,"service":None}
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=json.dumps(d)))])
        c=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        r=port(c,"test",strict_schema=True)("JSON",json.dumps({"schema":{}}))
        self.assertEqual(Understanding.model_validate_json(r).analytical_tasks[0].filters,{})
        self.assertTrue(calls[0]["response_format"]["json_schema"]["strict"])
        self.assertEqual(calls[0]["response_format"]["json_schema"]["schema"],json.loads(calls[0]["messages"][1]["content"])["schema"])
if __name__=="__main__": unittest.main()
