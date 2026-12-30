import copy
import json
import unittest
from types import SimpleNamespace
from operator_runtime.query_understanding import Understanding,Period
from operator_runtime.query_understanding_v4 import (COMMON,SPECIAL,specialized_schema,
    normalize_specialized,capabilities,make_port)
from evaluations.query_understanding_v4_regression import share_equivalent,compare,IDS,run_case
from evaluations.query_understanding_benchmark import REF_PATH
REFS={r["case_id"]:r for r in json.loads(REF_PATH.read_text(encoding="utf-8"))["cases"]}

def wire(ref):
    tasks=[]
    for t in ref["analytical_tasks"]:
        q={k:t[k] for k in COMMON+SPECIAL[t["operation"]]}
        q["filters"]={k:t["filters"].get(k) for k in ("product","division","service")}
        tasks.append(q)
    return {"behavior":ref["behavior"],"route":ref["route"],"analytical_tasks":tasks,
            "knowledge_questions":[ref["knowledge_question"]] if ref["knowledge_question"] else [],
            "user_message":"Please provide the missing information." if ref["behavior"]!="answer" else None}

class V4Tests(unittest.TestCase):
    def test_variants(self):
        v=specialized_schema()["$defs"]["AnalysisTask"]["anyOf"]
        self.assertEqual(len(v),4)
        for item in v:
            op=item["properties"]["operation"]["enum"][0]
            self.assertEqual(set(item["properties"]),set(COMMON+SPECIAL[op]))
            self.assertEqual(set(item["required"]),set(item["properties"]))
            self.assertIs(item["additionalProperties"],False)
    def test_roundtrip_all_80(self):
        for ref in REFS.values():
            p=Understanding.model_validate_json(normalize_specialized(json.dumps(wire(ref))))
            self.assertEqual(p.model_dump(mode="json")["analytical_tasks"],ref["analytical_tasks"])
    def test_rank_field_for_nonrank_rejected(self):
        d=wire(REFS["GEO2-DEV-A07"]);d["analytical_tasks"][0]["limit"]=0
        with self.assertRaises(ValueError):normalize_specialized(json.dumps(d))
    def test_null_rank_field_nonrank_rejected(self):
        d=wire(REFS["GEO2-DEV-A29"]);d["analytical_tasks"][0]["sort"]=None
        with self.assertRaises(ValueError):normalize_specialized(json.dumps(d))
    def test_missing_compare_field(self):
        d=wire(REFS["GEO2-DEV-A29"]);del d["analytical_tasks"][0]["baseline_week"]
        with self.assertRaises(ValueError):normalize_specialized(json.dumps(d))
    def test_compare_validation_preserved(self):
        d=wire(REFS["GEO2-DEV-A29"]);d["analytical_tasks"][0]["baseline_week"]=5
        with self.assertRaises(ValueError):Understanding.model_validate_json(normalize_specialized(json.dumps(d)))
    def test_filter_array_rejected(self):
        d=wire(REFS["GEO2-DEV-A29"]);d["analytical_tasks"][0]["filters"]["service"]=["EC2"]
        with self.assertRaises(ValueError):Understanding.model_validate_json(normalize_specialized(json.dumps(d)))
    def test_capability_bounds(self):
        rows=[{"date":"2025-01-06","week":"2","day":"Monday"},{"date":"2025-01-07","week":"2","day":"Tuesday"},
              {"date":"2025-01-13","week":"3","day":"Monday"}]
        local=SimpleNamespace(rows={"products":rows,"internal":rows},weeks={"products":[2,2,3],"internal":[2,2,3]})
        c=capabilities(local,Period(mode="weeks",weeks=[2]))
        b=c["date_bounds"]["products"]
        self.assertEqual(b["available_dates"]["end"],"2025-01-13")
        self.assertEqual(b["selected_dates"]["end"],"2025-01-07")
        self.assertIn("pipeline execution counts",c["unavailable_data"])
    def test_share_equivalence(self):
        ref=REFS["GEO2-DEV-A06"]
        p=Understanding.model_validate_json(normalize_specialized(json.dumps(wire(ref)))).model_dump(mode="json")
        share=p["analytical_tasks"][0]
        extra=copy.deepcopy(share);extra.update(operation="aggregate",metrics=["actual_cost"],denominator=None)
        p["analytical_tasks"].append(extra)
        self.assertEqual(compare(p,ref)["status"],"mismatch")
        self.assertTrue(share_equivalent(p,ref))
        extra["filters"]={"service":"Bedrock"}
        self.assertFalse(share_equivalent(p,ref))
    def test_scope_change_not_equivalent(self):
        ref=REFS["GEO2-DEV-A06"]
        p=Understanding.model_validate_json(normalize_specialized(json.dumps(wire(ref)))).model_dump(mode="json")
        p["analytical_tasks"][0]["dataset"]="internal"
        self.assertFalse(share_equivalent(p,ref))
    def test_control_regression_16(self):
        self.assertEqual(len(set(IDS)),16)
        self.assertTrue(set(IDS)<=set(REFS))
    def test_port_both_receive_capabilities_no_reference(self):
        ref=REFS["GEO2-DEV-A01"]
        calls=[]
        def create(**kwargs):
            calls.append(kwargs)
            content=json.dumps(wire(ref)) if "response_format" in kwargs else '{"verdict":"pass","issues":[]}'
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=content))])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        from operator_runtime.query_understanding import Catalog,DatasetCapabilities
        cap=Catalog(products=DatasetCapabilities(dimensions={"division":["Engineering"]},budget_daily=True),
                    internal=DatasetCapabilities(dimensions={"division":["Engineering"]},budget_daily=True))
        c={"case_id":ref["case_id"],"category":"analytical","question":"Rank 3 divisions by cost",
           "selection":{"mode":"weeks","weeks":[3],"number_of_weeks":1}}
        ctx={"test_capabilities":"observed"}
        row=run_case(c,ref,cap,ctx,client)
        self.assertEqual(row["evaluation"]["final"]["status"],"exact_match")
        self.assertEqual(len(calls),2)
        for call in calls:
            payload=json.loads(call["messages"][1]["content"])
            self.assertEqual(payload["capabilities"],ctx)
            self.assertFalse(set(payload)&{"reference","expected_behavior","case_id","expected_claims"})
        self.assertTrue(calls[0]["response_format"]["json_schema"]["strict"])
if __name__=="__main__":unittest.main()
