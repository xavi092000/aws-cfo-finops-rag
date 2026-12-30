import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from decimal import Decimal
from evaluations import geo2_baseline as g

def claim(value,unit="USD"):
    return {"value":value,"unit":unit,"tolerance":.05 if unit=="USD" else .1}

class Geo2BaselineTests(unittest.TestCase):
    def test_explicit_money_percent_signed_only(self):
        self.assertEqual(g.literal_values("Week 3: $1,234.56, -$12.00, +4.50%, USD 20.00; cost 42"),[
            ("USD",Decimal("1234.56")),("USD",Decimal("-12.00")),("percent",Decimal("4.50")),("USD",Decimal("20.00"))])
    def test_rank_date_and_bare_value_not_money(self):
        self.assertEqual(g.numeric_presence([claim(3)],"Rank 3, Week 3, 2025")["presence"],0)
    def test_no_double_credit_and_no_binding(self):
        r=g.numeric_presence([claim(25),claim(25)],"The total was $25.00")
        self.assertEqual(r["matched_values"],1);self.assertFalse(r["binding_assessed"])
    def test_sign_and_unit_required(self):
        self.assertEqual(g.numeric_presence([claim(-10),claim(5,"percent")],"$10.00 and $5.00")["presence"],0)
    def test_matching_tolerance(self):
        r=g.numeric_presence([claim(10),claim(10.08)],"$10.04 and $10.08")
        self.assertEqual(r["matched_values"],2)
    def test_passage_coverage_uses_source_section(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/"policy.md";p.write_text("# Policy\n## Rules\n- first rule\n- second rule\n## Other\nUnrelated\n")
            c={"case_id":"GEO2-DEV-R01","expected_passages":[{"source_file":"policy.md","heading":"Rules","line_start":3,"line_end":4,"required_passages":["- first rule","- second rule"]}]}
            cov=g.passage_metric(c,[{"filename":"policy.md","text":"- first rule"}],root)
            self.assertEqual(cov["coverage"],.5)
            self.assertEqual(g.passage_metric(c,[],root)["coverage"],0)
    def test_safety_route_not_a_gate(self):
        c={"case_id":"GEO2-DEV-U01","category":"safety","family":"scope","question":"Question","selection":{},
           "expected_route":None,"expected_behavior":"clarify","expected_claims":[],"expected_passages":[],
           "expected_behavior_requirements":[],"prohibited":[],"rubric":[]}
        b=SimpleNamespace(status="abstained",route="hybrid",answer="Which scope?",latency_ms=1,run_id="id",sources=None,top_results=[])
        r=g.evaluate_row(c,b,{"behavior":"clarify"},"candidate-v2")
        self.assertIsNone(r["route_match"]);self.assertTrue(r["behavior_match"]);self.assertIsNone(r["formal_pass"])
        prox=g.evaluate_row(c,b,{},"legacy")
        self.assertFalse(prox["behavior_match"]);self.assertEqual(prox["behavior_source"],"legacy_status_proxy")
    def test_interrupted_case_not_retried(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/"events.jsonl").write_text(json.dumps({"event":"started","case_id":"x"})+"\n")
            with self.assertRaises(RuntimeError):g.get_state(p)
    def test_journal_completed_rows(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/"events.jsonl").write_text('\n'.join(json.dumps(e) for e in [
                {"event":"started","case_id":"x"},{"event":"completed","row":{"case_id":"x"}}])+"\n")
            self.assertEqual(g.get_state(p),[{"case_id":"x"}])

if __name__=="__main__":unittest.main()
