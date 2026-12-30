import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
from operator_runtime.query_understanding import Catalog,Period
from operator_runtime.query_understanding_v6 import assumption_issues,understand_v6,make_ports_v6,WireRejected
from operator_runtime.response_gate_v2 import respond_v2
from evaluations.retrieval_repair_ablation import headings,heading_scores
from test_query_understanding_v5 import wire,span_candidates,normalize_v5
from test_response_gate import gate,analytics,knowledge,draft,CLAIM,PASS

CAP=Catalog.model_validate({"products":{"dimensions":{"product":["App"],"service":["Lambda"]},"budget_daily":True},"internal":{"dimensions":{"service":["Lambda"]},"budget_daily":True}})
PER=Period(mode="weeks",weeks=[3])
CTX={"date_bounds":{"products":{"available_dates":{"start":"2025-01-01","end":"2025-03-23"}},"internal":{"available_dates":{"start":"2025-01-01","end":"2025-03-23"}}}}
PLAN=json.loads(normalize_v5(json.dumps(wire("analytical")),"Product cost?",span_candidates("Product cost?")))
CLARIFY={"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which dataset?"}
class RepairTests(unittest.TestCase):
    def test_ambiguous_scope(self):
        self.assertTrue(assumption_issues("How much did the platform spend?",PLAN,CAP,CTX))
        self.assertFalse(assumption_issues("Products cost?",PLAN,CAP,CTX))
    def test_named_entity(self):
        p=json.loads(json.dumps(PLAN));p["analytical_tasks"][0]["filters"]={"product":"App"}
        self.assertFalse(assumption_issues("How much did App spend?",p,CAP,CTX))
    def test_outside_month(self):
        self.assertTrue(assumption_issues("Exact AWS spend for April 2025?",CLARIFY,CAP,CTX))
        self.assertFalse(assumption_issues("Exact AWS spend for March 2025?",CLARIFY,CAP,CTX))
        self.assertFalse(assumption_issues("Exact AWS spend for April 2025?",{**CLARIFY,"behavior":"abstain"},CAP,CTX))
    def test_wire_feedback_retries(self):
        g=Mock(side_effect=[WireRejected(["invalid tasks"]),json.dumps(CLARIFY)]);j=Mock(return_value=PASS)
        r=understand_v6("Costs?",PER,CAP,CTX,g,j)
        self.assertEqual(r["status"],"validated");self.assertEqual(g.call_count,2);j.assert_called_once()
        self.assertIn("invalid tasks",json.loads(g.call_args.args[1])["feedback"])
    def test_no_semantic_approval_for_invalid_scope(self):
        g=Mock(return_value=json.dumps(PLAN));j=Mock(return_value=PASS)
        r=understand_v6("Platform spend?",PER,CAP,CTX,g,j)
        self.assertEqual(r["status"],"blocked");j.assert_not_called()
    def test_provider_failure_no_retry(self):
        g=Mock(side_effect=RuntimeError("provider failure"));j=Mock()
        self.assertEqual(understand_v6("Cost?",PER,CAP,CTX,g,j)["status"],"blocked")
        g.assert_called_once();j.assert_not_called()
    def test_actual_wire_error_turned_into_feedback(self):
        raw=wire("analytical",ids=[99]);c=SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content=json.dumps(raw),refusal=None))
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=SimpleNamespace(choices=[c],usage=None)))))
        g,j=make_ports_v6(client,"gen","judge",CTX)
        with self.assertRaises(WireRejected):g("system",json.dumps({"question":"Product cost?"}))
    def test_draft_isolation(self):
        q="Calculate product Lambda cost. What is allocation policy?"
        gt=gate("hybrid",q);g=Mock(return_value=draft());j=Mock(return_value=PASS)
        r=respond_v2(q,gt,analytics("hybrid"),knowledge(gt["plan"]["knowledge_questions"][0]),generator=g,judge=j)
        self.assertEqual(r["status"],"released")
        data=json.loads(g.call_args.args[1]);self.assertNotIn("trusted_claims",data);self.assertNotIn("question",data)
        self.assertIn("123.45 USD",r["answer"])
    def test_raw_and_specific_feedback(self):
        g=Mock(side_effect=[draft(sources=["S9"]),draft()]);j=Mock(return_value=PASS)
        r=respond_v2("What is allocation policy?",gate(),knowledge=knowledge(),generator=g,judge=j)
        self.assertEqual(r["status"],"released")
        self.assertIn("raw_documentary_output",r["trace"][0]);self.assertIn("source IDs",r["trace"][0]["issues"][0])
    def test_rounding_note(self):
        a=analytics();a["claims"]=[{**CLAIM,"metric":"actual_cost_change_pct","unit":"percent","value":"26.42"}]
        a["claims"][0]["period"]="Week 2 and Week 3"
        p=gate("analytical","Product cost?");p["plan"]["analytical_tasks"][0].update(operation="compare",period={"mode":"weeks","weeks":[2,3]},metrics=["actual_cost_change_pct"],baseline_week=2,comparison_week=3)
        j=Mock(return_value=PASS)
        r=respond_v2("Product cost change?",p,a,generator=Mock(),judge=j)
        self.assertIn("rounded independently",r["answer"]);self.assertIn("+26.42%",r["answer"]);self.assertIn("Never recompute",j.call_args.args[0])
    def test_heading_ranking(self):
        hs=[headings("## Tagging coverage\ntext"),headings("## Allocation\ntext")]
        self.assertGreater(heading_scores("What does tagging coverage measure?",hs)[0],heading_scores("What does tagging coverage measure?",hs)[1])
if __name__=="__main__":unittest.main()
