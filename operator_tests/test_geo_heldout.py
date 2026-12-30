import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from evaluations import geo_heldout as h

class HeldoutHarnessTests(unittest.TestCase):
    def test_frozen_hash_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"candidate.py";p.write_bytes(b"original")
            h.verify_hashes(Path(d),{"candidate.py":h.sha(p)})
            digest=h.sha(p);p.write_bytes(b"changed")
            with self.assertRaises(ValueError):h.verify_hashes(Path(d),{"candidate.py":digest})
    def test_marker_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            h.open_attempt(p/"lock",p/"journal",p/"output",{"started":True})
            with self.assertRaises(FileExistsError):
                h.open_attempt(p/"lock",p/"journal",p/"output",{})
    def test_existing_journal_blocks_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"journal").write_text("previous")
            with self.assertRaises(FileExistsError):
                h.open_attempt(p/"lock",p/"journal",p/"output",{})
            self.assertFalse((p/"lock").exists())
    def test_only_request_goes_to_pipeline(self):
        case=SimpleNamespace(case_id="fictional",question="Question?",selected_period=SimpleNamespace(selection=Mock()))
        case.selected_period.selection.model_dump.return_value={"mode":"weeks","weeks":[2]}
        request=object();candidate=Mock();candidate.last={"behavior":"answer"}
        b=SimpleNamespace(route="general",status="answered",answer="Answer",run_id="run",latency_ms=1,sources=None,top_results=[])
        with patch.object(h,"run_baseline",return_value=b) as run:
            row=h.raw_answer(case,request,candidate)
            run.assert_called_once_with(request,pipeline=candidate)
        self.assertEqual(row["behavior"],"answer")
        self.assertNotIn("reference_answer",row)
    def test_coverage_without_knowledge_is_na(self):
        case=SimpleNamespace(expected_evidence=[SimpleNamespace(type="raw_data_computation")])
        self.assertIsNone(h.heldout_passage_coverage(case,[]))
    def test_semantic_review_not_fabricated(self):
        route=SimpleNamespace(value="general");behavior=SimpleNamespace(value="answer")
        case=SimpleNamespace(category=SimpleNamespace(value="knowledge_rag"),expected_route=route,
         expected_behavior=behavior,route_is_acceptance_gate=True,reference_answer="ref",
         acceptance_criteria=["criterion"],expected_facts={},expected_evidence=[])
        row=h.review_row(case,{"route":"general","behavior":"answer","top_results":[]})
        self.assertTrue(row["route_match"]);self.assertEqual(row["semantic_review_status"],"pending_independent_review")
        self.assertIsNone(row["evidence_coverage"])
    def test_hash_canonical_stable(self):
        self.assertEqual(h.canonical({"b":2,"a":1}),h.canonical({"a":1,"b":2}))

if __name__=="__main__":unittest.main()
