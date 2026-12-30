import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import test_analytical_engine as fixture
from operator_runtime.analytical_engine import AnalyticalEngine
from operator_runtime.retriever_expanded import ExpandedRetriever
from evaluations.retrieval_repair_ablation import ExpandedRetriever as Measured
from evaluations.finops_e2e_repair_expanded import replay_downstream,targets_for,validate_prior_manifest
from evaluations.query_understanding_benchmark import ROOT,load_development,GEN,JUDGE,sha
from test_response_gate import gate,draft,PASS

class ExpandedTests(unittest.TestCase):
    def test_exact_measured_implementation(self):
        self.assertEqual(inspect.getsource(ExpandedRetriever),inspect.getsource(Measured))
    def test_source_target_selection(self):
        dev=load_development(ROOT/"evaluations/geo2_benchmark/development.json")
        lookup={c["case_id"]:c for c in dev}
        rows=[{"case_id":c["case_id"],"question":c["question"],"behavior_match":True,
               "trace":{"result":{"status":"released"}}} for c in dev]
        rows[0]["cited_passage_coverage"]={"recall":0.0}
        rows[1]["trace"]["result"]={"status":"blocked","block_stage":"query_understanding"}
        source={"mode":"fresh_e2e_development","split":"development","status":"complete","cases":rows}
        targets,_=targets_for(source,lookup)
        self.assertEqual(len(targets),2)
        self.assertEqual(targets[rows[0]["case_id"]],"retrieval_and_response")
        self.assertEqual(targets[rows[1]["case_id"]],"qu_and_downstream")
    def test_replay_retrieves_new_context(self):
        f=fixture.EngineTests();f.setUp();self.addCleanup(f.doCleanups)
        local=AnalyticalEngine(f.root).local
        q="What is allocation policy?"
        c={"question":q,"selection":{"mode":"weeks","weeks":[3]}}
        old={"gate":gate("general",q),"knowledge":{"top_results":[{"filename":"old.md","chunk_id":"1","text":"wrong"}]}}
        retriever=Mock();retriever.retrieve.return_value={"top_results":[{"filename":"policy.md","chunk_id":"1","text":"Allocate costs to accountable owners."}]}
        retriever.count.return_value=20;g=Mock(return_value=draft());j=Mock(return_value=PASS);g.audit=[];j.audit=[]
        r=replay_downstream(c,old,local,retriever,g,j)
        self.assertEqual(r["result"]["status"],"released");retriever.retrieve.assert_called_once_with(q)
        self.assertIn("policy.md",r["result"]["answer"]);self.assertNotIn("old.md",r["result"]["answer"])
    def test_prior_manifest_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);f=root/"source.py";f.write_text("original")
            m={"version":"e2e-v1","split":"development","generator":GEN,"judge":JUDGE,"hashes":{"source.py":sha(f)}}
            p=root/"manifest.json";p.write_text(json.dumps(m))
            with patch("evaluations.finops_e2e_repair_expanded.ROOT",root):
                self.assertEqual(validate_prior_manifest(root/"results.json"),sha(p))
                f.write_text("changed")
                with self.assertRaises(ValueError):validate_prior_manifest(root/"results.json")
if __name__=="__main__":unittest.main()
