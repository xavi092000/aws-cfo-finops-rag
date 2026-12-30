import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from operator_runtime.geo_candidate import load_corpus
from operator_runtime.retriever_title import TitleRetriever,document_titles
from operator_runtime.finops_operator_v3 import FinOpsOperatorV3
from operator_runtime.query_understanding_cascade import run_cascade,PRIMARY
from evaluations.geo_retrieval_harness import document_titles as measured_titles,build_chunk_metadata,reranker_inputs,RetrievalArtifacts
from evaluations.finops_e2e_final_candidate import review_row
from test_finops_operator import port,plan,Q,SEL,PASS,REVISE
import test_analytical_engine as fixture

class RetrievalTests(unittest.TestCase):
    def test_title_parity(self):
        chunks=load_corpus();self.assertEqual(document_titles(chunks),measured_titles(chunks))
        self.assertEqual(len(document_titles(chunks)),18)
    def test_no_missing_title(self):
        with self.assertRaises(ValueError):document_titles([{"filename":"x","text":"body"}])
    def test_reranker_and_selection_parity(self):
        chunks=load_corpus();n=len(chunks)
        # Fake local models and lexical scores; exercise real ranking and selection.
        class BM:
            def __init__(self,*a,**kw):pass
            def get_scores(self,q):return np.linspace(0,1,n)
        b=SimpleNamespace(chunks=chunks,embedding=Mock(),matrix=np.linspace(1,0,n,dtype=np.float32).reshape(n,1),
                          reranker=Mock(),count=lambda s:len(s.split()))
        b.embedding.encode.return_value=np.array([1.0],dtype=np.float32)
        b.reranker.predict.side_effect=lambda pairs:np.arange(len(pairs),dtype=float)
        with patch.dict(sys.modules,{"rank_bm25":SimpleNamespace(BM25Okapi=BM)}):
            r=TitleRetriever(b);out=r.retrieve("What is tagging coverage in KPI glossary?")
        ids=list(dict.fromkeys(out["semantic"]+out["bm25"]+out["heading"]))
        expected=reranker_inputs(chunks,build_chunk_metadata(chunks),ids,"title")
        self.assertEqual([x[1] for x in b.reranker.predict.call_args.args[0]],expected)
        self.assertNotIn("Document title:",out["context"])
        self.assertLessEqual(out["context_tokens"],404);self.assertLessEqual(len(out["top_results"]),4)
        artifact={"candidate_indices":ids,"semantic_scores":list(np.linspace(1,0,n)),"bm25_scores":list(np.linspace(0,1,n))}
        h=object.__new__(RetrievalArtifacts);h.chunks=chunks;h.count=b.count
        from operator_runtime.geo_candidate import format_context
        h.format_context=format_context
        ranked=h.ranked(artifact,np.arange(len(ids),dtype=float))
        selected=h.select(artifact,ranked,budget=404,final_context_k=4)
        self.assertEqual(out["context"],selected["context"])
        self.assertEqual([p["index"] for p in out["top_results"]],selected["selected_indices"])

class OperatorTests(unittest.TestCase):
    def setUp(self):
        f=fixture.EngineTests();f.setUp();self.addCleanup(f.doCleanups)
        from operator_runtime.analytical_engine import AnalyticalEngine
        self.engine=AnalyticalEngine(f.root);self.g=port(plan());self.j=port(PASS)
        self.fg=port(plan());self.fj=port(PASS)
        self.rg=port('{"points":[{"text":"Allocate to owners.","source_ids":["S1"]}]}');self.rj=port(PASS)
        self.retriever=Mock()
        self.retriever.retrieve.return_value={"top_results":[{"filename":"policy.md","chunk_id":"1","text":"Allocate to owners."}]}
        self.retriever.count.return_value=20
        def ports(client,model,cap):return (self.g,self.j) if model==PRIMARY else (self.fg,self.fj)
        self.op=FinOpsOperatorV3(catalog=self.engine.local,engine=self.engine,retriever=self.retriever,
            understanding_runner=lambda q,p,c,cap:run_cascade(q,p,c,cap,None,port_factory=ports),
            response_ports=lambda:(self.rg,self.rj))
    def test_primary_analytical(self):
        r=self.op.run(Q,SEL);self.assertEqual(r["cascade_selected"],"primary")
        self.assertEqual(r["result"]["status"],"released");self.assertIn("37.50 USD",r["result"]["answer"])
        self.fg.assert_not_called();self.retriever.retrieve.assert_not_called()
    def test_fallback_analytical(self):
        self.j.return_value=REVISE
        r=self.op.run(Q,SEL);self.assertEqual(r["cascade_selected"],"fallback")
        self.assertEqual(r["result"]["status"],"released");self.assertEqual(self.j.call_count,2)
    def test_double_reject_never_execute(self):
        self.j.return_value=self.fj.return_value=REVISE;self.op.engine=Mock()
        r=self.op.run(Q,SEL);self.assertEqual(r["result"]["block_stage"],"query_understanding")
        self.op.engine.execute_validated.assert_not_called();self.rj.assert_not_called()
    def test_hybrid(self):
        q="Calculate product actual cost. What is allocation policy?"
        self.g.return_value=plan("hybrid",q)
        r=self.op.run(q,SEL);self.assertEqual(r["result"]["status"],"released")
        self.assertIn("[S1]",r["result"]["answer"]);self.assertIn("37.50 USD",r["result"]["answer"])
    def test_clarify_no_execution(self):
        self.g.return_value=json.dumps({"behavior":"clarify","route":None,"analytical_tasks":[],"knowledge_questions":[],"user_message":"Which scope?"})
        self.op.engine=Mock()
        r=self.op.run("Cost?",SEL);self.assertEqual(r["result"]["behavior"],"clarify")
        self.op.engine.execute_validated.assert_not_called();self.retriever.retrieve.assert_not_called()
    def test_response_gate_not_bypassed(self):
        self.rj.return_value=REVISE
        self.assertEqual(self.op.run(Q,SEL)["result"]["block_stage"],"response_gate")
    def test_review_template_pending(self):
        c=dict(case_id="GEO2-DEV-A01",category="analytical",question=Q,selection=SEL,expected_behavior="answer",
               expected_route="analytical",expected_claims=[],expected_passages=[],expected_behavior_requirements=[],prohibited=[],rubric=[])
        r=review_row(c,{"trace":self.op.run(Q,SEL)})
        self.assertTrue(all(v is None for v in r["labels"].values()))
if __name__=="__main__":unittest.main()
