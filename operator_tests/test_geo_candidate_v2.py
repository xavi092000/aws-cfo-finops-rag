import unittest
from unittest.mock import Mock
import numpy as np
import pandas as pd
from operator_runtime.geo_candidate import (
    CONTEXT_BUDGET, GeoPipeline, Retriever, explicit_actual_ranking,
    named_document_facets, ranked_actual_cost,
)

PRODUCT_INTENT=dict(metric="Actual Cost", scope="products", dimension="product",
                    share=False,total=False,ranking=True)
QUESTION="For Week 11, which three products had the highest product actual cost? List each product's name and actual cost in descending rank order."

class ExplicitRankTests(unittest.TestCase):
    def test_word_count(self):
        self.assertEqual(explicit_actual_ranking(QUESTION,PRODUCT_INTENT),(3,"Product",False))
    def test_digit_lowest(self):
        self.assertEqual(explicit_actual_ranking("Which 2 products had the lowest actual cost?",PRODUCT_INTENT),(2,"Product",True))
    def test_no_match_other_metrics_or_scope(self):
        for override in (dict(metric="Variance"),dict(share=True),dict(total=True),dict(scope="division"),dict(dimension="service")):
            self.assertIsNone(explicit_actual_ranking(QUESTION,{**PRODUCT_INTENT,**override}))
        self.assertIsNone(explicit_actual_ranking("Which product had the highest actual cost?",PRODUCT_INTENT))
    def test_actual_cost_grouping_and_order(self):
        rows=pd.DataFrame({"Product":["A","B","A","C","D",None,"DATA_NOT_AVAILABLE"],
                           "Actual Cost":[100,210,150,180,70,999,999]})
        formatter=lambda x:f"${x:,.2f}"
        answer=ranked_actual_cost(rows,3,"Product",False,formatter)
        self.assertEqual(answer.splitlines()[1:],["1. A: $250.00","2. B: $210.00","3. C: $180.00"])
        self.assertIn("1. D: $70.00",ranked_actual_cost(rows,2,"Product",True,formatter))
    def test_insufficient_entities_not_fabricated(self):
        rows=pd.DataFrame({"Product":["A"],"Actual Cost":[10]})
        self.assertIn("Only 1",ranked_actual_cost(rows,3,"Product",False,str))
    def test_candidate_uses_selected_product_scope(self):
        legacy=Mock()
        div=pd.DataFrame({"Division":["Internal"],"Actual Cost":[99999]})
        prod=pd.DataFrame({"Product":["A","B","C","D","A"],"Actual Cost":[100,210,180,70,150]})
        legacy.load_selected_period_data.return_value=(div,prod)
        legacy.load_selected_period_daily_spend.return_value=(None,None)
        legacy.parse_analytical_intent.return_value=PRODUCT_INTENT
        legacy.get_scope_dataset.side_effect=lambda scope,p,d:p if scope=="products" else d
        legacy.standardize_columns.side_effect=lambda x:x
        legacy.format_currency.side_effect=lambda x:f"${x:,.2f}"
        answer=GeoPipeline(legacy=legacy).analytical({"weeks":[11]},QUESTION)
        self.assertEqual(answer.splitlines()[1:],["1. A: $250.00","2. B: $210.00","3. C: $180.00"])
        legacy.answer_analytical_question.assert_not_called()

CHUNKS=[
    {"filename":"policy.md","chunk_id":"1","text":"# Example Policy\n\nRules for assignment."},
    {"filename":"policy.md","chunk_id":"2","text":"Exceptions and deadlines."},
    {"filename":"policy.md","chunk_id":"3","text":"Background and examples."},
    {"filename":"other.md","chunk_id":"1","text":"# Other Policy\n\nOther deadlines."},
]
MULTI="According to Example Policy, what assignment rules apply, which exceptions are allowed, and by when is remediation required?"
def lexical(words):
    if "exceptions" in words or "remediation" in words:return np.array([1,8,2,10])
    return np.array([8,2,3,1])

class FacetTests(unittest.TestCase):
    def test_explicit_named_document_multipart(self):
        self.assertEqual(named_document_facets(MULTI,CHUNKS,lexical),("policy.md",[0,1]))
    def test_ordinary_query_unchanged(self):
        for question in ["Explain Example Policy.","What rules apply, and what deadlines apply?","Compare Example Policy and Other Policy, what rules apply, and what deadlines apply?"]:
            self.assertEqual(named_document_facets(question,CHUNKS,lexical),(None,[]))
    def retriever(self):
        # Inject models/lexical scores; no model load/tokenizer download.
        r=Retriever.__new__(Retriever)
        r.chunks=CHUNKS
        r.embedding=Mock()
        r.embedding.encode.return_value=np.array([1.0],dtype=np.float32)
        r.matrix=np.array([[.1],[.2],[.9],[.8]],dtype=np.float32)
        r.bm25=Mock()
        r.bm25.get_scores.side_effect=lexical
        r.reranker=Mock()
        # The original reranker prefers the irrelevant background/other doc.
        r.reranker.predict.side_effect=lambda pairs:[10 if "Background" in txt else 9 if "Other" in txt else 1 for _,txt in pairs]
        r.count=lambda txt:len(txt.split())*6
        return r
    def test_facet_priority_and_budget(self):
        r=self.retriever()
        out=r.retrieve(MULTI)
        self.assertEqual([c["index"] for c in out["top_results"]][:2],[0,1])
        self.assertTrue(all(c["filename"]=="policy.md" for c in out["top_results"]))
        self.assertEqual(out["facet_candidates"],[0,1])
        self.assertLessEqual(out["context_tokens"],CONTEXT_BUDGET)
    def test_ordinary_rerank_retains_order(self):
        out=self.retriever().retrieve("What is FinOps?")
        self.assertEqual(out["top_results"][0]["index"],2)

if __name__=="__main__":unittest.main()
