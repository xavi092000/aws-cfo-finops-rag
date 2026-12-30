import unittest
from evaluations.knowledge_query_ablation import fuse, original_span, SPANS
from operator_runtime.geo_candidate import format_context

def row(i,text="test"):
    return {"filename":"policy.md","chunk_id":str(i),"text":text}
def count(text):return len(text.split())
class AblationTests(unittest.TestCase):
    def test_consensus_first(self):
        r=fuse([row(1),row(2)],[row(3),row(2)],count)
        self.assertEqual([x["chunk_id"] for x in r],["2","1","3"])
    def test_cap(self):
        self.assertEqual(len(fuse([row(i) for i in range(5)],[row(i) for i in range(5,10)],count)),4)
    def test_token_cap(self):
        r=fuse([row(1,"a "*380)],[row(2,"b "*300),row(3)],count)
        self.assertLessEqual(count(format_context(r)),404)
        self.assertNotIn("2",[v["chunk_id"] for v in r])
    def test_conflict(self):
        with self.assertRaises(ValueError):fuse([row(1,"a")],[row(1,"b")],count)
    def test_span(self):
        cid="GEO2-DEV-H11";span=SPANS[cid]
        self.assertEqual(original_span({"case_id":cid,"question":span+" Other question."}),span)
        with self.assertRaises(ValueError):original_span({"case_id":cid,"question":"Not this."})
    def test_duplicate(self):
        self.assertEqual(len(fuse([row(1),row(1)],[row(1)],count)),1)
if __name__=="__main__":unittest.main()
