import unittest
from operator_runtime.knowledge_retrieval import execute_knowledge
from operator_runtime.geo_candidate import format_context
from evaluations.knowledge_retrieval_replay import coverage

def gate(questions):
    return {"status":"validated","behavior":"answer","executable":True,
            "plan":{"behavior":"answer","route":"general","knowledge_questions":questions,"analytical_tasks":[]}}
def chunk(i,text="evidence"):
    return {"filename":"policy.md","chunk_id":str(i),"text":text}
class FakeRetriever:
    def __init__(self,results):self.results=results;self.calls=[]
    def count(self,text):return len(text.split())
    def retrieve(self,q):
        self.calls.append(q)
        return {"query":q,"top_results":self.results[q]}
class KnowledgeTests(unittest.TestCase):
    def test_single_preserved(self):
        rows=[chunk(1),chunk(2)]
        r=FakeRetriever({"q":rows})
        out=execute_knowledge(gate(["q"]),r)
        self.assertEqual(out["top_results"],rows)
        self.assertEqual(r.calls,["q"])
        self.assertEqual(out["context"],format_context(rows))
    def test_multiple_dedup_and_cap(self):
        r=FakeRetriever({"one two":[chunk(1),chunk(2)],"one":[chunk(1),chunk(3)],"two":[chunk(4),chunk(5)]})
        out=execute_knowledge(gate(["one","two"]),r)
        self.assertEqual([x["chunk_id"] for x in out["top_results"]],["1","4","2","3"])
        self.assertEqual(r.calls,["one two","one","two"])
    def test_budget(self):
        r=FakeRetriever({"one two":[chunk(1,"word "*380)],"one":[chunk(2,"word "*100)],"two":[chunk(3,"word "*10)]})
        out=execute_knowledge(gate(["one","two"]),r)
        self.assertLessEqual(out["context_tokens"],404)
        self.assertEqual([x["chunk_id"] for x in out["top_results"]],["1","3"])
    def test_block(self):
        r=FakeRetriever({})
        g=gate(["q"]);g["status"]="blocked"
        with self.assertRaises(ValueError):execute_knowledge(g,r)
        self.assertEqual(r.calls,[])
    def test_no_context(self):
        r=FakeRetriever({"q":[]})
        self.assertEqual(execute_knowledge(gate(["q"]),r)["status"],"insufficient_evidence")
    def test_source_binding(self):
        labels=[{"source_file":"data/general_questions/policy.md","required_passages":["exact evidence"]}]
        self.assertEqual(coverage(labels,[chunk(1,"Exact    evidence")])["recall"],1)
        self.assertEqual(coverage(labels,[{"filename":"other.md","chunk_id":"1","text":"exact evidence"}])["recall"],0)
        self.assertEqual(coverage(labels,[chunk(1,"policy")])["recall"],0)
    def test_no_cross_chunk_phrase(self):
        labels=[{"source_file":"policy.md","required_passages":["exact evidence"]}]
        self.assertEqual(coverage(labels,[chunk(1,"exact"),chunk(2,"evidence")])["recall"],0)
if __name__=="__main__":unittest.main()
