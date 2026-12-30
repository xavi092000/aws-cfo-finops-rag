import unittest
from operator_runtime.geo_candidate import split_hybrid,guard,limit_context,load_corpus,GeoPipeline
class FakeLegacy:
    OPENAI_MODEL="fake"
    def classify_question(self,q):return "general"
class FakeRetriever:
    def retrieve(self,q):
        return {"query":q,"top_results":[{"filename":"policy.md","chunk_id":"1","text":"Policy"}],
                "context":"Policy","context_tokens":1}
class GeoTests(unittest.TestCase):
    def test_corpus_hash(self):self.assertEqual(len(load_corpus()),63)
    def test_split(self):self.assertEqual(split_hybrid("How much did we spend? Separately, what are the criteria?"),("How much did we spend?","What are the criteria?"))
    def test_guard(self):
        self.assertEqual(guard("What are Azure costs?")[1],"abstain")
        self.assertEqual(guard("Is our spending healthy?")[1],"clarify")
        self.assertIsNone(guard("What criteria indicate healthy spending?"))
    def test_budget(self):
        rows=[{"filename":"x","chunk_id":str(i),"text":"word "*100} for i in range(7)]
        self.assertLessEqual(len(limit_context(rows,lambda s:len(s.split()))),4)
    def test_injected_generation(self):
        p=GeoPipeline(FakeLegacy(),FakeRetriever(),lambda q,c,m:"Policy answer")
        r=p({},"Explain policy")
        self.assertEqual(r["route"],"general")
        self.assertEqual(r["answer"],"Policy answer")
        self.assertEqual(r["top_results"][0]["filename"],"policy.md")
    def test_guard_avoids_models(self):
        p=GeoPipeline()
        self.assertEqual(p({},"What are Azure costs?")["behavior"],"abstain")
        self.assertIsNone(p.legacy)
if __name__=="__main__":unittest.main()
