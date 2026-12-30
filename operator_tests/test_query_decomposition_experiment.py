import unittest
from evaluations.query_decomposition_experiment import knowledge_query, compare_rows

class QueryDecompositionTests(unittest.TestCase):
    def test_hybrid_explicit_separate(self):
        self.assertEqual(knowledge_query("How much did compute cost? Separately, what rules apply?", "hybrid"), "What rules apply?")
    def test_hybrid_policy_reference_preserved(self):
        self.assertEqual(knowledge_query("Which team paid most? Under the governance policy, what is required?", "hybrid"), "Under the governance policy, what is required?")
    def test_pure_rag_unchanged(self):
        q = "What are the exceptions? Separately, what is the deadline?"
        self.assertEqual(knowledge_query(q, "knowledge_rag"), q)
    def test_ambiguity_unchanged(self):
        q = "What cost and policy apply together?"
        self.assertEqual(knowledge_query(q, "hybrid"), q)
    def test_grouping(self):
        rows = [{"case_id": "one:o", "evidence": {"coverage": 0}, "context_tokens": 2},
                {"case_id": "one:d", "evidence": {"coverage": 1}, "context_tokens": 3}]
        out = compare_rows(rows, {"one:o": ("one", "original"), "one:d": ("one", "decomposed")})
        self.assertEqual(out["decomposed"]["mean_recall"], 1)
        self.assertEqual(out["decomposed"]["rows"][0]["case_id"], "one")
