import unittest
from unittest.mock import Mock
from evaluations.finops_heldout_final import validate_heldout,execute_case,COUNTS,HELD_SHA

class HeldoutTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for cat,n in COUNTS.items():
            for i in range(n):
                rows.append({"split":"held_out","case_id":f"GEO2-HELD-{cat}-{i:02d}","category":cat})
        return {"schema_version":"2.0.0","split":"held_out","cases":rows}
    def test_cohort(self):
        r=validate_heldout(self.fixture());self.assertEqual(len(r),40)
        self.assertEqual(len(set(x["category"] for x in r[:4])),4)
    def test_development_rejected(self):
        d=self.fixture();d["split"]="development"
        with self.assertRaises(ValueError):validate_heldout(d)
    def test_duplicate_rejected(self):
        d=self.fixture();d["cases"][1]["case_id"]=d["cases"][0]["case_id"]
        with self.assertRaises(ValueError):validate_heldout(d)
    def test_incomplete_rejected(self):
        d=self.fixture();d["cases"].pop()
        with self.assertRaises(ValueError):validate_heldout(d)
    def test_runtime_never_receives_references(self):
        op=Mock();op.run.return_value={"result":{"status":"blocked"}}
        c={"case_id":"GEO2-HELD-A01","question":"Example","selection":{"mode":"weeks","weeks":[3]},"expected_claims":["SECRET"]}
        raw=execute_case(op,c)
        op.run.assert_called_once_with(c["question"],c["selection"])
        self.assertNotIn("SECRET",str(raw))
    def test_hash_commitment(self):
        self.assertEqual(len(HELD_SHA),64);self.assertTrue(HELD_SHA.startswith("3c125ed129731a6d"))
if __name__=="__main__":unittest.main()
