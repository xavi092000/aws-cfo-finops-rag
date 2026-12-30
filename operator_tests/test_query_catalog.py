import csv
from pathlib import Path
import tempfile
import unittest
from operator_runtime.query_catalog import FILES, LocalCatalog, CatalogError, normalize_selection
from operator_runtime.query_understanding import Period
from evaluations.query_understanding_pilot import port

class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        common={"date":"2025-01-13","day":"Monday","week":"Week 3","month":"Month 1",
                "division":"Engineering","service":"EC2","usage_value":"2","usage_unit":"hours"}
        self.rows={
            "products":[{**common,"product":"App"}],
            "internal":[common],
            "pricing":[{"service":"EC2","usage_unit":"hours","unit_price_usd":"0.25"}],
        }
        b={"Date":"2025-01-13","Day":"Monday","Week":"3","Month":"1","Division":"Engineering",
           "Actual Cost ($)":"0,50","Allocated Budget ($)":"1,00"}
        self.rows.update(products_budget=[{**b,"Product":"App"}],internal_budget=[b])
        self.write_all()
    def write_all(self):
        for key, rows in self.rows.items():
            name,sep,headers=FILES[key]
            with (self.root/name).open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=headers,delimiter=sep);w.writeheader();w.writerows(rows)
    def get(self,period=None):
        return LocalCatalog(self.root).for_period(period or Period(mode="weeks",weeks=[3]))
    def test_scope_and_budgets(self):
        cat,m=self.get()
        self.assertEqual(cat.products.dimensions["product"],["App"])
        self.assertNotIn("product",cat.internal.dimensions)
        self.assertTrue(cat.products.budget_daily)
        self.assertEqual(m["internal"]["usage_rows"],1)
    def test_day(self):
        cat,_=self.get(Period(mode="days",week=3,day_labels=["Monday"]))
        self.assertTrue(cat.internal.budget_daily)
    def test_month(self):
        for key in ("products","internal","products_budget","internal_budget"):
            seed=self.rows[key][0]
            field="week" if "week" in seed else "Week"
            self.rows[key]=[{**seed,field:str(w)} for w in range(1,5)]
        self.write_all()
        self.assertTrue(self.get(Period(mode="months",monthly_block="A"))[0].products.budget_daily)
    def test_partial_period(self):
        with self.assertRaises(CatalogError): self.get(Period(mode="weeks",weeks=[3,4]))
    def test_wrong_period(self):
        with self.assertRaises(CatalogError): self.get(Period(mode="weeks",weeks=[4]))
    def test_missing_budget_scope(self):
        self.rows["products_budget"][0]["Product"]="Other";self.write_all()
        cat,m=self.get();self.assertFalse(cat.products.budget_daily);self.assertEqual(m["products"]["missing_budget_keys"],1)
    def test_unpriced(self):
        self.rows["internal"][0]["service"]="Unknown";self.write_all()
        with self.assertRaises(CatalogError): self.get()
    def test_conflicting_price(self):
        self.rows["pricing"].append({**self.rows["pricing"][0],"unit_price_usd":"1"});self.write_all()
        with self.assertRaises(CatalogError): self.get()
    def test_schema(self):
        (self.root/FILES["products"][0]).write_text("bad,header\n1,2\n")
        with self.assertRaises(CatalogError): self.get()
    def test_count(self):
        self.assertEqual(normalize_selection({"mode":"weeks","weeks":[3],"number_of_weeks":1}).weeks,[3])
        with self.assertRaises(CatalogError): normalize_selection({"mode":"weeks","weeks":[3],"number_of_weeks":2})
    def test_port_no_reference(self):
        from types import SimpleNamespace
        calls=[]
        def create(**kwargs):
            calls.append(kwargs);return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        self.assertEqual(port(client,"test-model")("system","payload"),"{}")
        self.assertEqual(calls[0]["model"],"test-model")
        self.assertEqual(calls[0]["messages"][1]["content"],"payload")
if __name__=="__main__": unittest.main()
