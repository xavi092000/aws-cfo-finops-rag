import csv
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from operator_runtime.analytical_engine import AnalyticalEngine, AnalyticalError, claim_key
from operator_runtime.query_catalog import FILES, CatalogError
from operator_runtime.query_understanding import Period
from evaluations.analytical_engine_benchmark import score

class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.period=Period(mode="weeks",weeks=[3])
        self.rows={k:[] for k in FILES}
        for w,day,scale in [(3,"2025-01-13",1),(4,"2025-01-20",2)]:
            for scope,records in [("products",[("App","Dev","EC2",10),("App","Dev","S3",20),("Other","Ops","EC2",4)]),
                                  ("internal",[(None,"Dev","EC2",2),(None,"Ops","S3",4)])]:
                budgets=set()
                for prod,div,svc,usage in records:
                    r={"date":day,"day":"Monday","week":str(w),"month":"Month 1",
                       "division":div,"service":svc,"usage_value":str(usage*scale),"usage_unit":"units"}
                    if prod: r["product"]=prod
                    self.rows[scope].append(r)
                    if (prod,div) not in budgets:
                        b={"Date":day,"Day":"Monday","Week":str(w),"Month":"Month 1","Division":div,
                          "Actual Cost ($)":"9999","Allocated Budget ($)":"10,00","Variance ($)":"9999"}
                        if prod: b["Product"]=prod
                        self.rows[scope+"_budget"].append(b);budgets.add((prod,div))
        self.rows["pricing"]=[{"service":"EC2","usage_unit":"units","unit_price_usd":"2.5"},
                              {"service":"S3","usage_unit":"units","unit_price_usd":"0.125"}]
        self.write()
    def write(self):
        for key,records in self.rows.items():
            name,sep,headers=FILES[key]
            with (self.root/name).open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=headers,delimiter=sep);writer.writeheader();writer.writerows(records)
    def task(self,scope="products",op="aggregate",metrics=None,**kw):
        return {"dataset":scope,"operation":op,"period":self.period.model_dump(),
                 "metrics":metrics or ["actual_cost"],**kw}
    def plan(self,*tasks,knowledge=None):
        return {"behavior":"answer","route":"hybrid" if knowledge else "analytical",
                "analytical_tasks":list(tasks),"knowledge_questions":knowledge or []}
    def execute(self,*tasks,knowledge=None):
        return AnalyticalEngine(self.root).execute_plan(self.plan(*tasks,knowledge=knowledge),self.period)
    def values(self,*tasks):
        return [c["value"] for c in self.execute(*tasks)["claims"]]
    def test_scopes(self):
        self.assertEqual(self.values(self.task(),self.task("internal")),["37.50","5.50"])
    def test_filter(self):
        self.assertEqual(self.values(self.task(filters={"product":"App","division":"Dev"})),["27.50"])
    def test_budget(self):
        self.assertEqual(self.values(self.task(metrics=["actual_cost","allocated_budget","variance_usd","variance_pct"],budget_source="daily")),
                         ["37.50","20.00","17.50","87.50"])
    def test_negative_variance(self):
        self.assertEqual(self.values(self.task("internal",metrics=["variance_usd","variance_pct"],budget_source="daily")),["-14.50","-72.50"])
    def test_rank(self):
        r=self.execute(self.task(op="rank",group_by="service",sort="desc",limit=2))["claims"]
        self.assertEqual([(x["entity"],x["rank"],x["value"]) for x in r],[({"service":"EC2"},1,"35.00"),({"service":"S3"},2,"2.50")])
    def test_lowest(self):
        self.assertEqual(self.values(self.task(op="rank",group_by="product",sort="asc",limit=1)),["10.00"])
    def test_rank_insufficient(self):
        with self.assertRaises(AnalyticalError): self.execute(self.task(op="rank",group_by="service",sort="desc",limit=3))
    def test_share(self):
        r=self.execute(self.task(op="share",metrics=["cost_share_pct"],filters={"service":"EC2"},denominator="dataset_total"))["claims"]
        self.assertEqual([x["value"] for x in r],["35.00","37.50","93.33"])
        self.assertEqual(r[1]["entity"],{})
    def test_share_dedup(self):
        self.assertEqual(len(self.execute(self.task(),self.task(op="share",metrics=["cost_share_pct"],filters={"service":"EC2"},denominator="dataset_total"))["claims"]),3)
    def test_compare(self):
        self.period=Period(mode="weeks",weeks=[3,4])
        t=self.task(op="compare",metrics=["actual_cost","actual_cost_change","actual_cost_change_pct"],baseline_week=3,comparison_week=4)
        r=self.execute(t)["claims"]
        self.assertEqual([x["value"] for x in r],["37.50","75.00","37.50","100.00"])
        self.assertEqual([x["period"] for x in r],["Week 3","Week 4","Week 3 and Week 4","Week 3 and Week 4"])
    def test_zero_denominator(self):
        for r in self.rows["products"]:
            if r["week"]=="3":r["usage_value"]="0"
        self.write()
        with self.assertRaises(AnalyticalError):
            self.execute(self.task(op="share",metrics=["cost_share_pct"],filters={"service":"EC2"},denominator="dataset_total"))
    def test_day(self):
        self.period=Period(mode="days",week=3,day_labels=["Monday"])
        self.assertEqual(self.execute(self.task())["claims"][0]["period"],"Week 3 Monday")
    def test_month(self):
        from datetime import date, timedelta
        for scope in ("products","internal","products_budget","internal_budget"):
            week="Week" if scope.endswith("_budget") else "week"
            day="Date" if scope.endswith("_budget") else "date"
            rows=[r for r in self.rows[scope] if r[week]=="3"]
            self.rows[scope]=[{**r,week:str(w),day:(date(2025,1,1)+timedelta(days=7*(w-1))).isoformat()} for w in range(1,5) for r in rows]
        self.write()
        self.period=Period(mode="months",monthly_block="A")
        c=self.execute(self.task())["claims"][0]
        self.assertEqual((c["period"],c["value"]),("Month 1","150.00"))
    def test_wrong_period(self):
        t=self.task();t["period"]=Period(mode="weeks",weeks=[4]).model_dump()
        with self.assertRaises(AnalyticalError):self.execute(t)
    def test_missing_intersection(self):
        with self.assertRaises(AnalyticalError):self.execute(self.task(filters={"product":"App","division":"Ops"}))
    def test_wrong_scope(self):
        with self.assertRaises(AnalyticalError):self.execute(self.task("internal",filters={"product":"App"}))
    def test_duplicate_usage(self):
        self.rows["products"].append(self.rows["products"][0]);self.write()
        with self.assertRaises(AnalyticalError):self.execute(self.task())
    def test_duplicate_budget(self):
        self.rows["products_budget"].append(self.rows["products_budget"][0]);self.write()
        with self.assertRaises(AnalyticalError):self.execute(self.task(metrics=["allocated_budget"],budget_source="daily"))
    def test_missing_budget(self):
        self.rows["products_budget"].pop(0);self.write()
        with self.assertRaises(AnalyticalError):self.execute(self.task(metrics=["allocated_budget"],budget_source="daily"))
    def test_unknown_price(self):
        self.rows["pricing"].pop();self.write()
        with self.assertRaises(CatalogError):self.execute(self.task())
    def test_hybrid(self):
        r=self.execute(self.task(),knowledge=["What is policy?"])
        self.assertEqual(r["pending_knowledge_questions"],["What is policy?"])
        self.assertEqual(r["status"],"analytical_complete")
    def test_gate(self):
        e=AnalyticalEngine(self.root)
        with self.assertRaises(AnalyticalError):e.execute_validated({"status":"blocked","plan":self.plan(self.task())},self.period)
        r=e.execute_validated({"status":"validated","behavior":"answer","executable":True,"plan":self.plan(self.task())},self.period)
        self.assertEqual(r["claims"][0]["value"],"37.50")
    def test_score_binding(self):
        c=self.execute(self.task())["claims"][0]
        ref={**c,"value":37.54,"tolerance":0.05}
        self.assertEqual(score([c],[ref])["status"],"pass")
        self.assertEqual(score([{**c,"scope":"internal"}],[ref])["status"],"fail")
        self.assertEqual(score([c],[{**ref,"value":37.56}])["status"],"fail")
        self.assertEqual(score([c,{**c,"period":"Week 4"}],[ref])["status"],"fail")

if __name__=="__main__":unittest.main()
