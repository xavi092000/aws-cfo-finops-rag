from collections import Counter
from datetime import date,timedelta
from decimal import Decimal
import csv
from pathlib import Path
import random
import tempfile
import unittest
from evaluations import geo2_benchmark as g

def fixture():
    data={"products":[],"internal":[]};budgets={"products":[],"internal":[]}
    # 82-day fictitious fixture, five divisions/products and eight service
    # price labels. This is not the user's actual cost dataset.
    for i in range(82):
        day=date(2025,1,1)+timedelta(days=i)
        w=1 if i<5 else 2+(i-5)//7
        m=1 if i<26 else (2 if i<54 else 3)
        base={"date":day.isoformat(),"week":f"Week {w}","month":f"Month {m}","day":day.strftime("%A")}
        for a in range(5):
            for b in range(5):
                leaf=Decimal(0)
                for k in range(3):
                    n=(a+b+k)%8;cost=Decimal(10+i+a*2+b+k)
                    data["products"].append({**base,"product":f"P{a}","division":f"D{b}","service":f"S{n}","cost":cost,"usage_value":str(cost),"usage_unit":"unit"})
                    leaf+=cost
                budgets["products"].append({"Date":base["date"],"Product":f"P{a}","Division":f"D{b}","Week":base["week"],"Day":base["day"],"Allocated Budget ($)":leaf+Decimal(2),"Actual Cost ($)":leaf,"Variance ($)":Decimal(-2)})
        for b in range(5):
            leaf=Decimal(0)
            for k in range(2):
                n=(b*2+k)%8;cost=Decimal(4+i+b+k)
                data["internal"].append({**base,"division":f"D{b}","service":f"S{n}","cost":cost,"usage_value":str(cost),"usage_unit":"unit"})
                leaf+=cost
            budgets["internal"].append({"Date":base["date"],"Division":f"D{b}","Week":base["week"],"Day":base["day"],"Allocated Budget ($)":leaf+Decimal(1),"Actual Cost ($)":leaf,"Variance ($)":Decimal(-1)})
    return data,budgets

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data,cls.budgets=fixture()
    def test_full_120_cases_schema_split_and_passages(self):
        result=g.build(g.ROOT,self.data,self.budgets,random.Random(42))
        self.assertEqual({s:len(rows) for s,rows in result.items()},{"development":80,"held_out":40})
        for split,rows in result.items():
            self.assertEqual(Counter(c["category"] for c in rows),g.COUNTS[split])
            self.assertEqual(len({c["family"] for c in rows if c["category"]=="analytical"}),12)
        self.assertEqual(sum(len(c["expected_passages"]) for rows in result.values() for c in rows),48)
    def test_different_random_splits(self):
        a=g.build(g.ROOT,self.data,self.budgets,random.Random(42))
        b=g.build(g.ROOT,self.data,self.budgets,random.Random(9))
        self.assertNotEqual({c["question"] for c in a["held_out"]},{c["question"] for c in b["held_out"]})
    def test_two_scopes_do_not_double_count(self):
        c=g.analytical_case("scope_totals",0,self.data,self.budgets)
        claims=c["expected_claims"];self.assertEqual([x["scope"] for x in claims],["products","internal"])
        # Week 2 product: 7 days, 75 rows/day. Mean cost = 10+8+4+2+1=25.
        self.assertEqual(claims[0]["value"],13125.0)
    def test_period_comparison_correct(self):
        c=g.analytical_case("product_week_change",0,self.data,self.budgets)
        values={x["metric"]:x["value"] for x in c["expected_claims"]}
        self.assertEqual(values["actual_cost_change"],3675.0)
        self.assertEqual(values["actual_cost_change_pct"],28.0)
        self.assertEqual(c["selection"]["weeks"],[2,3])
    def test_budget_uses_daily_records(self):
        c=g.analytical_case("daily_product_budget",0,self.data,self.budgets)
        values={x["metric"]:x["value"] for x in c["expected_claims"]}
        self.assertEqual(values["budget_variance"],-50.0)
        self.assertEqual(c["reference_computation"]["row_counts"]["budget"],25)
    def test_rank_grouping(self):
        c=g.analytical_case("top_products",0,self.data,self.budgets)
        self.assertEqual([x["entity"]["product"] for x in c["expected_claims"]],["P4","P3"])
        self.assertEqual([x["rank"] for x in c["expected_claims"]],[1,2])
    def test_intersection(self):
        c=g.analytical_case("product_division_filter",0,self.data,self.budgets)
        self.assertEqual(c["reference_computation"]["row_counts"]["matched"],21)
        self.assertEqual(c["expected_claims"][0]["entity"],{"product":"P0","division":"D0"})
    def test_local_csv_load_full_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"data").mkdir()
            def write(p,rows,delimiter=","):
                with (root/p).open("w",newline="",encoding="utf-8") as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=delimiter);w.writeheader();w.writerows(rows)
            write(g.PRICING,[{"service":f"S{i}","usage_unit":"unit","unit_price_usd":"1"} for i in range(8)])
            for k,rows in self.data.items():
                write(g.USAGE[k],[{a:b for a,b in r.items() if a!="cost"} for r in rows])
                write(g.BUDGET[k],self.budgets[k],";")
            data,b=g.read_data(root)
            self.assertEqual(len(data["products"]),6150)
            self.assertEqual(len(data["internal"]),820)
            self.assertEqual(len(b["products"]),2050)
    def test_zero_denominator_rejected(self):
        with self.assertRaises(ValueError):g.percent(Decimal(1),Decimal(0))

if __name__=="__main__":unittest.main()
