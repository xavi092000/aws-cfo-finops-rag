"""Deterministic financial executor. No model, SQL generation, network or reference data."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation, localcontext
from datetime import date
from operator_runtime.query_catalog import LocalCatalog, CatalogError, FILES, DIMS, selected
from operator_runtime.query_understanding import Understanding, Period

ZERO = Decimal(0)
METRIC_NAMES = {"variance_usd":"budget_variance", "variance_pct":"budget_variance_pct",
                "cost_share_pct":"share_of_actual_cost"}

class AnalyticalError(ValueError):
    pass

def number(raw, money=False):
    if money:
        raw=raw.replace("\u00a0","").replace(" ","").replace("$","")
        if "," in raw and "." not in raw:
            raw=raw.replace(",",".")
    try:
        v=Decimal(raw)
    except (InvalidOperation,ValueError,TypeError):
        raise AnalyticalError("invalid numeric input") from None
    if not v.is_finite() or v<0:
        raise AnalyticalError("invalid nonnegative numeric input")
    return v

def label(p):
    if p.mode=="weeks": return " and ".join(f"Week {w}" for w in p.weeks)
    if p.mode=="days": return f"Week {p.week} "+"/".join(p.day_labels)
    return f"Month {'ABC'.index(p.monthly_block)+1}"

def pct(n,d):
    if d==0: raise AnalyticalError("zero denominator")
    return n/d*100

def total(rows):
    if not rows: raise AnalyticalError("no matching usage rows")
    return sum((cost for _,_,cost in rows),ZERO)

def claim_key(c):
    return (c["metric"],c["scope"],c["period"],tuple(sorted(c["entity"].items())),c["unit"],c["rank"])

class AnalyticalEngine:
    def __init__(self,data_dir):
        self.local=LocalCatalog(data_dir)
        self.prices={}
        for r in self.local.rows["pricing"]:
            k=(r["service"],r["usage_unit"])
            p=number(r["unit_price_usd"])
            if k in self.prices and self.prices[k]!=p:
                raise AnalyticalError("conflicting price")
            self.prices[k]=p

    def _usage(self,scope,period):
        result=[]; seen=set()
        for r,w in zip(self.local.rows[scope],self.local.weeks[scope]):
            if not selected(r,period,w): continue
            try: date.fromisoformat(r["date"])
            except ValueError: raise AnalyticalError("invalid usage date") from None
            key=(r["date"],*(r[d] for d in DIMS[scope]))
            if key in seen: raise AnalyticalError("duplicate usage leaf")
            seen.add(key)
            price=self.prices.get((r["service"],r["usage_unit"]))
            if price is None: raise AnalyticalError("missing price")
            result.append((r,w,number(r["usage_value"])*price))
        if not result: raise AnalyticalError("empty selected usage")
        return result

    def _budget(self,scope,period,rows):
        dims=[d for d in DIMS[scope] if d!="service"]
        keys={(r["date"],*(r[d] for d in dims)) for r,_,_ in rows}
        dates={k[0] for k in keys}
        source=scope+"_budget"; seen=set(); amount=ZERO
        for r,w in zip(self.local.rows[source],self.local.weeks[source]):
            if r["date"] not in dates:
                if selected(r,period,w): raise AnalyticalError("budget date has no selected usage")
                continue
            if not selected(r,period,w): raise AnalyticalError("budget calendar mismatch")
            key=(r["date"],*(r[d] for d in dims))
            if key in seen: raise AnalyticalError("duplicate daily budget leaf")
            seen.add(key)
            amount+=number(r["allocated budget ($)"],money=True)
        if seen!=keys: raise AnalyticalError("daily budget coverage mismatch")
        return amount,len(seen)

    def execute_validated(self,gate,selection):
        """Production entry: accept only an answer approved by the QU gate."""
        if not isinstance(gate,dict) or gate.get("status")!="validated" or gate.get("executable") is not True or gate.get("behavior")!="answer":
            raise AnalyticalError("query understanding gate did not authorize execution")
        return self.execute_plan(gate.get("plan"),selection)

    def execute_plan(self,plan,selection):
        """Trusted direct entry for offline oracle evaluation; not a semantic gate."""
        # Revalidate even model objects: list/dict members can be mutated.
        if isinstance(plan,Understanding): plan=plan.model_dump(mode="python")
        if isinstance(selection,Period): selection=selection.model_dump(mode="python")
        plan=Understanding.model_validate(plan); selection=Period.model_validate(selection)
        if plan.behavior!="answer" or not plan.analytical_tasks:
            raise AnalyticalError("no executable analytical tasks")
        catalog,_=self.local.for_period(selection)
        if catalog.errors(plan,selection):
            raise AnalyticalError("plan violates selected period or catalog")
        with localcontext() as ctx:
            ctx.prec=40
            return self._execute(plan,selection)

    def _execute(self,plan,selection):
        claims={}; evidence=[]; cache={}
        for index,t in enumerate(plan.analytical_tasks):
            scope=t.dataset; period=label(t.period)
            if scope not in cache: cache[scope]=self._usage(scope,selection)
            all_rows=cache[scope]
            rows=[x for x in all_rows if all(x[0].get(k)==v for k,v in t.filters.items())]
            actual=total(rows)
            ev={"task_index":index,"operation":t.operation,"scope":scope,"period":period,
                "filters":dict(t.filters),"selected_usage_rows":len(all_rows),"matched_usage_rows":len(rows),
                "sources":["data/"+FILES[scope][0],"data/"+FILES["pricing"][0]]}
            def emit(metric,value,entity=None,per=period,rank=None):
                m=METRIC_NAMES.get(metric,metric)
                v=format(value.quantize(Decimal("0.01"),rounding=ROUND_HALF_UP),"f")
                c={"metric":m,"scope":scope,"period":per,"entity":dict(t.filters if entity is None else entity),
                   "unit":"percent" if m.endswith("_pct") or m=="share_of_actual_cost" else "USD",
                   "rank":rank,"value":v}
                k=claim_key(c)
                if k in claims and claims[k]!=c: raise AnalyticalError("conflicting output claims")
                claims[k]=c
            if t.operation=="aggregate":
                vals={"actual_cost":actual}
                if t.budget_source:
                    budget,n=self._budget(scope,selection,all_rows)
                    ev["budget_rows"]=n
                    ev["sources"].append("data/"+FILES[scope+"_budget"][0])
                    vals.update(allocated_budget=budget,variance_usd=actual-budget)
                    if "variance_pct" in t.metrics: vals["variance_pct"]=pct(actual-budget,budget)
                for m in t.metrics: emit(m,vals[m])
            elif t.operation=="rank":
                grouped=defaultdict(Decimal)
                for r,_,cost in rows: grouped[r[t.group_by]]+=cost
                if len(grouped)<t.limit: raise AnalyticalError("insufficient ranking entities")
                ordered=sorted(grouped.items(),key=lambda x:(x[1] if t.sort=="asc" else -x[1],x[0]))
                for rank,(name,value) in enumerate(ordered[:t.limit],1):
                    emit("actual_cost",value,{**t.filters,t.group_by:name},rank=rank)
            elif t.operation=="compare":
                earlier=total([r for r in rows if r[1]==t.baseline_week])
                later=total([r for r in rows if r[1]==t.comparison_week])
                if "actual_cost" in t.metrics:
                    emit("actual_cost",earlier,per=f"Week {t.baseline_week}")
                    emit("actual_cost",later,per=f"Week {t.comparison_week}")
                compare_label=f"Week {t.baseline_week} and Week {t.comparison_week}"
                if "actual_cost_change" in t.metrics: emit("actual_cost_change",later-earlier,per=compare_label)
                if "actual_cost_change_pct" in t.metrics: emit("actual_cost_change_pct",pct(later-earlier,earlier),per=compare_label)
            elif t.operation=="share":
                denominator=total(all_rows)
                emit("actual_cost",actual)
                emit("actual_cost",denominator,entity={})
                emit("cost_share_pct",pct(actual,denominator))
            else: raise AnalyticalError("unsupported operation")
            evidence.append(ev)
        return {"status":"analytical_complete","route":plan.route,"claims":list(claims.values()),
                "evidence":evidence,"pending_knowledge_questions":list(plan.knowledge_questions)}
