"""Read-only catalog adapter for confirmed local CSV schemas.
This validates capabilities, not numerical answers or financial totals.
"""
from __future__ import annotations
import csv
import math
import re
from datetime import date
from pathlib import Path
from operator_runtime.query_understanding import Catalog, DatasetCapabilities, Period

FILES = {
    "products": ("products_usage_84_days.csv", ",", ("date","day","week","month","product","division","service","usage_value","usage_unit")),
    "internal": ("internal_usage_84_days.csv", ",", ("date","day","week","month","division","service","usage_value","usage_unit")),
    "products_budget": ("Products_Daily_Budget.csv", ";", ("Date","Day","Week","Month","Product","Division","Actual Cost ($)","Target Overage vs Budget %","Allocated Budget ($)","Variance ($)","Variance %")),
    "internal_budget": ("Internal_Daily_Budget.csv", ";", ("Date","Day","Week","Month","Division","Actual Cost ($)","Target Overage vs Budget %","Allocated Budget ($)","Variance ($)","Variance %")),
    "pricing": ("aws_pricing.csv", ",", ("service","usage_unit","unit_price_usd","pricing_model","note")),
}
DIMS = {"products": ("product","division","service"), "internal": ("division","service")}
WEEKDAYS = ("Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday")


class CatalogError(ValueError):
    pass


def read_csv(root, key):
    name, delimiter, columns = FILES[key]
    try:
        with (root/name).open(encoding="utf-8-sig", newline="") as f:
            reader=csv.DictReader(f,delimiter=delimiter)
            if set(reader.fieldnames or []) != set(columns) or len(reader.fieldnames or []) != len(columns):
                raise CatalogError(f"{name}: schema mismatch")
            rows=[]
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise CatalogError(f"{name}: malformed row {reader.line_num}")
                rows.append({k.strip().lower():v.strip() for k,v in row.items()})
    except (OSError,UnicodeError,csv.Error) as e:
        raise CatalogError(f"{name}: unreadable ({type(e).__name__})") from None
    if not rows: raise CatalogError(f"{name}: empty")
    return rows


def week_number(value):
    m=re.fullmatch(r"(?:week\s*)?(\d{1,2})(?:\.0)?",value.strip(),re.I)
    if not m or not 1 <= int(m[1]) <= 12:
        raise CatalogError(f"unsupported week label: {value!r}")
    return int(m[1])


def day_name(row):
    value=row["day"].strip().lower()
    for day in WEEKDAYS:
        if value in {day.lower(), day[:3].lower()}:
            return day
    try:
        return WEEKDAYS[date.fromisoformat(row["date"][:10]).weekday()]
    except ValueError:
        raise CatalogError("day label not recognized and date is not ISO") from None


def selected(row, period, week):
    if period.mode == "weeks": return week in period.weeks
    if period.mode == "months": return (week-1)//4 == "ABC".index(period.monthly_block)
    return week == period.week and day_name(row) in period.day_labels


def normalize_selection(raw):
    """Convert existing benchmark selection without passing reference answers."""
    value=dict(raw)
    count=value.pop("number_of_weeks",None)
    value={k:v for k,v in value.items() if v is not None}
    p=Period.model_validate(value)
    if count is not None and (p.mode!="weeks" or type(count) is not int or count!=len(p.weeks)):
        raise CatalogError("inconsistent number_of_weeks")
    return p


def numeric(value):
    try:
        n=float(value)
    except (ValueError,TypeError): raise CatalogError("non-numeric pricing or usage") from None
    if not math.isfinite(n) or n<0: raise CatalogError("invalid pricing or usage")
    return n


class LocalCatalog:
    def __init__(self, root):
        root=Path(root)
        self.rows={k:read_csv(root,k) for k in FILES}
        self.prices={}
        for p in self.rows["pricing"]:
            key=(p["service"],p["usage_unit"])
            if not all(key): raise CatalogError("empty pricing key")
            value=numeric(p["unit_price_usd"])
            if key in self.prices and self.prices[key]!=value:
                raise CatalogError("conflicting pricing key")
            self.prices[key]=value
        self.weeks={k:[week_number(r["week"]) for r in v] for k,v in self.rows.items() if k!="pricing"}

    def for_period(self, period):
        result={}; metadata={}
        for scope in DIMS:
            rows=[r for r,w in zip(self.rows[scope],self.weeks[scope]) if selected(r,period,w)]
            bkey=scope+"_budget"
            budgets=[r for r,w in zip(self.rows[bkey],self.weeks[bkey]) if selected(r,period,w)]
            if not rows: raise CatalogError(f"{scope}: selected usage unavailable")
            if period.mode == "days":
                complete = set(period.day_labels) <= {day_name(r) for r in rows}
            else:
                expected = set(period.weeks) if period.mode == "weeks" else set(range("ABC".index(period.monthly_block)*4+1,"ABC".index(period.monthly_block)*4+5))
                complete = expected <= {week_number(r["week"]) for r in rows}
            if not complete: raise CatalogError(f"{scope}: selected period partially unavailable")
            for r in rows:
                if (r["service"],r["usage_unit"]) not in self.prices:
                    raise CatalogError(f"{scope}: unmatched price key {r['service']!r}/{r['usage_unit']!r}")
                numeric(r["usage_value"])
                if any(not r[d] for d in DIMS[scope]): raise CatalogError(f"{scope}: empty dimension")
            # Conservative availability check by observed daily scope keys.
            # Budget actual amounts are not used to compute actual usage costs.
            dims=tuple(d for d in DIMS[scope] if d!="service")
            def key(r): return (week_number(r["week"]),day_name(r),*(r[d] for d in dims))
            usage_keys={key(r) for r in rows}
            budget_keys={key(r) for r in budgets if r["allocated budget ($)"]}
            daily_available=bool(budget_keys) and usage_keys<=budget_keys
            result[scope]=DatasetCapabilities(dimensions={d:sorted({r[d] for r in rows}) for d in DIMS[scope]},
                                              budget_daily=daily_available)
            metadata[scope]={"usage_rows":len(rows),"budget_rows":len(budgets),
                             "missing_budget_keys":len(usage_keys-budget_keys),
                             "dimension_counts":{d:len(v) for d,v in result[scope].dimensions.items()},
                             "daily_budget_available":daily_available}
        return Catalog(**result),metadata
