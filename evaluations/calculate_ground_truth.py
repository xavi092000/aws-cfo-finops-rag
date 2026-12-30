#!/usr/bin/env python3
"""Independently compute and validate FinOps golden-dataset ground truth.

This script intentionally does not import any project/agent module. It reads
only the raw CSV files, the knowledge documents, the corpus chunk file, and the
versioned golden dataset. It uses the Python standard library and Decimal
arithmetic so that no paid API, AWS operation, model load, or legacy side
effect can occur.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

D0 = Decimal("0")
CENT = Decimal("0.01")
USD_TOLERANCE = Decimal("0.05")
PCT_TOLERANCE = Decimal("0.1")
MONTH_BLOCK_MAP = {
    "A": ["Month 1"],
    "B": ["Month 2"],
    "C": ["Month 3"],
    "AB": ["Month 1", "Month 2"],
    "BC": ["Month 2", "Month 3"],
    "ABC": ["Month 1", "Month 2", "Month 3"],
}
REQUIRED_CASE_FIELDS = [
    "case_id",
    "split",
    "category",
    "question",
    "selected_period",
    "expected_route",
    "route_is_acceptance_gate",
    "expected_behavior",
    "expected_facts",
    "reference_answer",
    "acceptance_criteria",
    "expected_evidence",
]

V1_0_DATASET_SHA256 = "da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1"
HELD_OUT_V1_0_CANONICAL_SHA256 = "4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534"
V1_1_DATASET_VERSION = "1.1.0"
V1_1_DEV_REQUIRED_FIELDS = [
    "case_id",
    "split",
    "category",
    "question",
    "selected_period",
    "expected_route",
    "route_is_acceptance_gate",
    "expected_behavior",
    "required_facts",
    "optional_facts",
    "prohibited_claims",
    "reference_answer",
    "acceptance_criteria",
    "expected_evidence",
]
V1_1_FACT_REQUIRED_FIELDS = [
    "fact_id",
    "kind",
    "description",
    "entity",
    "metric",
    "value",
    "unit",
    "scope",
    "period",
]
V1_1_FACT_KINDS = {
    "numeric_fact",
    "ranked_numeric_fact",
    "categorical_fact",
    "ordered_text_fact",
    "text_fact",
    "behavior_fact",
}


def canonical_cases_sha256(cases: list[dict[str, Any]]) -> str:
    canonical = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_ground_truth(result: dict[str, Any], key: str) -> Any:
    if key.startswith("diagnostics."):
        return result.get("diagnostics", {}).get(key.split(".", 1)[1])
    return result.get("facts", {}).get(key)


def round_money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def round_pct(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def money_float(value: Decimal) -> float:
    return float(round_money(value))


def pct_float(value: Decimal) -> float:
    return float(round_pct(value))


def read_csv_rows(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def parse_eu_money(raw: str) -> Decimal:
    cleaned = (
        raw.replace("\u00a0", "")
        .replace(" ", "")
        .replace("$", "")
        .replace("%", "")
        .strip()
    )
    if "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    return Decimal(cleaned)


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


class Validator:
    def __init__(self) -> None:
        self.checks_run = 0
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def check(self, condition: bool, message: str) -> bool:
        self.checks_run += 1
        if not condition:
            self.errors.append(message)
        return bool(condition)


def load_pricing(root: Path, validator: Validator) -> dict[str, dict[str, Any]]:
    path = root / "data" / "aws_pricing.csv"
    validator.check(path.exists(), f"Missing pricing file: {path}")
    rows = read_csv_rows(path)
    expected = {"service", "usage_unit", "unit_price_usd"}
    validator.check(
        expected.issubset(rows[0].keys() if rows else set()),
        "pricing file is missing expected columns",
    )
    pricing: dict[str, dict[str, Any]] = {}
    for row in rows:
        service = row["service"].strip()
        unit = row["usage_unit"].strip()
        price = Decimal(row["unit_price_usd"].strip())
        if service in pricing:
            validator.check(
                pricing[service]["unit"] == unit and pricing[service]["price"] == price,
                f"Conflicting duplicate pricing row for service {service}",
            )
        pricing[service] = {"unit": unit, "price": price}
    validator.check(len(pricing) == 8, f"Expected 8 priced services, found {len(pricing)}")
    return pricing


def load_usage(
    root: Path,
    relative_path: str,
    pricing: dict[str, dict[str, Any]],
    key_fields: list[str],
    validator: Validator,
) -> list[dict[str, Any]]:
    path = root / relative_path
    validator.check(path.exists(), f"Missing usage file: {relative_path}")
    rows = read_csv_rows(path)
    seen_keys: set[tuple[str, ...]] = set()
    records: list[dict[str, Any]] = []
    for row in rows:
        clean = {key: (value.strip() if isinstance(value, str) else value) for key, value in row.items()}
        service = clean["service"]
        if service not in pricing:
            validator.check(False, f"{relative_path}: unpriced service {service}")
            continue
        if clean["usage_unit"] != pricing[service]["unit"]:
            validator.check(
                False,
                f"{relative_path}: unit mismatch for {service}: {clean['usage_unit']} != {pricing[service]['unit']}",
            )
        usage = Decimal(clean["usage_value"])
        key = tuple(clean[field] for field in key_fields)
        if key in seen_keys:
            validator.check(False, f"{relative_path}: duplicate key {key}")
        seen_keys.add(key)
        record: dict[str, Any] = dict(clean)
        record["usage_decimal"] = usage
        record["cost"] = usage * pricing[service]["price"]
        records.append(record)
    validator.check(len(records) > 0, f"{relative_path}: no usage rows loaded")
    return records


def load_budget(
    root: Path,
    relative_path: str,
    amount_columns: tuple[str, ...] = ("Actual Cost ($)", "Allocated Budget ($)", "Variance ($)"),
    validator: Validator | None = None,
) -> list[dict[str, Any]]:
    path = root / relative_path
    if validator is not None:
        validator.check(path.exists(), f"Missing budget file: {relative_path}")
    rows = read_csv_rows(path, delimiter=";")
    records: list[dict[str, Any]] = []
    for row in rows:
        clean = {key: (value.strip() if isinstance(value, str) else value) for key, value in row.items()}
        record: dict[str, Any] = dict(clean)
        for column in amount_columns:
            if column not in clean:
                if validator is not None:
                    validator.check(False, f"{relative_path}: missing column {column}")
                continue
            try:
                record[column] = parse_eu_money(clean[column])
            except Exception as exc:  # noqa: BLE001
                if validator is not None:
                    validator.check(False, f"{relative_path}: cannot parse {column}={clean[column]!r}: {exc}")
        records.append(record)
    return records


def scope_label_lists(selection: dict[str, Any]) -> tuple[str, list[str], list[str], list[str]]:
    mode = selection.get("mode")
    if mode == "days":
        week = selection["week"]
        day_labels = selection.get("day_labels")
        if not day_labels:
            raise ValueError("days selection requires day_labels in this dataset")
        return f"Week {week}", [f"Week {week}"], list(day_labels), []
    if mode == "weeks":
        weeks = selection["weeks"]
        return "", [f"Week {week_number}" for week_number in weeks], [], []
    if mode == "months":
        block = selection["monthly_block"]
        return "", [], [], list(MONTH_BLOCK_MAP[block])
    raise ValueError(f"Unsupported selection mode: {mode}")


def rows_for_selection(rows: list[dict[str, Any]], selection: dict[str, Any]) -> list[dict[str, Any]]:
    mode = selection["mode"]
    if mode == "days":
        week_label = f"Week {selection['week']}"
        day_labels = set(selection["day_labels"])
        return [row for row in rows if row["week"] == week_label and row["day"] in day_labels]
    if mode == "weeks":
        week_labels = {f"Week {week_number}" for week_number in selection["weeks"]}
        return [row for row in rows if row["week"] in week_labels]
    if mode == "months":
        month_labels = set(MONTH_BLOCK_MAP[selection["monthly_block"]])
        return [row for row in rows if row["month"] in month_labels]
    raise ValueError(f"Unsupported selection mode: {mode}")


def selection_dates(rows: list[dict[str, Any]], selection: dict[str, Any]) -> tuple[str, str]:
    selected = rows_for_selection(rows, selection)
    dates = sorted({row["date"] for row in selected})
    if not dates:
        raise ValueError(f"Selection matched no dates: {selection}")
    return dates[0], dates[-1]


def validate_selection(
    case_id: str,
    period: dict[str, Any],
    product_rows: list[dict[str, Any]],
    internal_rows: list[dict[str, Any]],
    validator: Validator,
) -> None:
    selection = period.get("selection")
    validator.check(isinstance(selection, dict), f"{case_id}: selected_period.selection must be an object")
    if not isinstance(selection, dict):
        return
    try:
        _, week_labels, day_labels, month_labels = scope_label_lists(selection)
    except Exception as exc:  # noqa: BLE001
        validator.check(False, f"{case_id}: invalid selected_period.selection: {exc}")
        return
    mode = selection.get("mode")
    if mode == "days":
        validator.check(
            isinstance(selection.get("week"), int) and 1 <= selection["week"] <= 12,
            f"{case_id}: day selection week out of range",
        )
        validator.check(
            isinstance(selection.get("day_labels"), list) and len(selection["day_labels"]) > 0,
            f"{case_id}: day selection must include day_labels",
        )
    elif mode == "weeks":
        weeks = selection.get("weeks")
        validator.check(
            isinstance(weeks, list) and len(weeks) > 0 and all(isinstance(w, int) and 1 <= w <= 12 for w in weeks),
            f"{case_id}: week selection must contain week integers 1..12",
        )
        if "number_of_weeks" in selection:
            validator.check(
                selection["number_of_weeks"] == len(weeks),
                f"{case_id}: number_of_weeks does not match weeks list",
            )
    elif mode == "months":
        validator.check(
            selection.get("monthly_block") in MONTH_BLOCK_MAP,
            f"{case_id}: invalid monthly_block {selection.get('monthly_block')!r}",
        )
    else:
        validator.check(False, f"{case_id}: unsupported selection mode {mode!r}")
        return

    for label in week_labels:
        validator.check(
            any(row["week"] == label for row in product_rows)
            and any(row["week"] == label for row in internal_rows),
            f"{case_id}: week label {label!r} not present in raw usage data",
        )
    for label in month_labels:
        validator.check(
            any(row["month"] == label for row in product_rows)
            and any(row["month"] == label for row in internal_rows),
            f"{case_id}: month label {label!r} not present in raw usage data",
        )
    for label in day_labels:
        validator.check(
            any(row["day"] == label for row in product_rows)
            and any(row["day"] == label for row in internal_rows),
            f"{case_id}: day label {label!r} not present in raw usage data",
        )

    try:
        prod_start, prod_end = selection_dates(product_rows, selection)
        int_start, int_end = selection_dates(internal_rows, selection)
        validator.check(
            (prod_start, prod_end) == (int_start, int_end),
            f"{case_id}: product/internal selected date ranges differ",
        )
        expected_range = period.get("date_range", {})
        validator.check(
            expected_range.get("start") == prod_start and expected_range.get("end") == prod_end,
            f"{case_id}: selected_period.date_range {expected_range} != actual {(prod_start, prod_end)}",
        )
    except Exception as exc:  # noqa: BLE001
        validator.check(False, f"{case_id}: cannot resolve selected date range: {exc}")


def total(rows: list[dict[str, Any]]) -> Decimal:
    return sum((row["cost"] for row in rows), D0)


def ranked(rows: list[dict[str, Any]], key: str) -> list[tuple[str, Decimal]]:
    sums: dict[str, Decimal] = defaultdict(lambda: D0)
    for row in rows:
        sums[row[key]] += row["cost"]
    return sorted(sums.items(), key=lambda item: (-item[1], item[0]))


def compute_case_facts(
    case_id: str,
    products: list[dict[str, Any]],
    internal: list[dict[str, Any]],
    product_daily_budget: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return {facts, row_counts, diagnostics} for each numeric case."""
    if case_id == "DEV-A01":
        rows = [r for r in products if r["week"] in {"Week 3", "Week 4"}]
        total_cost = total(rows)
        top_service, top_cost = ranked(rows, "service")[0]
        return {
            "facts": {
                "total_product_actual_cost_usd": money_float(total_cost),
                "top_service": top_service,
                "top_service_cost_usd": money_float(top_cost),
                "top_service_share_pct": pct_float(top_cost / total_cost * Decimal(100)),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "DEV-A02":
        rows = [r for r in internal if r["month"] == "Month 2"]
        total_cost = total(rows)
        top_division, top_cost = ranked(rows, "division")[0]
        return {
            "facts": {
                "total_internal_actual_cost_usd": money_float(total_cost),
                "top_division": top_division,
                "top_division_cost_usd": money_float(top_cost),
                "top_division_share_pct": pct_float(top_cost / total_cost * Decimal(100)),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "DEV-A03":
        rows = [r for r in products if r["week"] == "Week 11"]
        total_cost = total(rows)
        top_three = ranked(rows, "product")[:3]
        return {
            "facts": {
                "total_product_actual_cost_usd": money_float(total_cost),
                "ranked_products": [
                    {"rank": index, "product": name, "cost_usd": money_float(cost)}
                    for index, (name, cost) in enumerate(top_three, start=1)
                ],
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "DEV-A04":
        rows = [r for r in products if r["week"] == "Week 2" and r["day"] == "Monday"]
        budget_rows = [
            r for r in product_daily_budget if r.get("Week") == "Week 2" and r.get("Day") == "Monday"
        ]
        total_cost = total(rows)
        allocated = sum((r["Allocated Budget ($)"] for r in budget_rows), D0)
        variance = total_cost - allocated
        budget_actual = sum((r["Actual Cost ($)"] for r in budget_rows), D0)
        budget_variance = sum((r["Variance ($)"] for r in budget_rows), D0)
        return {
            "facts": {
                "total_product_actual_cost_usd": money_float(total_cost),
                "allocated_budget_usd": money_float(allocated),
                "variance_vs_budget_usd": money_float(variance),
                "position": "above_budget" if variance > 0 else ("below_budget" if variance < 0 else "on_budget"),
            },
            "row_counts": {"usage": len(rows), "budget": len(budget_rows)},
            "diagnostics": {
                "budget_actual_cost_sum_usd": money_float(budget_actual),
                "budget_variance_column_sum_usd": money_float(budget_variance),
            },
        }
    if case_id == "HELD-A01":
        rows = [r for r in products if r["week"] == "Week 7"]
        total_cost = total(rows)
        top_product, top_cost = ranked(rows, "product")[0]
        return {
            "facts": {
                "total_product_actual_cost_usd": money_float(total_cost),
                "top_product": top_product,
                "top_product_cost_usd": money_float(top_cost),
                "top_product_share_pct": pct_float(top_cost / total_cost * Decimal(100)),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "HELD-A02":
        rows = [r for r in internal if r["week"] == "Week 5"]
        total_cost = total(rows)
        top_division, top_cost = ranked(rows, "division")[0]
        return {
            "facts": {
                "total_internal_actual_cost_usd": money_float(total_cost),
                "top_division": top_division,
                "top_division_cost_usd": money_float(top_cost),
                "top_division_share_pct": pct_float(top_cost / total_cost * Decimal(100)),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "HELD-A03":
        rows = [r for r in products if r["month"] == "Month 3"]
        total_cost = total(rows)
        top_product, top_cost = ranked(rows, "product")[0]
        return {
            "facts": {
                "total_product_actual_cost_usd": money_float(total_cost),
                "top_product": top_product,
                "top_product_cost_usd": money_float(top_cost),
                "top_product_share_pct": pct_float(top_cost / total_cost * Decimal(100)),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "HELD-A04":
        rows = [r for r in products if r["week"] in {"Week 10", "Week 11"}]
        w10_rows = [r for r in rows if r["week"] == "Week 10"]
        w11_rows = [r for r in rows if r["week"] == "Week 11"]
        w10 = total(w10_rows)
        w11 = total(w11_rows)
        increase = w11 - w10
        return {
            "facts": {
                "week_10_cost_usd": money_float(w10),
                "week_11_cost_usd": money_float(w11),
                "increase_usd": money_float(increase),
                "increase_pct": pct_float(increase / w10 * Decimal(100)),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {"week_10_rows": len(w10_rows), "week_11_rows": len(w11_rows)},
        }
    if case_id == "DEV-H01":
        rows = [r for r in products if r["week"] in {"Week 5", "Week 6"}]
        total_cost = total(rows)
        top_product, top_cost = ranked(rows, "product")[0]
        return {
            "facts": {
                "total_product_actual_cost_usd": money_float(total_cost),
                "top_product": top_product,
                "top_product_cost_usd": money_float(top_cost),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "DEV-H02":
        rows = [r for r in products if r["week"] == "Week 12"]
        total_cost = total(rows)
        top_product, top_cost = ranked(rows, "product")[0]
        return {
            "facts": {
                "top_product": top_product,
                "top_product_cost_usd": money_float(top_cost),
                "total_product_actual_cost_usd": money_float(total_cost),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "HELD-H01":
        rows = [r for r in products if r["week"] == "Week 9"]
        total_cost = total(rows)
        top_division, top_cost = ranked(rows, "division")[0]
        return {
            "facts": {
                "top_division": top_division,
                "top_division_cost_usd": money_float(top_cost),
                "total_product_actual_cost_usd": money_float(total_cost),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    if case_id == "HELD-H02":
        rows = [r for r in products if r["week"] == "Week 8"]
        total_cost = total(rows)
        top_division, top_cost = ranked(rows, "division")[0]
        return {
            "facts": {
                "top_division": top_division,
                "top_division_cost_usd": money_float(top_cost),
                "total_product_actual_cost_usd": money_float(total_cost),
            },
            "row_counts": {"usage": len(rows)},
            "diagnostics": {},
        }
    raise KeyError(f"No numeric computation registered for case {case_id}")


def compare_facts(
    expected: Any,
    actual: Any,
    path: str,
    errors: list[str],
) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            errors.append(f"{path}: expected object, got {type(actual).__name__}")
            return
        for key, value in expected.items():
            child_path = f"{path}.{key}" if path else key
            if key not in actual:
                errors.append(f"{child_path}: missing computed value")
                continue
            compare_facts(value, actual[key], child_path, errors)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            errors.append(
                f"{path}: expected list of length {len(expected)}, got {actual!r}"
            )
            return
        for index, (exp_item, act_item) in enumerate(zip(expected, actual)):
            compare_facts(exp_item, act_item, f"{path}[{index}]", errors)
        return
    if isinstance(expected, bool):
        if expected != actual:
            errors.append(f"{path}: expected {expected!r}, got {actual!r}")
        return
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        leaf = path.split(".")[-1]
        if "rank" in leaf:
            tolerance = Decimal("0")
        elif "pct" in leaf or "percentage" in leaf:
            tolerance = PCT_TOLERANCE
        else:
            tolerance = USD_TOLERANCE
        exp_dec = Decimal(str(expected))
        act_dec = Decimal(str(actual))
        if abs(exp_dec - act_dec) > tolerance + Decimal("1e-9"):
            errors.append(
                f"{path}: expected {expected}, got {actual} (tolerance {tolerance})"
            )
        return
    if expected != actual:
        errors.append(f"{path}: expected {expected!r}, got {actual!r}")


def validate_v11_fact(
    fact: Any,
    case_id: str,
    group: str,
    index: int,
    selected_period: dict[str, Any],
    dataset_tolerances: dict[str, Any],
    result: dict[str, Any],
    expected_behavior: str,
    referenced_fact_ids: list[tuple[str, str]],
    validator: Validator,
) -> None:
    prefix = f"{case_id}.{group}[{index}]"
    if not isinstance(fact, dict):
        validator.check(False, f"{prefix}: fact must be an object")
        return
    for field in V1_1_FACT_REQUIRED_FIELDS:
        validator.check(field in fact, f"{prefix}: missing required fact field {field}")
    fact_id = fact.get("fact_id")
    validator.check(isinstance(fact_id, str) and bool(fact_id), f"{prefix}: fact_id must be a non-empty string")
    prefix = f"{case_id}.{group}[{index}]({fact_id})"

    kind = fact.get("kind")
    validator.check(kind in V1_1_FACT_KINDS, f"{prefix}: invalid kind {kind!r}")
    validator.check(
        isinstance(fact.get("description"), str) and bool(fact.get("description")),
        f"{prefix}: description must be a non-empty string",
    )
    entity = fact.get("entity")
    validator.check(
        isinstance(entity, dict)
        and isinstance(entity.get("type"), str)
        and bool(entity.get("type"))
        and isinstance(entity.get("value"), str)
        and bool(entity.get("value")),
        f"{prefix}: entity must be an object with non-empty type and value",
    )
    validator.check(
        isinstance(fact.get("metric"), str) and bool(fact.get("metric")),
        f"{prefix}: metric must be a non-empty string",
    )
    validator.check(
        isinstance(fact.get("scope"), str) and bool(fact.get("scope")),
        f"{prefix}: scope must be a non-empty string",
    )
    period = fact.get("period")
    validator.check(
        isinstance(period, dict) and bool(period.get("label")),
        f"{prefix}: period must be an object with a non-empty label",
    )
    validator.check(
        isinstance(fact.get("unit"), str) and bool(fact.get("unit")),
        f"{prefix}: unit must be a non-empty string",
    )
    validator.check("value" in fact, f"{prefix}: missing value")

    if kind in {"numeric_fact", "ranked_numeric_fact"}:
        value = fact.get("value")
        validator.check(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{prefix}: numeric fact value must be a number",
        )
        unit = fact.get("unit")
        validator.check(unit in {"USD", "percent"}, f"{prefix}: numeric fact unit must be USD or percent")
        tolerance = fact.get("tolerance")
        validator.check(
            isinstance(tolerance, dict)
            and isinstance(tolerance.get("abs"), (int, float))
            and not isinstance(tolerance.get("abs"), bool)
            and isinstance(tolerance.get("unit"), str),
            f"{prefix}: numeric fact must include tolerance.abs and tolerance.unit",
        )
        if unit == "USD":
            expected_tol = Decimal(str(dataset_tolerances.get("usd_abs", USD_TOLERANCE)))
            expected_tol_unit = "USD"
        elif unit == "percent":
            expected_tol = Decimal(str(dataset_tolerances.get("percentage_points_abs", PCT_TOLERANCE)))
            expected_tol_unit = "percentage_point"
        else:
            expected_tol = None
            expected_tol_unit = ""
        if (
            expected_tol is not None
            and isinstance(tolerance, dict)
            and isinstance(tolerance.get("abs"), (int, float))
            and not isinstance(tolerance.get("abs"), bool)
        ):
            validator.check(
                tolerance.get("unit") == expected_tol_unit
                and abs(Decimal(str(tolerance.get("abs"))) - expected_tol) <= Decimal("1e-9"),
                f"{prefix}: tolerance {tolerance!r} does not match dataset tolerance for {unit}",
            )
        validator.check(
            isinstance(fact.get("formula"), str) and bool(fact.get("formula")),
            f"{prefix}: numeric fact must include a non-empty formula",
        )
        gt_key = fact.get("ground_truth_key")
        validator.check(isinstance(gt_key, str) and bool(gt_key), f"{prefix}: numeric fact must include ground_truth_key")
        if isinstance(period, dict) and isinstance(selected_period.get("date_range"), dict):
            selected_range = selected_period["date_range"]
            validator.check(
                period.get("start") == selected_range.get("start") and period.get("end") == selected_range.get("end"),
                f"{prefix}: numeric fact period {period!r} does not match selected_period.date_range {selected_range!r}",
            )
        if unit == "percent":
            for ref_field in ("numerator_fact_id", "denominator_fact_id"):
                ref_value = fact.get(ref_field)
                validator.check(
                    isinstance(ref_value, str) and bool(ref_value),
                    f"{prefix}: percentage fact must include {ref_field}",
                )
                if isinstance(ref_value, str) and ref_value:
                    referenced_fact_ids.append((prefix, ref_value))
            validator.check(
                isinstance(fact.get("denominator_description"), str)
                and bool(fact.get("denominator_description")),
                f"{prefix}: percentage fact must include denominator_description",
            )
        related = fact.get("related_entity_fact_id")
        if isinstance(related, str) and related:
            referenced_fact_ids.append((prefix, related))

        if kind == "ranked_numeric_fact":
            rank = fact.get("rank")
            validator.check(
                isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1,
                f"{prefix}: ranked_numeric_fact requires integer rank >= 1",
            )
            validator.check(
                isinstance(fact.get("ordering"), str) and bool(fact.get("ordering")),
                f"{prefix}: ranked_numeric_fact requires ordering",
            )
            ranked_values = resolve_ground_truth(result, gt_key) if isinstance(gt_key, str) else None
            validator.check(
                isinstance(ranked_values, list) and isinstance(rank, int) and 0 < rank <= len(ranked_values),
                f"{prefix}: cannot resolve rank {rank!r} in ground truth key {gt_key!r}",
            )
            if (
                isinstance(ranked_values, list)
                and isinstance(rank, int)
                and 0 < rank <= len(ranked_values)
                and isinstance(ranked_values[rank - 1], dict)
            ):
                ranked_item = ranked_values[rank - 1]
                validator.check(
                    isinstance(entity, dict) and entity.get("value") == ranked_item.get("product"),
                    f"{prefix}: ranked entity {entity!r} != computed product {ranked_item.get('product')!r}",
                )
                actual = ranked_item.get("cost_usd")
                validator.check(
                    isinstance(actual, (int, float)) and not isinstance(actual, bool),
                    f"{prefix}: computed ranked cost is not numeric: {actual!r}",
                )
                if (
                    isinstance(actual, (int, float))
                    and not isinstance(actual, bool)
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and isinstance(tolerance, dict)
                    and isinstance(tolerance.get("abs"), (int, float))
                    and not isinstance(tolerance.get("abs"), bool)
                ):
                    tolerance_dec = Decimal(str(tolerance["abs"]))
                    diff = abs(Decimal(str(value)) - Decimal(str(actual)))
                    validator.check(
                        diff <= tolerance_dec + Decimal("1e-9"),
                        f"{prefix}: declared cost {value} differs from computed {actual} beyond tolerance {tolerance_dec}",
                    )
        else:
            actual = resolve_ground_truth(result, gt_key) if isinstance(gt_key, str) else None
            validator.check(
                isinstance(actual, (int, float)) and not isinstance(actual, bool),
                f"{prefix}: computed ground truth {gt_key!r} is missing or nonnumeric: {actual!r}",
            )
            if (
                isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and isinstance(tolerance, dict)
                and isinstance(tolerance.get("abs"), (int, float))
                and not isinstance(tolerance.get("abs"), bool)
            ):
                tolerance_dec = Decimal(str(tolerance["abs"]))
                diff = abs(Decimal(str(value)) - Decimal(str(actual)))
                validator.check(
                    diff <= tolerance_dec + Decimal("1e-9"),
                    f"{prefix}: declared value {value} differs from computed {actual} beyond tolerance {tolerance_dec}",
                )
            if fact.get("sign") == "positive":
                validator.check(
                    isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual > 0,
                    f"{prefix}: sign=positive but computed value is {actual!r}",
                )
    elif kind == "categorical_fact":
        value = fact.get("value")
        validator.check(isinstance(value, str) and bool(value), f"{prefix}: categorical fact value must be a non-empty string")
        gt_key = fact.get("ground_truth_key")
        validator.check(isinstance(gt_key, str) and bool(gt_key), f"{prefix}: categorical fact must include ground_truth_key")
        if isinstance(gt_key, str) and gt_key:
            actual = resolve_ground_truth(result, gt_key)
            validator.check(
                actual == value,
                f"{prefix}: categorical value {value!r} != computed {actual!r}",
            )
    elif kind in {"text_fact", "ordered_text_fact", "behavior_fact"}:
        value = fact.get("value")
        if isinstance(value, str):
            validator.check(bool(value), f"{prefix}: text/behavior value must be non-empty")
        elif isinstance(value, list):
            validator.check(
                len(value) > 0 and all(isinstance(item, str) and bool(item) for item in value),
                f"{prefix}: text list value must be a non-empty list of non-empty strings",
            )
        else:
            validator.check(False, f"{prefix}: text/behavior value must be a string or list of strings")
        if kind == "ordered_text_fact":
            validator.check(
                isinstance(fact.get("ordering"), str) and bool(fact.get("ordering")),
                f"{prefix}: ordered_text_fact must include ordering",
            )
        if fact_id in {"explicit_abstention", "clarification_behavior"}:
            validator.check(
                value == expected_behavior,
                f"{prefix}: behavior fact value {value!r} != expected_behavior {expected_behavior!r}",
            )


def validate_dev_v11_case(
    case: dict[str, Any],
    result: dict[str, Any],
    dataset_tolerances: dict[str, Any],
    validator: Validator,
) -> None:
    case_id = case["case_id"]
    validator.check(
        "expected_facts" not in case,
        f"{case_id}: v1.1 development case must use required_facts/optional_facts, not expected_facts",
    )
    validator.check(
        isinstance(case.get("reference_answer"), str) and bool(case.get("reference_answer")),
        f"{case_id}: reference_answer must be a non-empty string",
    )
    validator.check(
        isinstance(case.get("acceptance_criteria"), list)
        and len(case.get("acceptance_criteria", [])) > 0
        and all(isinstance(item, str) and bool(item) for item in case.get("acceptance_criteria", [])),
        f"{case_id}: acceptance_criteria must be a non-empty list of strings",
    )
    validator.check(
        isinstance(case.get("expected_evidence"), list) and len(case.get("expected_evidence", [])) > 0,
        f"{case_id}: expected_evidence must be a non-empty list",
    )
    required_facts = case.get("required_facts")
    optional_facts = case.get("optional_facts")
    validator.check(
        isinstance(required_facts, list) and len(required_facts) > 0,
        f"{case_id}: required_facts must be a non-empty list",
    )
    validator.check(isinstance(optional_facts, list), f"{case_id}: optional_facts must be a list")

    fact_ids: list[str] = []
    referenced_fact_ids: list[tuple[str, str]] = []
    for group, facts in (("required_facts", required_facts), ("optional_facts", optional_facts)):
        if not isinstance(facts, list):
            continue
        for index, fact in enumerate(facts):
            validate_v11_fact(
                fact,
                case_id,
                group,
                index,
                case.get("selected_period", {}),
                dataset_tolerances,
                result,
                case.get("expected_behavior", ""),
                referenced_fact_ids,
                validator,
            )
            if isinstance(fact, dict) and isinstance(fact.get("fact_id"), str) and fact.get("fact_id"):
                fact_ids.append(fact["fact_id"])

    validator.check(len(set(fact_ids)) == len(fact_ids), f"{case_id}: duplicate fact_id across required/optional facts")
    fact_id_set = set(fact_ids)
    for prefix, ref in referenced_fact_ids:
        validator.check(ref in fact_id_set, f"{prefix}: references missing fact_id {ref!r}")

    prohibited = case.get("prohibited_claims")
    validator.check(
        isinstance(prohibited, list) and len(prohibited) > 0,
        f"{case_id}: prohibited_claims must be a non-empty list",
    )
    claim_ids: list[str] = []
    if isinstance(prohibited, list):
        for index, item in enumerate(prohibited):
            prefix = f"{case_id}.prohibited_claims[{index}]"
            validator.check(isinstance(item, dict), f"{prefix}: prohibited claim must be an object")
            if not isinstance(item, dict):
                continue
            claim_id = item.get("id")
            validator.check(isinstance(claim_id, str) and bool(claim_id), f"{prefix}: id must be non-empty string")
            validator.check(
                isinstance(item.get("description"), str) and bool(item.get("description")),
                f"{prefix}: description must be non-empty string",
            )
            if isinstance(claim_id, str) and claim_id:
                claim_ids.append(claim_id)
    validator.check(len(set(claim_ids)) == len(claim_ids), f"{case_id}: duplicate prohibited claim id")


def reconcile_daily_budget_leaf(
    usage_rows: list[dict[str, Any]],
    budget_rows: list[dict[str, Any]],
    usage_fields: list[str],
    budget_fields: list[str],
) -> dict[str, Any]:
    usage_totals: dict[tuple[str, ...], Decimal] = defaultdict(lambda: D0)
    budget_totals: dict[tuple[str, ...], Decimal] = {}
    duplicate_budget_keys = 0
    for row in usage_rows:
        key = tuple(row[field] for field in usage_fields)
        usage_totals[key] += row["cost"]
    for row in budget_rows:
        key = tuple(row[field] for field in budget_fields)
        if key in budget_totals:
            duplicate_budget_keys += 1
        budget_totals[key] = row["Actual Cost ($)"]
    keys = set(usage_totals) | set(budget_totals)
    diffs = [
        abs(round_money(usage_totals.get(key, D0)) - budget_totals.get(key, D0))
        for key in keys
    ]
    max_diff = max(diffs) if diffs else D0
    mismatched_keys = sum(1 for diff in diffs if diff > Decimal("0.005"))
    return {
        "keys_checked": len(keys),
        "duplicate_budget_keys": duplicate_budget_keys,
        "mismatched_leaf_keys": mismatched_keys,
        "max_abs_diff_usd": float(round_money(max_diff)),
        "total_usage_usd": money_float(sum(usage_totals.values(), D0)),
        "total_budget_actual_usd": money_float(sum(budget_totals.values(), D0)),
        "total_rounding_difference_usd": money_float(
            sum(budget_totals.values(), D0) - sum(usage_totals.values(), D0)
        ),
    }


def period_budget_diff(
    usage_rows: list[dict[str, Any]],
    budget_rows: list[dict[str, Any]],
    usage_field: str,
    budget_field: str,
) -> dict[str, Any]:
    usage_totals: dict[str, Decimal] = defaultdict(lambda: D0)
    budget_totals: dict[str, Decimal] = defaultdict(lambda: D0)
    for row in usage_rows:
        usage_totals[row[usage_field]] += row["cost"]
    for row in budget_rows:
        budget_totals[row[budget_field]] += row["Actual Cost ($)"]
    keys = set(usage_totals) | set(budget_totals)
    diffs = [
        abs(round_money(usage_totals.get(key, D0)) - round_money(budget_totals.get(key, D0)))
        for key in keys
    ]
    return {
        "sum_abs_diff_usd": float(round_money(sum(diffs, D0))),
        "max_abs_diff_usd": float(round_money(max(diffs) if diffs else D0)),
        "periods_compared": len(keys),
    }


def validate_evidence(
    root: Path,
    case: dict[str, Any],
    result: dict[str, Any],
    doc_lines_cache: dict[str, list[str]],
    chunk_lookup: dict[tuple[str, str], dict[str, Any]],
    all_chunks: list[dict[str, Any]],
    validator: Validator,
    counters: Counter[str],
) -> None:
    case_id = case["case_id"]
    for evidence_index, evidence in enumerate(case.get("expected_evidence", [])):
        evidence_type = evidence.get("type")
        prefix = f"{case_id}.expected_evidence[{evidence_index}]"
        if evidence_type == "raw_data_computation":
            for source in evidence.get("sources", []):
                validator.check((root / source).exists(), f"{prefix}: missing source {source}")
            row_counts = result.get("row_counts", {})
            if "row_count" in evidence:
                validator.check(
                    row_counts.get("usage") == evidence["row_count"],
                    f"{prefix}: expected usage row_count {evidence['row_count']}, computed {row_counts.get('usage')}",
                )
            if "budget_row_count" in evidence:
                validator.check(
                    row_counts.get("budget") == evidence["budget_row_count"],
                    f"{prefix}: expected budget row_count {evidence['budget_row_count']}, computed {row_counts.get('budget')}",
                )
            counters["raw_computation_evidence"] += 1
        elif evidence_type == "knowledge_corpus":
            source_file = evidence["source_file"]
            source_path = root / source_file
            validator.check(source_path.exists(), f"{prefix}: missing knowledge file {source_file}")
            if source_file not in doc_lines_cache:
                doc_lines_cache[source_file] = source_path.read_text(encoding="utf-8").splitlines()
            lines = doc_lines_cache[source_file]
            start, end = evidence["lines"]
            validator.check(
                1 <= start <= end <= len(lines),
                f"{prefix}: invalid line range {start}-{end} for {source_file} (has {len(lines)} lines)",
            )
            line_slice = "\n".join(lines[start - 1 : end])
            filename = Path(source_file).name
            chunk_key = (filename, str(evidence["chunk_id"]))
            chunk = chunk_lookup.get(chunk_key)
            validator.check(chunk is not None, f"{prefix}: chunk {chunk_key} not found in corpus")
            if chunk is None:
                continue
            if "corpus_index" in evidence:
                corpus_index = evidence["corpus_index"]
                validator.check(
                    0 <= corpus_index < len(all_chunks)
                    and all_chunks[corpus_index].get("filename") == filename
                    and str(all_chunks[corpus_index].get("chunk_id")) == str(evidence["chunk_id"]),
                    f"{prefix}: corpus_index {corpus_index} does not match {chunk_key}",
                )
            normalized_slice = normalize_ws(line_slice)
            normalized_chunk = normalize_ws(chunk.get("text", ""))
            counters["knowledge_evidence_entries"] += 1
            for phrase in evidence.get("required_phrases", []):
                counters["knowledge_phrases_checked"] += 1
                normalized_phrase = normalize_ws(phrase)
                validator.check(
                    normalized_phrase in normalized_slice,
                    f"{prefix}: phrase not found in {source_file}:{start}-{end}: {phrase!r}",
                )
                validator.check(
                    normalized_phrase in normalized_chunk,
                    f"{prefix}: phrase not found in corpus chunk {chunk_key}: {phrase!r}",
                )
        elif evidence_type == "raw_data_schema_check":
            for source in evidence.get("sources", []):
                validator.check((root / source).exists(), f"{prefix}: missing source {source}")
            counters["raw_schema_evidence"] += 1
        else:
            validator.check(False, f"{prefix}: unknown evidence type {evidence_type!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser.add_argument(
        "--dataset",
        type=Path,
        default=script_dir / "golden_dataset_v1.json",
        help="Path to the versioned golden dataset JSON.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=script_dir / "ground_truth_report.json",
        help="Path to write the local validation report JSON.",
    )
    args = parser.parse_args()

    validator = Validator()
    counters: Counter[str] = Counter()
    dataset_path = args.dataset if args.dataset.is_absolute() else (repo_root / args.dataset)
    report_path = args.report if args.report.is_absolute() else (repo_root / args.report)

    if not dataset_path.exists():
        print(f"ERROR: dataset not found: {dataset_path}", file=sys.stderr)
        return 1
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_version = dataset.get("dataset_version")
    is_v11 = dataset_version == V1_1_DATASET_VERSION
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    cases: list[dict[str, Any]] = dataset.get("cases", [])
    validator.check(len(cases) == 20, f"Expected 20 cases, found {len(cases)}")
    validator.check(dataset_version in {"1.0.0", "1.1.0"}, f"Unexpected dataset_version {dataset_version!r}")
    development_cases = [case for case in cases if case.get("split") == "development"]
    held_out_cases = [case for case in cases if case.get("split") == "held_out"]
    split_canonical_sha256 = {
        "development": canonical_cases_sha256(development_cases),
        "held_out": canonical_cases_sha256(held_out_cases),
    }
    preservation_checks: dict[str, Any] = {}
    if is_v11:
        validator.check(
            split_canonical_sha256["held_out"] == HELD_OUT_V1_0_CANONICAL_SHA256,
            f"v1.1.0 held_out canonical hash changed: {split_canonical_sha256['held_out']}",
        )
        parent_rel = dataset.get("parent_dataset_file")
        validator.check(
            isinstance(parent_rel, str) and bool(parent_rel),
            "v1.1.0 dataset must declare parent_dataset_file",
        )
        parent_path = (repo_root / parent_rel) if isinstance(parent_rel, str) and parent_rel else None
        parent_exists = bool(parent_path and parent_path.exists())
        validator.check(parent_exists, f"v1.1.0 parent dataset not found: {parent_rel!r}")
        if parent_exists and parent_path is not None:
            parent_bytes = parent_path.read_bytes()
            parent_sha256 = hashlib.sha256(parent_bytes).hexdigest()
            validator.check(
                parent_sha256 == V1_0_DATASET_SHA256,
                f"v1.0.0 parent dataset SHA-256 changed: {parent_sha256}",
            )
            parent_dataset = json.loads(parent_bytes.decode("utf-8"))
            parent_held_out = [
                case for case in parent_dataset.get("cases", []) if case.get("split") == "held_out"
            ]
            validator.check(
                held_out_cases == parent_held_out,
                "v1.1.0 held_out cases are not identical to v1.0.0 held_out cases",
            )
            preservation_checks = {
                "parent_dataset_file": parent_rel,
                "parent_dataset_sha256": parent_sha256,
                "parent_dataset_sha256_matches_v1_0": parent_sha256 == V1_0_DATASET_SHA256,
                "held_out_cases_identical_to_v1_0": held_out_cases == parent_held_out,
                "held_out_cases_count": len(held_out_cases),
                "held_out_canonical_sha256": split_canonical_sha256["held_out"],
                "held_out_canonical_sha256_matches_v1_0": split_canonical_sha256["held_out"]
                == HELD_OUT_V1_0_CANONICAL_SHA256,
            }

    # ---- Dataset schema and split consistency ----
    ids = [case.get("case_id") for case in cases]
    validator.check(len(set(ids)) == len(ids), "Case IDs are not unique")
    validator.check(all(isinstance(case_id, str) and case_id for case_id in ids), "Every case needs a string case_id")
    categories = Counter(case.get("category") for case in cases)
    splits = Counter(case.get("split") for case in cases)
    category_counts = {
        "analytical": 8,
        "knowledge_rag": 4,
        "hybrid": 4,
        "unsupported_or_ambiguous": 4,
    }
    validator.check(dict(categories) == category_counts, f"Category counts mismatch: {dict(categories)}")
    validator.check(dict(splits) == {"development": 10, "held_out": 10}, f"Split counts mismatch: {dict(splits)}")
    split_category_counts = Counter((case.get("split"), case.get("category")) for case in cases)
    for split_name in ("development", "held_out"):
        for category_name, expected_count in [
            ("analytical", 4),
            ("knowledge_rag", 2),
            ("hybrid", 2),
            ("unsupported_or_ambiguous", 2),
        ]:
            validator.check(
                split_category_counts[(split_name, category_name)] == expected_count,
                f"{split_name}/{category_name}: expected {expected_count}, found {split_category_counts[(split_name, category_name)]}",
            )
    for case in cases:
        case_id = case.get("case_id", "<missing>")
        v11_dev_case = is_v11 and case.get("split") == "development"
        required_fields = V1_1_DEV_REQUIRED_FIELDS if v11_dev_case else REQUIRED_CASE_FIELDS
        for field in required_fields:
            validator.check(field in case, f"{case_id}: missing required field {field}")
        if v11_dev_case:
            validator.check(
                "expected_facts" not in case,
                f"{case_id}: v1.1 development case must not use expected_facts",
            )
        validator.check(bool(case.get("question")), f"{case_id}: question is empty")
        validator.check(
            case.get("expected_route") in {"general", "analytical", "hybrid"},
            f"{case_id}: invalid expected_route {case.get('expected_route')!r}",
        )
        validator.check(
            case.get("expected_behavior") in {"answer", "clarify", "abstain"},
            f"{case_id}: invalid expected_behavior {case.get('expected_behavior')!r}",
        )
        category = case.get("category")
        if category == "analytical":
            validator.check(case.get("expected_route") == "analytical", f"{case_id}: analytical case route mismatch")
            validator.check(case.get("expected_behavior") == "answer", f"{case_id}: analytical case must answer")
        elif category == "knowledge_rag":
            validator.check(case.get("expected_route") == "general", f"{case_id}: RAG case route mismatch")
            validator.check(case.get("expected_behavior") == "answer", f"{case_id}: RAG case must answer")
        elif category == "hybrid":
            validator.check(case.get("expected_route") == "hybrid", f"{case_id}: hybrid case route mismatch")
            validator.check(case.get("expected_behavior") == "answer", f"{case_id}: hybrid case must answer")
        elif category == "unsupported_or_ambiguous":
            validator.check(
                case.get("expected_behavior") in {"clarify", "abstain"},
                f"{case_id}: unsupported/ambiguous case must clarify or abstain",
            )
            validator.check(
                case.get("route_is_acceptance_gate") is False,
                f"{case_id}: unsupported/ambiguous route should not be an acceptance gate",
            )
        validator.check(
            isinstance(case.get("acceptance_criteria"), list)
            and len(case.get("acceptance_criteria", [])) > 0,
            f"{case_id}: acceptance_criteria must be a non-empty list",
        )
        validator.check(
            isinstance(case.get("expected_evidence"), list)
            and len(case.get("expected_evidence", [])) > 0,
            f"{case_id}: expected_evidence must be a non-empty list",
        )
        selected_period = case.get("selected_period", {})
        validator.check(
            selected_period.get("period_relevance")
            in {
                "required",
                "not_used_general_route",
                "requested_but_unsupported",
                "needed_but_underspecified",
            },
            f"{case_id}: invalid period_relevance {selected_period.get('period_relevance')!r}",
        )

    # ---- Raw data loading and integrity checks ----
    pricing = load_pricing(repo_root, validator)
    products = load_usage(
        repo_root,
        "data/products_usage_84_days.csv",
        pricing,
        ["date", "product", "division", "service"],
        validator,
    )
    internal = load_usage(
        repo_root,
        "data/internal_usage_84_days.csv",
        pricing,
        ["date", "division", "service"],
        validator,
    )
    backup_products = load_usage(
        repo_root,
        "data/products_usage_84_days_backup_before_time_fix.csv",
        pricing,
        ["date", "product", "division", "service"],
        validator,
    )
    backup_internal = load_usage(
        repo_root,
        "data/internal_usage_84_days_backup_before_time_fix.csv",
        pricing,
        ["date", "division", "service"],
        validator,
    )

    product_daily_budget = load_budget(repo_root, "data/Products_Daily_Budget.csv", validator=validator)
    internal_daily_budget = load_budget(repo_root, "data/Internal_Daily_Budget.csv", validator=validator)
    product_weekly_budget = load_budget(repo_root, "data/Products_Weekly_Budgets.csv", validator=validator)
    product_monthly_budget = load_budget(repo_root, "data/Products_Monthly_Budget.csv", validator=validator)
    internal_weekly_budget = load_budget(repo_root, "data/Internal_Weekly_Budget.csv", validator=validator)
    internal_monthly_budget = load_budget(repo_root, "data/Internal_Monthly_Budget.csv", validator=validator)

    product_dates = sorted({row["date"] for row in products})
    internal_dates = sorted({row["date"] for row in internal})
    service_names = sorted(pricing.keys())
    week_labels = sorted({row["week"] for row in products}, key=lambda value: int(value.split()[1]))
    month_labels = sorted({row["month"] for row in products})

    def duplicate_key_count(rows: list[dict[str, Any]], fields: list[str]) -> int:
        counts = Counter(tuple(row[field] for field in fields) for row in rows)
        return sum(1 for count in counts.values() if count > 1)

    product_duplicate_keys = duplicate_key_count(products, ["date", "product", "division", "service"])
    internal_duplicate_keys = duplicate_key_count(internal, ["date", "division", "service"])
    missing_price_count = sum(1 for row in products + internal if row["service"] not in pricing)
    unit_mismatch_count = sum(
        1
        for row in products + internal
        if row["service"] in pricing and row["usage_unit"] != pricing[row["service"]]["unit"]
    )

    validator.check(product_dates == internal_dates, "Product and internal usage date sets differ")
    validator.check(product_dates[0] == "2025-01-01", f"Unexpected first usage date: {product_dates[0]}")
    validator.check(product_dates[-1] == "2025-03-23", f"Unexpected last usage date: {product_dates[-1]}")
    validator.check(len(product_dates) == 82, f"Expected 82 dates in current usage data, found {len(product_dates)}")
    validator.check(len(week_labels) == 12, f"Expected 12 week labels, found {len(week_labels)}")
    validator.check(len(month_labels) == 3, f"Expected 3 month labels, found {len(month_labels)}")
    validator.check("Azure" not in service_names, "Azure unexpectedly appears in pricing data")
    validator.check(
        all(row["service"].lower() != "azure" for row in products + internal),
        "Unexpected Azure rows in usage data",
    )

    for usage_name, rows in [
        ("products_usage_84_days.csv", products),
        ("internal_usage_84_days.csv", internal),
    ]:
        headers = {column.lower() for column in read_csv_rows(repo_root / "data" / usage_name)[0].keys()}
        validator.check(
            not any("forecast" in column for column in headers),
            f"{usage_name}: forecast columns unexpectedly present",
        )
        # Date -> (day, week, month) mapping must be deterministic.
        mapping: dict[str, tuple[str, str, str]] = {}
        for row in rows:
            date_key = row["date"]
            value = (row["day"], row["week"], row["month"])
            if date_key in mapping:
                validator.check(mapping[date_key] == value, f"{usage_name}: inconsistent date mapping for {date_key}")
            else:
                mapping[date_key] = value

    # ---- Budget reconciliation evidence ----
    reconciliation: dict[str, Any] = {
        "daily_budget_leaf_reconciliation": {
            "products": reconcile_daily_budget_leaf(
                products,
                product_daily_budget,
                ["date", "product", "division"],
                ["Date", "Product", "Division"],
            ),
            "internal": reconcile_daily_budget_leaf(
                internal,
                internal_daily_budget,
                ["date", "division"],
                ["Date", "Division"],
            ),
        },
        "weekly_monthly_budget_vs_usage": {},
    }
    for key, usage_rows, budget_rows, usage_field, budget_field, backup_rows in [
        (
            "products_weekly",
            products,
            product_weekly_budget,
            "week",
            "Week",
            backup_products,
        ),
        (
            "products_monthly",
            products,
            product_monthly_budget,
            "month",
            "Month",
            backup_products,
        ),
        (
            "internal_weekly",
            internal,
            internal_weekly_budget,
            "week",
            "Week",
            backup_internal,
        ),
        (
            "internal_monthly",
            internal,
            internal_monthly_budget,
            "month",
            "Month",
            backup_internal,
        ),
    ]:
        reconciliation["weekly_monthly_budget_vs_usage"][key] = {
            "vs_current_usage": period_budget_diff(
                usage_rows, budget_rows, usage_field, budget_field
            ),
            "vs_backup_before_time_fix": period_budget_diff(
                backup_rows, budget_rows, usage_field, budget_field
            ),
        }
        current_diff = reconciliation["weekly_monthly_budget_vs_usage"][key]["vs_current_usage"][
            "sum_abs_diff_usd"
        ]
        if current_diff > 0:
            validator.warnings.append(
                f"{key}: budget Actual Cost differs from current usage by sum|diff|=${current_diff:.2f}; "
                "weekly/monthly budgets are stale relative to the corrected 82-day calendar."
            )

    for key, item in reconciliation["daily_budget_leaf_reconciliation"].items():
        validator.check(
            item["mismatched_leaf_keys"] == 0,
            f"{key} daily budget leaf costs do not reconcile to usage: {item}",
        )
        validator.check(
            item["duplicate_budget_keys"] == 0,
            f"{key} daily budget has duplicate keys",
        )

    # ---- Corpus loading ----
    chunks_path = repo_root / "data" / "chunks_general_questions.json"
    validator.check(chunks_path.exists(), f"Missing corpus file: {chunks_path}")
    all_chunks: list[dict[str, Any]] = json.loads(chunks_path.read_text(encoding="utf-8"))
    validator.check(len(all_chunks) == 65, f"Expected 65 corpus chunks, found {len(all_chunks)}")
    chunk_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for chunk in all_chunks:
        key = (str(chunk.get("filename")), str(chunk.get("chunk_id")))
        validator.check(key not in chunk_lookup, f"Duplicate corpus chunk key: {key}")
        chunk_lookup[key] = chunk
    doc_lines_cache: dict[str, list[str]] = {}

    # ---- Per-case validation and independent calculation ----
    case_reports: list[dict[str, Any]] = []
    for case in cases:
        case_id = case["case_id"]
        case_errors_before = len(validator.errors)
        validate_selection(
            case_id,
            case.get("selected_period", {}),
            products,
            internal,
            validator,
        )

        result: dict[str, Any] = {"facts": {}, "row_counts": {}, "diagnostics": {}}
        v11_dev_case = is_v11 and case["split"] == "development"
        if case["category"] in {"analytical", "hybrid"}:
            result = compute_case_facts(case_id, products, internal, product_daily_budget)
            if not v11_dev_case:
                compare_facts(case["expected_facts"], result["facts"], case_id, validator.errors)
                validator.checks_run += 1
                if len(validator.errors) != case_errors_before:
                    # compare_facts does not increment per-field checks, so count once above.
                    pass
        else:
            # RAG and unsupported/ambiguous cases have no raw numeric calculation.
            if not v11_dev_case:
                validator.check(
                    isinstance(case.get("expected_facts"), dict) and len(case["expected_facts"]) > 0,
                    f"{case_id}: expected_facts must be non-empty",
                )
        if v11_dev_case:
            validate_dev_v11_case(
                case,
                result,
                dataset.get("tolerances", {}),
                validator,
            )

        # Case-specific schema checks for abstention/clarification evidence.
        if case_id == "DEV-U01":
            if v11_dev_case:
                services_fact = next(
                    (
                        fact
                        for fact in case.get("optional_facts", [])
                        if isinstance(fact, dict) and fact.get("fact_id") == "known_aws_services_list"
                    ),
                    None,
                )
                validator.check(
                    isinstance(services_fact, dict),
                    "DEV-U01 known_aws_services optional fact is missing",
                )
                actual_services = services_fact.get("value", []) if isinstance(services_fact, dict) else []
                validator.check(
                    isinstance(actual_services, list) and sorted(actual_services) == service_names,
                    "DEV-U01 known_aws_services does not match raw pricing service universe",
                )
            else:
                validator.check(
                    sorted(case["expected_facts"].get("known_aws_services", [])) == service_names,
                    "DEV-U01 known_aws_services does not match raw pricing service universe",
                )
            validator.check("Azure" not in service_names, "DEV-U01: Azure should be absent from data")
        elif case_id == "HELD-U01":
            validator.check(
                case["expected_facts"].get("available_data_end_date") == product_dates[-1],
                "HELD-U01 available_data_end_date does not match raw usage max date",
            )
            validator.check(
                case["expected_facts"].get("forecast_available") is False,
                "HELD-U01 forecast_available should be false",
            )
        elif case_id == "HELD-U02":
            validator.check(len(week_labels) == 12, "HELD-U02 expected 12 distinct weeks")

        validate_evidence(
            repo_root,
            case,
            result,
            doc_lines_cache,
            chunk_lookup,
            all_chunks,
            validator,
            counters,
        )

        case_reports.append(
            {
                "case_id": case_id,
                "split": case["split"],
                "category": case["category"],
                "expected_route": case["expected_route"],
                "expected_behavior": case["expected_behavior"],
                "status": "PASS" if len(validator.errors) == case_errors_before else "FAIL",
                "expected_facts": case.get("expected_facts"),
                "required_facts": case.get("required_facts"),
                "optional_facts": case.get("optional_facts"),
                "prohibited_claims": case.get("prohibited_claims"),
                "computed_facts": result.get("facts", {}),
                "row_counts": result.get("row_counts", {}),
                "diagnostics": result.get("diagnostics", {}),
                "errors": validator.errors[case_errors_before:],
            }
        )

    report = {
        "dataset_file": dataset_path.relative_to(repo_root).as_posix()
        if dataset_path.is_relative_to(repo_root)
        else str(dataset_path),
        "dataset_name": dataset.get("dataset_name"),
        "dataset_version": dataset.get("dataset_version"),
        "dataset_sha256": dataset_sha256,
        "split_canonical_sha256": split_canonical_sha256,
        "preservation_checks": preservation_checks,
        "status": "PASS" if not validator.errors else "FAIL",
        "validation_scope": "Local-only static/data validation; no paid APIs, AWS operations, dependency installs, or legacy agent imports.",
        "checks_run": validator.checks_run,
        "errors": validator.errors,
        "warnings": validator.warnings,
        "summary": {
            "case_count": len(cases),
            "categories": dict(categories),
            "splits": dict(splits),
            "routes": dict(Counter(case.get("expected_route") for case in cases)),
            "behaviors": dict(Counter(case.get("expected_behavior") for case in cases)),
            "product_usage_rows": len(products),
            "internal_usage_rows": len(internal),
            "product_dates": [product_dates[0], product_dates[-1]],
            "product_date_count": len(product_dates),
            "services": service_names,
            "weeks": week_labels,
            "months": month_labels,
            "corpus_chunks": len(all_chunks),
            "corpus_documents": len({chunk.get("filename") for chunk in all_chunks}),
            "knowledge_evidence_entries": counters["knowledge_evidence_entries"],
            "knowledge_phrases_checked": counters["knowledge_phrases_checked"],
            "raw_computation_evidence_entries": counters["raw_computation_evidence"],
            "raw_schema_evidence_entries": counters["raw_schema_evidence"],
            "all_chunks_have_unique_file_chunk_id": len(chunk_lookup) == len(all_chunks),
            "development_required_facts": sum(len(case.get("required_facts", [])) for case in development_cases),
            "development_optional_facts": sum(len(case.get("optional_facts", [])) for case in development_cases),
            "development_prohibited_claims": sum(len(case.get("prohibited_claims", [])) for case in development_cases),
        },
        "data_integrity": {
            "pricing_services": {
                service: {
                    "usage_unit": info["unit"],
                    "unit_price_usd": str(info["price"]),
                }
                for service, info in sorted(pricing.items())
            },
            "product_usage_total_cost_usd": money_float(total(products)),
            "internal_usage_total_cost_usd": money_float(total(internal)),
            "product_usage_duplicate_keys": product_duplicate_keys,
            "internal_usage_duplicate_keys": internal_duplicate_keys,
            "missing_prices": missing_price_count,
            "unit_mismatches": unit_mismatch_count,
            "negative_or_zero_usage_rows": {
                "products": sum(1 for row in products if row["usage_decimal"] <= 0),
                "internal": sum(1 for row in internal if row["usage_decimal"] <= 0),
            },
            "schema_facts": {
                "service_universe": service_names,
                "azure_present": False,
                "product_usage_date_min": product_dates[0],
                "product_usage_date_max": product_dates[-1],
                "internal_usage_date_min": internal_dates[0],
                "internal_usage_date_max": internal_dates[-1],
                "current_usage_date_count": len(product_dates),
                "backup_usage_date_count": len({row["date"] for row in backup_products}),
                "distinct_week_count": len(week_labels),
                "forecast_fields_present": False,
            },
        },
        "budget_reconciliation": reconciliation,
        "cases": case_reports,
        "notes": [
            "Actual cost is computed independently as usage_value * unit_price_usd from aws_pricing.csv using Decimal arithmetic.",
            "Final totals are rounded to cents; per-row budget rounding can create small differences already absorbed by the $0.05 tolerance.",
            "Weekly/monthly budget Actual Cost matches the pre-time-fix backup usage totals, not the current corrected usage; those budget files are not used for weekly/monthly ground-truth budget cases.",
            "Knowledge evidence checks verify each required phrase appears in both the cited document line range and the corresponding corpus chunk.",
            "No existing agent, evaluation harness, or legacy module was imported or executed by this script.",
        ],
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Dataset: {report['dataset_file']} (version {report['dataset_version']})")
    print(f"Status: {report['status']}")
    print(f"Cases: {len(cases)} | splits={dict(splits)} | categories={dict(categories)}")
    print(f"Checks run: {validator.checks_run} | errors: {len(validator.errors)} | warnings: {len(validator.warnings)}")
    for warning in validator.warnings:
        print(f"WARNING: {warning}")
    if validator.errors:
        for error in validator.errors[:50]:
            print(f"ERROR: {error}")
        if len(validator.errors) > 50:
            print(f"... and {len(validator.errors) - 50} more errors (see report)")
    else:
        print("All dataset consistency and ground-truth checks passed.")
    print(f"Report: {report_path}")
    return 0 if not validator.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
