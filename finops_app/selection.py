"""Period selection for the unified FinOps entry point.

Programmatic selections follow the V3 period contract (`normalize_selection`).
The interactive walkthrough keeps the legacy day/week/month guardrails, including
week-1 holiday closure rules and block-bounded week selection.
"""
from __future__ import annotations

import json
from collections.abc import Mapping

from operator_runtime.query_catalog import normalize_selection

BLOCKS = {"A": (1, 2, 3, 4), "B": (5, 6, 7, 8), "C": (9, 10, 11, 12)}
VALID_MONTH_SELECTIONS = ("A", "B", "C", "AB", "BC", "ABC")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEK_1_DAY_LABELS = {
    1: ["Wednesday"],
    2: ["Wednesday", "Thursday"],
    3: ["Wednesday", "Thursday", "Friday"],
    4: ["Wednesday", "Thursday", "Friday", "Saturday"],
}
DAY_LABELS_BY_COUNT = {
    1: ["Monday"],
    2: ["Monday", "Tuesday"],
    3: ["Monday", "Tuesday", "Wednesday"],
    4: ["Monday", "Tuesday", "Wednesday", "Thursday"],
    5: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
    6: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
}


class SelectionError(ValueError):
    """Invalid or unsupported user period selection."""


def _block(value):
    if not isinstance(value, str):
        raise SelectionError("block must be A, B, or C")
    block = value.strip().upper()
    if block not in BLOCKS:
        raise SelectionError("block must be A, B, or C")
    return block


def _int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise SelectionError(f"{name} must be an integer")
    return value


def validate_days(block, week, days) -> dict:
    """Validate a legacy days selection and return its canonical V3 shape."""
    block = _block(block)
    week = _int(week, "week")
    days = _int(days, "days")
    if week not in BLOCKS[block]:
        raise SelectionError(f"Week {week} does not belong to block {block}")
    labels = WEEK_1_DAY_LABELS if week == 1 else DAY_LABELS_BY_COUNT
    if days not in labels:
        limit = 4 if week == 1 else 6
        raise SelectionError(f"For week {week}, days must be between 1 and {limit}")
    result = {"mode": "days", "week": week, "day_labels": list(labels[days])}
    normalize_selection(result)
    return result


def validate_weeks(block, weeks) -> dict:
    """Validate a legacy weeks selection and return its canonical V3 shape."""
    block = _block(block)
    if isinstance(weeks, str):
        values = parse_weeks_input(weeks)
    elif isinstance(weeks, (list, tuple)):
        values = list(weeks)
    else:
        raise SelectionError("Weeks must be a list of integers")
    if not values:
        raise SelectionError("No weeks were selected")
    if len(values) > 3:
        raise SelectionError("You cannot select more than three weeks")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
        raise SelectionError("Weeks must be integers")
    if len(values) != len(set(values)):
        raise SelectionError("Duplicate weeks are not allowed")
    if any(v not in BLOCKS[block] for v in values):
        raise SelectionError(f"Selected weeks must belong to block {block}")
    ordered = sorted(values)
    if any(ordered[i] != ordered[i - 1] + 1 for i in range(1, len(ordered))):
        raise SelectionError("Weeks must be consecutive")
    result = {"mode": "weeks", "weeks": ordered, "number_of_weeks": len(ordered)}
    normalize_selection(result)
    return result


def validate_months(block) -> dict:
    """Validate a monthly block and return its canonical shape.

    The frozen V3 Period contract accepts single months A/B/C. Composite legacy
    blocks AB/BC/ABC stay valid for the legacy Athena/reporting path and are
    translated to equivalent week ranges by ``engine_selection``.
    """
    if not isinstance(block, str):
        raise SelectionError("Monthly block must be A, B, C, AB, BC, or ABC")
    value = block.strip().upper().replace(" ", "")
    if value not in VALID_MONTH_SELECTIONS:
        raise SelectionError("Monthly block must be A, B, C, AB, BC, or ABC")
    result = {"mode": "months", "monthly_block": value}
    if value in {"A", "B", "C"}:
        normalize_selection(result)
    return result


def parse_weeks_input(value) -> list[int]:
    if isinstance(value, str):
        parts = [part for part in value.replace(",", " ").split() if part]
        try:
            return [int(part) for part in parts]
        except ValueError:
            raise SelectionError("Invalid format: enter only week numbers") from None
    if isinstance(value, (list, tuple)):
        try:
            return [int(item) for item in value]
        except (TypeError, ValueError):
            raise SelectionError("Invalid format: enter only week numbers") from None
    raise SelectionError("Invalid format: enter only week numbers")


def canonical_selection(selection) -> dict:
    """Return a canonical, V3-validated selection without extra legacy fields."""
    if not isinstance(selection, Mapping):
        raise SelectionError("selection must be a JSON object")
    mode = selection.get("mode")
    try:
        if mode == "days":
            week = selection.get("week")
            if isinstance(week, bool) or not isinstance(week, int) or not 1 <= week <= 12:
                raise SelectionError("week must be an integer from 1 to 12")
            labels = selection.get("day_labels")
            if labels:
                if not isinstance(labels, (list, tuple)) or not labels:
                    raise SelectionError("day_labels must be a non-empty list")
                if any(not isinstance(day, str) or day not in WEEKDAYS for day in labels):
                    raise SelectionError("day_labels must be valid weekday names")
                if len(set(labels)) != len(labels):
                    raise SelectionError("day_labels must be unique")
                if week == 1 and any(day in {"Monday", "Tuesday"} for day in labels):
                    raise SelectionError("Week 1 is operational from Wednesday")
                result = {"mode": "days", "week": week, "day_labels": list(labels)}
            else:
                count = selection.get("days")
                if isinstance(count, bool) or not isinstance(count, int):
                    raise SelectionError("days must be an integer")
                mapping = WEEK_1_DAY_LABELS if week == 1 else DAY_LABELS_BY_COUNT
                if count not in mapping:
                    raise SelectionError("unsupported number of days for selected week")
                result = {"mode": "days", "week": week, "day_labels": list(mapping[count])}
        elif mode == "weeks":
            weeks = selection.get("weeks")
            if not isinstance(weeks, (list, tuple)) or not weeks:
                raise SelectionError("weeks must be a non-empty list")
            if any(isinstance(w, bool) or not isinstance(w, int) or not 1 <= w <= 12 for w in weeks):
                raise SelectionError("weeks must be integers from 1 to 12")
            if len(set(weeks)) != len(weeks):
                raise SelectionError("Duplicate weeks are not allowed")
            count = selection.get("number_of_weeks")
            if count is not None and (
                    isinstance(count, bool) or not isinstance(count, int)
                    or count != len(weeks)):
                raise SelectionError("number_of_weeks must match the selected weeks")
            result = {"mode": "weeks", "weeks": sorted(weeks), "number_of_weeks": len(weeks)}
        elif mode == "months":
            block = selection.get("monthly_block")
            if not isinstance(block, str):
                raise SelectionError("Monthly block must be A, B, C, AB, BC, or ABC")
            value = block.strip().upper()
            if value not in VALID_MONTH_SELECTIONS:
                raise SelectionError("Monthly block must be A, B, C, AB, BC, or ABC")
            result = {"mode": "months", "monthly_block": value}
            if value in {"A", "B", "C"}:
                normalize_selection(result)
        else:
            raise SelectionError(f"Unsupported period mode: {mode!r}")
        if result["mode"] != "months" or result["monthly_block"] in {"A", "B", "C"}:
            normalize_selection(result)
        return result
    except SelectionError:
        raise
    except (TypeError, ValueError) as exc:
        raise SelectionError(str(exc)) from None


def engine_selection(selection) -> dict:
    """Translate a validated user selection into the frozen V3 Period contract."""
    canonical = canonical_selection(selection)
    if canonical["mode"] == "months" and canonical["monthly_block"] in {"AB", "BC", "ABC"}:
        blocks = {
            "AB": range(1, 9),
            "BC": range(5, 13),
            "ABC": range(1, 13),
        }
        weeks = list(blocks[canonical["monthly_block"]])
        result = {"mode": "weeks", "weeks": weeks, "number_of_weeks": len(weeks)}
        normalize_selection(result)
        return result
    return canonical


def selection_label(selection) -> str:
    canonical = canonical_selection(selection)
    if canonical["mode"] == "days":
        week = canonical["week"]
        labels = canonical["day_labels"]
        if len(labels) == 1:
            span = labels[0]
        else:
            span = f"{labels[0]} to {labels[-1]}"
        return f"Week {week}: {span}"
    if canonical["mode"] == "weeks":
        weeks = canonical["weeks"]
        if len(weeks) == 1:
            return f"Week {weeks[0]}"
        return "Weeks " + ", ".join(str(week) for week in weeks)
    return f"Months block {canonical['monthly_block']}"


def prompt_selection(input_fn=input, output_fn=print) -> dict:
    """Interactive days/weeks/months selection used by the unified CLI."""
    while True:
        output_fn("Select analysis period type: 1=Days, 2=Weeks, 3=Months")
        raw_mode = input_fn("> ")
        choice = str(raw_mode).strip().lower()
        if choice in {"1", "days", "day", "d"}:
            mode = "days"
        elif choice in {"2", "weeks", "week", "w"}:
            mode = "weeks"
        elif choice in {"3", "months", "month", "m"}:
            mode = "months"
        else:
            output_fn("Invalid selection. Please enter 1, 2, or 3.")
            continue
        if mode == "days":
            while True:
                raw_block = str(input_fn("Block (A=weeks 1-4, B=5-8, C=9-12): ")).strip().upper()
                if raw_block in BLOCKS:
                    break
                output_fn("Invalid block. Please choose A, B, or C.")
            while True:
                raw_week = input_fn("Week within this block: ")
                try:
                    week = int(str(raw_week).strip())
                except ValueError:
                    output_fn("The week must be an integer.")
                    continue
                if week not in BLOCKS[raw_block]:
                    output_fn(f"Week {week} does not belong to block {raw_block}.")
                    continue
                limit = 4 if week == 1 else 6
                while True:
                    raw_days = input_fn(
                        f"Number of consecutive operational days (1 to {limit}): ")
                    try:
                        days = int(str(raw_days).strip())
                        return validate_days(raw_block, week, days)
                    except ValueError as exc:
                        output_fn(f"Invalid selection: {exc}")
        elif mode == "weeks":
            while True:
                raw_block = str(input_fn("Block (A=weeks 1-4, B=5-8, C=9-12): ")).strip().upper()
                if raw_block in BLOCKS:
                    break
                output_fn("Invalid block. Please choose A, B, or C.")
            while True:
                raw_weeks = input_fn("Choose 1 to 3 consecutive weeks (example: 5,6): ")
                try:
                    return validate_weeks(raw_block, parse_weeks_input(raw_weeks))
                except SelectionError as exc:
                    output_fn(f"Invalid selection: {exc}")
        else:
            while True:
                raw_block = input_fn("Monthly block (A, B, C, AB, BC, ABC): ")
                try:
                    return validate_months(raw_block)
                except SelectionError as exc:
                    output_fn(f"Invalid selection: {exc}")


def add_selection_arguments(parser) -> None:
    parser.add_argument("--selection-json", help="Canonical or legacy selection as JSON")
    parser.add_argument("--mode", choices=("days", "weeks", "months"))
    parser.add_argument("--block", help="Legacy block A/B/C for days or weeks")
    parser.add_argument("--week", type=int, help="Week number for days mode")
    parser.add_argument("--days", type=int, help="Consecutive day count for days mode")
    parser.add_argument("--day-labels", nargs="+", help="Explicit weekday names for days mode")
    parser.add_argument("--weeks", nargs="+", help="One to three weeks for weeks mode")
    parser.add_argument("--monthly-block", help="Monthly block A/B/C/AB/BC/ABC")


def selection_from_namespace(namespace) -> dict:
    raw_json = getattr(namespace, "selection_json", None)
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            raise SelectionError("selection-json must be valid JSON") from None
        return canonical_selection(parsed)
    mode = getattr(namespace, "mode", None)
    if not mode:
        raise SelectionError("Provide --selection-json or --mode")
    if mode == "days":
        raw = {"mode": "days", "week": getattr(namespace, "week", None)}
        labels = getattr(namespace, "day_labels", None)
        if labels:
            raw["day_labels"] = list(labels)
        else:
            raw["days"] = getattr(namespace, "days", None)
        return canonical_selection(raw)
    if mode == "weeks":
        weeks = parse_weeks_input(getattr(namespace, "weeks", None) or [])
        block = getattr(namespace, "block", None)
        if block:
            return validate_weeks(block, weeks)
        return canonical_selection({"mode": "weeks", "weeks": weeks})
    block = getattr(namespace, "monthly_block", None)
    return canonical_selection({"mode": "months", "monthly_block": block})
