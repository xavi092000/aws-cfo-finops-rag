"""Offline preview, graph narration and markdown reporting from local datasets.

No AWS, Power BI or model network calls happen in this module. Data are read
from the checked-in local CSV files only for the selected period.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from graph_narration import generate_graph_narration
from .selection import canonical_selection, selection_label

_MONTH_WEEKS = {
    "A": range(1, 5),
    "B": range(5, 9),
    "C": range(9, 13),
    "AB": range(1, 9),
    "BC": range(5, 13),
    "ABC": range(1, 13),
}


def _number(value) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0.0
    text = (str(value).strip().replace("\u00a0", "").replace(" ", "")
            .replace("$", "").replace("%", ""))
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if text in {"", "-"}:
        return 0.0
    if "," in text and "." in text:
        text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return 0.0


def _load_budget(root: Path, filename: str) -> pd.DataFrame:
    path = Path(root) / "data" / filename
    frame = pd.read_csv(path, sep=";", dtype=str)
    frame.columns = [str(column).strip() for column in frame.columns]
    rename = {
        "Date": "date", "Day": "day", "Week": "week", "Month": "month",
        "Product": "product", "Division": "division",
        "Actual Cost ($)": "actual_cost_usd",
        "Allocated Budget ($)": "allocated_budget_usd",
        "Variance ($)": "variance_usd",
    }
    frame = frame.rename(columns={k: v for k, v in rename.items() if k in frame.columns})
    if "week" not in frame.columns:
        raise ValueError(f"{filename}: missing Week column")
    frame["week"] = pd.to_numeric(
        frame["week"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    frame = frame.dropna(subset=["week"]).copy()
    frame["week"] = frame["week"].astype(int)
    for column in ("actual_cost_usd", "allocated_budget_usd", "variance_usd"):
        frame[column] = frame[column].map(_number) if column in frame.columns else 0.0
    for column in ("date", "day", "month", "product", "division"):
        if column in frame.columns:
            frame[column] = frame[column].astype(str).str.strip()
    return frame


def _load_service_costs(root: Path, canonical: dict | None = None) -> pd.DataFrame:
    path = Path(root) / "data" / "internal_usage_84_days.csv"
    frame = pd.read_csv(path, dtype=str)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    prices = pd.read_csv(Path(root) / "data" / "aws_pricing.csv", dtype=str)
    prices.columns = [str(column).strip().lower() for column in prices.columns]
    prices["unit_price_usd"] = prices["unit_price_usd"].map(_number)
    frame["week"] = pd.to_numeric(
        frame["week"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    frame = frame.dropna(subset=["week"]).copy()
    frame["week"] = frame["week"].astype(int)
    for column in ("date", "day", "month", "service", "usage_unit"):
        if column in frame.columns:
            frame[column] = frame[column].astype(str).str.strip()
    frame["usage_value"] = frame["usage_value"].map(_number)
    if canonical is not None:
        frame = _filter(frame, canonical)
    merged = frame.merge(prices[["service", "usage_unit", "unit_price_usd"]],
                         on=["service", "usage_unit"], how="left")
    merged["actual_cost_usd"] = (merged["usage_value"] *
                                 merged["unit_price_usd"].fillna(0.0))
    grouped = (merged.groupby("service", dropna=False)["actual_cost_usd"]
               .sum().reset_index())
    grouped["allocated_budget_usd"] = 0.0
    grouped["variance_usd"] = 0.0
    return grouped


def _filter(frame: pd.DataFrame, canonical: dict) -> pd.DataFrame:
    mode = canonical["mode"]
    if mode == "days":
        return frame[(frame["week"] == canonical["week"]) &
                     (frame["day"].isin(canonical["day_labels"]))].copy()
    if mode == "weeks":
        return frame[frame["week"].isin(canonical["weeks"])].copy()
    weeks = set(_MONTH_WEEKS[canonical["monthly_block"]])
    return frame[frame["week"].isin(weeks)].copy()


def preview_summary(selection, root) -> dict:
    """Deterministic local period totals matching the legacy preview intent."""
    canonical = canonical_selection(selection)
    products = _filter(_load_budget(root, "Products_Daily_Budget.csv"), canonical)
    internal = _filter(_load_budget(root, "Internal_Daily_Budget.csv"), canonical)

    def summarize(frame):
        return {
            "rows": int(len(frame)),
            "actual_cost_usd": round(float(frame["actual_cost_usd"].sum()), 2),
            "allocated_budget_usd": round(float(frame["allocated_budget_usd"].sum()), 2),
            "variance_usd": round(float(frame["variance_usd"].sum()), 2),
        }

    return {
        "selection": canonical,
        "label": selection_label(canonical),
        "products": summarize(products),
        "internal": summarize(internal),
    }


def generate_narration(selection, root, *, service_costs=None) -> str:
    """Generate the original graph narration from local period frames."""
    canonical = canonical_selection(selection)
    products = _filter(_load_budget(root, "Products_Daily_Budget.csv"), canonical)
    if service_costs is None:
        services = _load_service_costs(root, canonical)
    else:
        services = (_filter(service_costs, canonical)
                    if "week" in service_costs.columns else service_costs)
    narration_selection = dict(canonical)
    if canonical["mode"] == "days":
        labels = canonical["day_labels"]
        narration_selection["period"] = (labels[0] if len(labels) == 1
                                         else f"{labels[0]} to {labels[-1]}")
    return generate_graph_narration(products, services, services, narration_selection)


def format_report(context: dict) -> str:
    """Render a concise portfolio report without traces, prompts or secrets."""
    selection = canonical_selection(context["selection"])
    label = selection_label(selection)
    result = context.get("result") or {}
    lines = [
        "# FinOps Analysis Report",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "",
        f"## Selection",
        "",
        label,
        "",
        "## Answer",
        "",
    ]
    if result:
        status = result.get("status", "unknown")
        behavior = result.get("behavior")
        lines.append(f"- Status: {status}" + (f" ({behavior})" if behavior else ""))
        if result.get("request_id"):
            lines.append(f"- Request ID: {result['request_id']}")
        if result.get("answer"):
            lines.extend(["", str(result["answer"])])
    else:
        lines.append("No question was asked.")

    preview = context.get("preview")
    if preview:
        lines.extend(["", "## Period Preview", ""])
        for scope in ("products", "internal"):
            values = preview.get(scope, {})
            lines.append(
                f"- {scope}: {values.get('rows', 0)} rows, actual "
                f"{values.get('actual_cost_usd', 0):,.2f} USD, budget "
                f"{values.get('allocated_budget_usd', 0):,.2f} USD, variance "
                f"{values.get('variance_usd', 0):+,.2f} USD")

    narration = context.get("narration")
    if narration:
        lines.extend(["", "## Dashboard Narration", "", str(narration)])
    elif context.get("include_narration"):
        try:
            lines.extend(["", "## Dashboard Narration", "",
                          generate_narration(selection, context["root"])])
        except Exception as exc:
            lines = lines + ["", "## Dashboard Narration", "",
                             f"Unavailable ({type(exc).__name__})."]

    powerbi = context.get("powerbi")
    if powerbi:
        lines.extend(["", "## Power BI", ""])
        lines.append(f"- Status: {powerbi.get('status', 'unknown')}")
        if powerbi.get("url"):
            lines.append(f"- Report link: {powerbi['url']}")
        lines.append("- Note: " + powerbi.get(
            "note", "Report link only; filters and data freshness are not verified."))
    return "\n".join(lines).rstrip() + "\n"


def write_report(path, text: str) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    return str(destination)
