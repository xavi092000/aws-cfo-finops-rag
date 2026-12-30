"""Local presentation payload for the guided web workspace.

All figures come from the checked-in CSV files through ``finops_app.reporting``
and the existing ``graph_narration`` text. No AWS, Power BI or paid API is
contacted here. Chart rows and narration segments share the same filtered
frames so the active chart and the spoken/written narration stay aligned.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from finops_app import reporting as _reporting
from finops_app.selection import canonical_selection, selection_label


def _round(value) -> float:
    return round(float(value), 2)


def _natural_key(value):
    text = str(value)
    numbers = re.findall(r"\d+", text)
    return (int(numbers[0]) if numbers else 10**9, text)


def _product_frame(root: Path, canonical: dict):
    frame = _reporting._filter(
        _reporting._load_budget(root, "Products_Daily_Budget.csv"), canonical)
    for column in ("actual_cost_usd", "allocated_budget_usd", "variance_usd"):
        if column not in frame.columns:
            frame[column] = 0.0
    return frame


def _product_chart(products):
    title = "Top Cost Variance by Product"
    if products.empty:
        return {"id": "product", "title": title, "unit": "USD", "available": False,
                "rows": [], "note": "Aucune donnée produit pour cette période."}
    grouped = (
        products.groupby("product", dropna=False)[
            ["actual_cost_usd", "allocated_budget_usd", "variance_usd"]]
        .sum()
        .reset_index()
        .sort_values("variance_usd", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    rows = [
        {
            "label": str(row.get("product", "DATA_NOT_AVAILABLE")),
            "actual_cost_usd": _round(row.get("actual_cost_usd", 0.0)),
            "allocated_budget_usd": _round(row.get("allocated_budget_usd", 0.0)),
            "variance_usd": _round(row.get("variance_usd", 0.0)),
        }
        for _, row in grouped.head(5).iterrows()
    ]
    return {"id": "product", "title": title, "unit": "USD", "available": bool(rows),
            "rows": rows, "sort": "variance_desc"}


def _service_chart(root: Path, canonical: dict):
    title = "Top Cost by Service"
    services = _reporting._load_service_costs(root, canonical)
    if services.empty:
        return {"id": "service", "title": title, "unit": "USD", "available": False,
                "rows": [], "note": "Coûts par service indisponibles pour cette période."}
    grouped = (
        services.groupby("service", dropna=False)[["actual_cost_usd"]]
        .sum()
        .reset_index()
        .sort_values("actual_cost_usd", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    rows = [
        {"label": str(row.get("service", "DATA_NOT_AVAILABLE")),
         "actual_cost_usd": _round(row.get("actual_cost_usd", 0.0))}
        for _, row in grouped.head(5).iterrows()
    ]
    return {"id": "service", "title": title, "unit": "USD", "available": bool(rows),
            "rows": rows, "sort": "actual_desc"}


def _trend_chart(products, canonical: dict):
    title = "Cost Vs Budget Trend"
    if products.empty:
        return {"id": "trend", "title": title, "unit": "USD", "available": False,
                "periods": [], "kpis": None,
                "note": "Tendance indisponible pour cette période."}
    mode = canonical["mode"]
    working = products.copy()
    if mode == "days":
        key = "date" if "date" in working.columns else "day"
        working["_label"] = working[key].astype(str)
        grouped = (working.groupby("_label", dropna=False)[
            ["actual_cost_usd", "allocated_budget_usd", "variance_usd"]]
            .sum().reset_index().sort_values("_label", kind="stable"))
        periods = [
            {"label": str(row["_label"]),
             "actual_cost_usd": _round(row["actual_cost_usd"]),
             "allocated_budget_usd": _round(row["allocated_budget_usd"]),
             "variance_usd": _round(row["variance_usd"])}
            for _, row in grouped.iterrows()
        ]
    elif mode == "weeks":
        working["_week_num"] = working["week"].astype(int)
        grouped = (working.groupby("_week_num", dropna=False)[
            ["actual_cost_usd", "allocated_budget_usd", "variance_usd"]]
            .sum().reset_index().sort_values("_week_num", kind="stable"))
        periods = [
            {"label": f"Week {int(row['_week_num'])}",
             "actual_cost_usd": _round(row["actual_cost_usd"]),
             "allocated_budget_usd": _round(row["allocated_budget_usd"]),
             "variance_usd": _round(row["variance_usd"])}
            for _, row in grouped.iterrows()
        ]
    else:
        key = "month" if "month" in working.columns else None
        if key is None:
            grouped = None
        else:
            working["_month_label"] = working[key].astype(str)
            grouped = (working.groupby("_month_label", dropna=False)[
                ["actual_cost_usd", "allocated_budget_usd", "variance_usd"]]
                .sum().reset_index())
            grouped["_sort"] = grouped["_month_label"].map(_natural_key)
            grouped = grouped.sort_values("_sort", kind="stable")
        periods = [] if grouped is None else [
            {"label": str(row["_month_label"]),
             "actual_cost_usd": _round(row["actual_cost_usd"]),
             "allocated_budget_usd": _round(row["allocated_budget_usd"]),
             "variance_usd": _round(row["variance_usd"])}
            for _, row in grouped.iterrows()
        ]
    total_actual = float(products["actual_cost_usd"].sum())
    total_budget = float(products["allocated_budget_usd"].sum())
    total_variance = float(products["variance_usd"].sum())
    variance_pct = (total_variance / total_budget * 100.0) if total_budget > 0 else 0.0
    return {
        "id": "trend", "title": title, "unit": "USD", "available": True,
        "periods": periods,
        "kpis": {
            "actual_cost_usd": _round(total_actual),
            "allocated_budget_usd": _round(total_budget),
            "variance_usd": _round(total_variance),
            "variance_pct": _round(variance_pct),
        },
    }


_SEGMENTS = [
    ("intro", None, "Vue d'ensemble"),
    ("product", "product", "Top Cost Variance by Product"),
    ("service", "service", "Top Cost by Service"),
    ("trend", "trend", "Cost Vs Budget Trend"),
    ("recommendation", None, "Recommandation"),
]


def split_narration(text: str) -> list[dict]:
    """Split the existing narration into ordered graph-aligned segments.

    Paragraphs are preserved byte-for-byte (joined with ``\\n\\n``) so the
    concatenation of segments equals the original narration. Unknown layouts
    fall back to one overview segment rather than inventing content.
    """
    if not isinstance(text, str) or not text:
        return []
    paragraphs = text.split("\n\n")
    buckets = {key: [] for key, _, _ in _SEGMENTS}
    current = "intro"
    for paragraph in paragraphs:
        stripped = paragraph.strip()
        if "chart titled Top Cost Variance by Product" in stripped:
            current = "product"
        elif "chart titled Top Cost by Service" in stripped:
            current = "service"
        elif "chart titled Cost Vs Budget Trend" in stripped:
            current = "trend"
        elif stripped.startswith("Recommended focus:"):
            current = "recommendation"
        buckets[current].append(paragraph)
    segments = []
    for key, chart, title in _SEGMENTS:
        if buckets[key]:
            segments.append({
                "id": key,
                "chart": chart,
                "title": title,
                "text": "\n\n".join(buckets[key]),
            })
    if not segments:
        return [{"id": "overview", "chart": None, "title": "Narration", "text": text}]
    return segments


def build_analysis(selection, root) -> dict:
    root = Path(root)
    canonical = canonical_selection(selection)
    preview = _reporting.preview_summary(canonical, root)
    narration = _reporting.generate_narration(canonical, root)
    products = _product_frame(root, canonical)
    charts = {
        "product": _product_chart(products),
        "service": _service_chart(root, canonical),
        "trend": _trend_chart(products, canonical),
    }
    for key, scope in (("product", "products"), ("service", "internal"), ("trend", "products")):
        charts[key]["scope"] = scope
    segments = split_narration(narration)
    limitations = [
        "Aperçu calculé depuis les CSV locaux : aucune synchronisation réelle "
        "Athena ou Power BI n'est effectuée dans ce parcours (opérations simulées).",
    ]
    if not charts["service"]["available"]:
        limitations.append("Coûts par service indisponibles pour la période ; "
                           "la narration existante le signale sans chiffre inventé.")
    payload = {
        "selection": canonical,
        "label": selection_label(canonical),
        "simulation": True,
        "external_sync": False,
        "source": {
            "kind": "local_csv_preview",
            "label": "Aperçu local CSV — pas Power BI en direct",
            "simulation": True,
        },
        "preview": preview,
        "charts": charts,
        "narration": {
            "text": narration,
            "segments": segments,
            "chart_order": ["product", "service", "trend"],
        },
        "limitations": limitations,
    }
    digest = hashlib.sha256(json.dumps(
        {"selection": canonical, "preview": preview, "narration": narration, "charts": charts},
        sort_keys=True, ensure_ascii=False, default=str,
    ).encode("utf-8")).hexdigest()[:16]
    payload["analysis_id"] = digest
    return payload
