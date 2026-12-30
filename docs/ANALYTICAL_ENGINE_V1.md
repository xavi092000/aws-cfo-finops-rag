# Analytical engine V1 — development handoff

This is an additive patch; no changes to the legacy runtime, query understanding V3/V4, golden data, or retrieval. The production-oriented entry is AnalyticalEngine.execute_validated(gate_result, selected_period); the direct execute_plan entry is for trusted offline oracle plans only. Hybrid knowledge questions are returned pending. No answer generation or semantic validation is implemented here.

Actual cost = sum(raw usage × matching local unit price), using Decimal with 40-digit working precision. Product and internal scopes are independent. Daily unfiltered budget uses allocated daily values only, with exact usage/budget leaf coverage; do not use exported actual/variance. Ranking ties use ascending entity name. Change = later minus earlier; percentage uses earlier. Share returns the filtered cost, unfiltered dataset total and percentage. Outputs are keyed claims with metric, scope, period, entity, unit, rank, two-decimal values and task-level source/row-count evidence. Missing matches, prices, duplicate leaves, inadequate rankings, unavailable periods and zero denominators fail closed. The catalog checks observed period coverage, not a comprehensive external data completeness guarantee.

Run with the existing project venv:
- python -m unittest discover -s operator_tests -p "test_analytical_engine.py" -v
- python -m evaluations.analytical_engine_benchmark --oracle --output outputs/analytical_engine/oracle-v1.json

Oracle: 48 development analytical/hybrid cases, 131 expected claims, frozen QU references passed as plans; expected numerical values used only by the scorer after execution. It measures execution under correct plans, not end-to-end correctness. No paid/API calls, no model loading, no AWS operations, no held-out cases. Full local CSVs unavailable in patch-building workspace; real-data oracle results must be obtained on Félix's machine. Do not overwrite prior runs.
