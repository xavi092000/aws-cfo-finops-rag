# Recorded V4 plan replay
Prerequisites: installed QU V3/V4, GEO2 benchmark and Analytical Engine V1.
Run:
python -m unittest discover -s operator_tests -p "test_analytical_engine*.py" -v
python -m evaluations.analytical_engine_replay --input outputs/query_understanding/geo2-v4-regression/results.json --output outputs/analytical_engine/replay-v4.json

No network or model calls. Validates complete targeted V4 cohort (16 development IDs) and recorded last semantic gate approval. Recorded approvals are not cryptographic proof. Replays only the 9 analytical/hybrid cases, 28 expected numerical claims. The executor receives saved gate output and benchmark selection, never expected numerical answers. Score compares scope, entity, period, metric, unit, rank and tolerance, and verifies route. 7 knowledge/safety cases excluded; any unexpected analytical tasks flagged, never executed. Hybrid knowledge tasks remain pending. This is a targeted recorded-plan replay, not full pipeline integration or generalization. No held-out access. New files only.
