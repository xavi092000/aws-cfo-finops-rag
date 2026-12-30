# GEO2 — Query Understanding / Semantic Validation Gate (2026-12-23)

Decision: LLM-based interpretation and a second, independent semantic gate
in the operational pipeline, before Task Planning. Pydantic and the data
catalog enforce separate deterministic checks. The judge receives original
question, selected period, catalog and candidate only; never the expected
answers. No engine tool access in this stage.

## Delivery
- operator_runtime/query_understanding.py: typed plans for aggregate, rank,
  compare, share, independent knowledge queries and non-answer behaviors.
- Catalog accepts observed entity values supplied by a future local adapter;
  validates grouping, filter values, daily-budget capability and selected period.
  Supported scope/metric combinations deliberately conservative.
- Correction loop: by default one correction, at most two generator and two
  judge calls; block if missing/malformed verdict, transport error, or retry
  exhaustion. Only validated answer plans can enter execution. Separate ports
  enforced; different model identity is not yet enforced by an adapter.
- 15 unit tests passed on Pydantic 2.13.4 using scripted fake models.
- Existing candidate-v2, baseline results and benchmark files are untouched.
  No live calls, AWS calls, installations, commits or held-out reads.

## Current constraints
This is an isolated pipeline stage, **not** a production integration or
measurement of LLM accuracy. No real model adapter, no actual dataset catalog
loading, no engine dispatch, no calibrated judge yet. The catalog fixture is
synthetic; it does not prove real values are available. Period equality is
conservative; independent subperiod tasks, richer financial operations and
filter-level budgets require explicit future contracts. The judge output is
advisory and may itself be wrong. No latency, cost or quality improvement
is claimed.

## Next
1. Verify actual CSV headers and supported entities locally; build a read-only
   catalog adapter and bind two explicitly selected model IDs, with API logging
   sanitized and bounded. Do not expose reference claims to the live pipeline.
2. Add reference intent annotations for 80 development cases, verify separately
   against question and existing ground truth, then compare LLM without/with
   semantic gate. Use deterministic field comparisons plus human semantic
   review and an independently calibrated evaluation judge where necessary.
3. Only then dispatch approved plans into a deterministic analytical engine
   and retrieval adapter. Keep 40 GEO2 held-out cases sealed until freeze.

Baseline GEO2 candidate-v2: 80 dev cases; 64/64 answer-route matches;
56/80 behavior matches; 18/131 expected numerical literals;
43.75% passage coverage; no formal semantic pass rate.
