# GEO2 query understanding pilot 1 — 2026-12-23
Catalog preflight: 80 cases, 21 periods, both daily budget sources available
for 21/21. Local unit tests 26/26. Live six-case pilot used pinned
gpt-4.1-mini-2025-04-14 generator, gpt-5.4-2026-03-05 judge.
A01, A02, H01: first attempt valid, judge pass; manual plan inspection shows
correct requested scope, metrics, grouping, period and hybrid split.
R01: schema rejected twice. U01: attempted tasks outside selected period,
then schema rejected. U11: unknown product filter, then schema rejected.
No judge call on these three cases; no evidence of its rejection ability.
Five schema rejections, two catalog rejections, three accepted plans.
Exact Pydantic failure categories were hidden in v1; cannot establish whether
invalid JSON or valid JSON with invalid shape was responsible.
No formal pass score, no held-out cases, no calculations or retrieval executed.

## v2 corrective patch
Generator gets explicit JSON-mode transport, examples of general, clarify,
abstain shape, and sanitized field-specific validation feedback.
Keep judge model, judge prompt, schema constraints and max attempts unchanged.
Record candidate before catalog rejection; record API error classes only,
finish reason, real token counts when supplied, latency per model call.
No estimates, no full provider errors, no secret keys. No reference data sent
to models. JSON mode improves syntactic compliance, not semantic accuracy.
Seven new offline tests; 33 total QU/catalog tests pass in our environment.
No live calls executed for this patch. Must re-run same six cases with same
models, new output file, for a paired development-only comparison. This is
tuning on observed dev cases; generalization not established.
