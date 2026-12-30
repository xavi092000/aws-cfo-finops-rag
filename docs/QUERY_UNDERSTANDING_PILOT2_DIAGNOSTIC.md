# GEO2 Query Understanding pilot 2 — 2026-12-23
Pinned generator GPT-4.1-mini and judge GPT-5.4 unchanged.
Four of six plans accepted: A01, A02, R01, U11. Inspection of final plans
supports the expected intents for these four. H01 blocked at Pydantic
behavior literal_error twice; no judge invocation. U01 first attempt
invalid comparison tasks; second attempt clarified but judge rejected,
assuming previous reporting period meant previous week. The expected
behavior calls for clarification of ambiguous comparator, metric and scope.
The judge also correctly noticed that asking the user to repeat Week 4
was unnecessary. It cannot authorize expansion beyond selected period.
No API transport error in this pilot. 9 generator / 5 judge calls;
14,754 + 2,718 input tokens; 620 + 174 completion tokens; 18,266 total.
Sum reported API latencies 24.731 seconds (not end-to-end). No monetary
cost claimed. Gate pass count is not formal accuracy.

## V3
Structured Outputs strict JSON schema for generator, rather than JSON mode.
All wire keys required, nullable when appropriate; filter wire shape fixed
to product/division/service with null for unused, then only null slots removed.
The Pydantic contract and business constraints remain enforced, including
strict filter strings, selected-period constraint and fail-closed gate.
No auto-repair of invalid values, no semantic bypass.
Generator and judge instructions clarify hard period boundaries, no
unspecified scope/metric/reporting cadence, and clarification only for
missing facts; no case-specific IDs, answers or gold passed into prompt.
Judge model unchanged, judge transport unchanged. No held-out used.
7 additional unit tests; 40 isolated QU/catalog tests passed in our workspace.
Structured-output compatibility with the live endpoint has not been verified.
Same six development cases should be re-run under same model IDs, fresh file.
Do not interpret improvements on these repeatedly observed questions as
generalization. Then freeze prompt candidate before evaluating wider dev.
Calibrate judge with separate independently labeled examples, including
incorrect plans and unnecessary clarifications, before claiming reliability.
