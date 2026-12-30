# CFO FinOps — Query Understanding V4 candidate
Date: 2026-12-23.
V3 runtime, models, reference annotations, and benchmark files remain unchanged.
V3 baseline: 80 cases, 39 exact, 19 review, 6 literal mismatch, 16 blocked.
10/16 blocked cases implicated rank-only fields in non-rank operations.

## New runtime
- operator_runtime/query_understanding_v4.py: operation-specialized strict
  transport schema (nested anyOf; aggregate, rank, compare, share).
  Only legal operation fields exist on each variant. Nullable fixed filter slots
  are normalized; an illegal field is rejected, not silently removed.
- Existing frozen Pydantic models, catalog checks and fail-closed semantic gate
  still enforce business constraints. Same model IDs, retry ceiling and API cap.
- Both models receive explicit operation semantics, unavailable data categories
  grounded in confirmed CSV schemas and observed date bounds/week mapping
  from local usage records. Unknown parsed date bounds block preflight.
  The semantic gate checks intent, not later grounding/response wording.
- Share-equivalence is supplementary to the unchanged exact-reference scorer;
  only same-scope/period/filter redundant actual aggregates around the same
  share are recognized. Downstream executor must actually return denominator
  and numerator; no numerical accuracy claim.

## Regression
New runner with 16 development cases: 12 selected V3 errors/divergences
(A07 A16 A29 H09 H10 H11 A06 U01 U05 U06 U09 U13) and 4 controls
(A01 R01 H01 U11). Same pinned generator and judge. Selected/adaptive regression,
not unbiased evaluation. It retains raw trace status and old strict score plus
share equivalence flag; clarification/paraphrase still needs independent review.
Manifest freezes versions, raw data hashes, reference hashes and case order;
journal does not retry completed or interrupted cases automatically.
--check is offline and verifies frozen V3, data period, actual CSV calendar and
schema. --live --batch-size 16 allows at most 64 API calls, SDK retries disabled;
a separate --all-development run is available only with distinct output dir.

## Evidence
12 V4 unit tests pass, including strict variants, 80 reference round trips,
illegal field rejection, comparison validation, calendar context, share
equivalence, and no reference leakage. Local jsonschema validated 80/80
reference-shaped wire examples. No live calls, AWS, held-out reads, commits.
Actual CSV date parsing and server support of nested strict schema not yet tested
on user's environment. Judge calibration and executor remain pending.
