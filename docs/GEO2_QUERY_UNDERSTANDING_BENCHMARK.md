# GEO2 QU V3 benchmark freeze — 2026-12-23
Pilot 3: A01/A02/R01/H01 exact plan matches on inspection; U11 appropriate
abstention pending independent semantic review; U01 blocked after schema
failure then judge rejected clarification. Judge assumed prior reporting
period was previous week despite unavailable selection and missing metric/scope;
it also rightly noted clarification should request only missing information.
V3: 7 generator + 6 judge calls, 18,347 input tokens + 1,024 completion
tokens = 19,371 total, summed API latency 28,207.577 ms. No changes to V3
generator, judge prompt, model IDs or catalog. Freeze hashes verified.

## References and evaluation
80 separate development intent annotations derived from existing frozen
development questions, reference computation metadata and required claims;
no numerical answers embedded in reference intent plans. All 48 analytical
or hybrid cases have explicit operation fields, scopes, periods, metrics,
filters, ranking, baseline and budget source where applicable.
RAG/hybrid knowledge subquestions preserved verbatim with punctuation-normalized
exact match; paraphrases remain review-needed rather than false failure.
Clarify/abstain messages require independent semantic evaluation.
Reference labels are derived and checked against the dataset, not independently
human-certified. The first 74 run cases are not among the six tuned pilot
questions, but were exposed through earlier GEO2 development work.
First candidate (first attempt only) vs final gate-approved plan measured
independently of judge verdict. No-plan and mismatch never count as pass.
No formal semantic accuracy until review. No reference labels sent to models.

## Execution
--check validates hashes, coverage, all 80 selections against local data.
--live --batch-size 8 invokes at most 32 API completion calls. Repeat command
to resume; --batch-size 80 runs remaining cases up to 320 calls total across
80 case runs, excluding earlier pilots. Do not use multiple concurrent writers.
Per-case started marker and durable JSON journal prevents automatically retrying
interrupted cases. Manifest pins dataset, source/label hashes and CSV hashes;
changing any prevents resume. No execution or retrieval, no AWS, no held-out read.
Reports summarize route/behavior/analytical exact matches and review needed,
separately for 74 additional and six prior pilot cases. No calibrated judge yet.
10 new tests passed locally with fake ports; no live calls by patch authors.
