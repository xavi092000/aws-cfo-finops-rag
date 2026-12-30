# GEO candidate v2 | Handoff (2026-12-23)

## Where we are
Development only, original Golden Dataset v1.1.0 unchanged (SHA-256 48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9).
No held-out case used for tuning, no held-out evaluation, no AWS calls, no paid calls from the patch builder, no commit/push. Original legacy pipeline and corpus untouched.

- Prior handoff: GEO_CANDIDATE_HANDOFF.md (E-014/E-015, HNSW/Optuna, query decomposition and candidate choice).
- User's preflight: D corpus, 404-token / top4 cap, mean dev retrieval passage coverage .875 across four queries (R01 .5, R02/H01/H02 1).
- User's development-run1: API authentication failure; not a quality comparison.
- User's development-run2 (valid key): 10/10 expected routes and behaviors, 8 answered, 1 abstained, 1 clarification, zero runtime errors. All ten provisional framework verdicts fail. Qualitative AI-assisted review identified eight apparently satisfactory answers, two incomplete. This is NOT formal human scoring or a calibrated judge.
- DEV-A03 returned the correct rank-1 product only; ranks 2 and 3 omitted. Legacy extract_top_n returns 1 before checking explicit counts when "highest" appears.
- DEV-R01 retrieved D chunks 1 and 3; correctly gave the four hierarchy steps but lacked chunk 2 for the exceptions and reporting-cycle deadline. The answer disclosed missing evidence rather than inventing a deadline.

## Candidate changes (pending local verification)
1. Explicit numeric or English word count + highest/lowest actual cost for products/divisions: narrow deterministic grouping, rank and formatting branch, preserving selected scope. No change to legacy functions. Unsupported formulations continue through legacy routing.
2. When one exact document title is explicitly attributed (According to / Under / Based on / Per) and multiple interrogatives occur, use existing BM25 to nominate a chunk from that document for each question part; prioritize the unique facet candidates, then fill with the same-document cross-encoder ranking. Other queries unchanged. Same 404-token/top4 cap and corpus hash, exact semantic + BM25 top5 union.
3. Record named_document and facet_candidates in validation output. Passage coverage still separate from emitted citations and semantic support.
4. Added 10 targeted tests (6 existing + 10 = 16 passed in patch builder). Models and real tokenizer not available here, so real retrieval and raw-cost integration remain to validate. A local NumPy reconstruction of BM25Okapi scores nominated D corpus indices 18/19 for R01, 43/44/45 for H02; R02/H01 unmodified by facet selection. This is a reconstruction, not a measured retrieval improvement.

## Next local commands (PowerShell, from repo root)
```powershell
$py = "$HOME\aws-cfo-finops-rag\.venv-finops\Scripts\python.exe"
& $py -m unittest discover -s operator_tests -p "test_geo_candidate*.py" -v
& $py -m evaluations.geo_candidate_validation --output outputs/geo_candidate/preflight-v2.json
```
Review all four coverage values; require no regression, aim for R01 1.0 within cap. Do not assume success based on simulations. Then rerun the ten development cases with explicit user authorization:
```powershell
& $py -m evaluations.geo_candidate_validation --live --output outputs/geo_candidate/development-run3.json
```
Review real responses against frozen acceptance criteria and evidence; document residual defects and human review status, then freeze configuration before one-shot held-out evaluation. Current runner intentionally permits only development. Never use held-out results for tuning.
Framework literal claim binding and uncalibrated semantic scoring remain known limits; do not convert provisional verdicts into formal PASS scores. No changes to the main checkpoint files to avoid overwriting the locally newer records; use this new handoff alongside the earlier logs.
