# GEO candidate — development only
## Verified experiments supplied by user
- E-014: A coverage 53.13%; B/C 100%. C original recall 75%.
- Optuna: config C, 24 HNSW settings + 30 TPE trials; 29/30 recall .75; best token count 958 vs baseline 1183, but 90 vs 34 reranker pairs. HNSW at top5: 18/24 settings exact-neighbor recall 1.0. No quality gain proved.
- Query decomposition: C 75% → 87.5%, 1183 → 1137 tokens. H01 0→1, H02 1→.5. Multi-query replay RRF .625, alternate .875, anchored RRF .875; decomposition simpler.
- E015 alternative: A/B/C/D/E/F decomposed recall 1/.875/.875/.875/.61458/.875; tokens 1273/989/1137/900/1074/936 under identical E014 A k4 per-case caps. D source coverage 1 (63 chunks), R01 .5 vs 1 for R02/H01/H02. A excludes 46.87% source content. D recommended provisionally.
## Candidate implementation
- New separate corpus D SHA256 canonical 66cfc2cebd8c62d4e22b1ab3b6d2e28de7d9c4444d0babcc9ac00b4092af7268; original corpus and legacy file untouched.
- Same exact semantic model and BM25 1.5/.75, lexical/semantic top5, union, cross-encoder rerank. Use single fixed 404-token cap (largest E014 budget) + top4; no per-case lookup in runtime. Not the same budget protocol as E015, so validate again.
- Explicit hybrid split, existing LLM router and selected-period analytical loader. Candidate adds scoped total+ranking and total actual/budget/variance summaries, generic provider/ambiguity guards, direct grounded generation (no extra rewrite or generic fallback). Existing runtime default unchanged; injected real candidate through run_baseline. No HNSW in candidate because exact search suffices at 63 chunks; HNSW remains experimental.
- Six mock/unit tests passed here, ten dev-case schema validation passed. Real offline retrieval and live generation pending. Do not claim model performance before execution.
## Run
From repository root with dedicated venv:
```powershell
$py = "$HOME\aws-cfo-finops-rag\.venv-finops\Scripts\python.exe"
& $py -m unittest discover -s operator_tests -p test_geo_candidate.py -v
& $py -m evaluations.geo_candidate_validation --output outputs/geo_candidate/preflight.json
```
After review and explicit permission for paid API requests:
```powershell
& $py -m evaluations.geo_candidate_validation --live --output outputs/geo_candidate/development-run1.json
```
No held-out execution. Human review and final candidate freeze required first. Existing evaluation scores provisional, since literal extraction lacks entity binding; no calibrated judge. Use new passage-based coverage for new chunk IDs.
## Checkpoints
This handoff is separate to avoid overwriting the user's three locally updated checkpoints. Append the measured preflight and live results, holdout protocol and decision after review. No commit/push.
