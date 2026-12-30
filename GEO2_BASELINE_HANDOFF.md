# GEO2 — benchmark audit and baseline harness checkpoint

## Benchmark verified from user's local build
GEO2_BENCHMARK_CHECK_OK, 80 development/40 separate held-out. Development file SHA-256 fdaeb1dc9ea10ba735ba4a4fe6cd3511f85e941ba33549b4d4d12a33336f0ba5 (matches uploaded bytes). Held-out file hash reported by user 3c125ed129731a6d275b67c9e3338bba2da3ed08749b70584f845feb3576397c; contents not read or requested.
- 32 analytical, 16 RAG, 16 hybrid, 16 safety (8 clarify/8 abstain).
- All 12 analytic families represented, 2–3 dev analytical questions per family. 131 numeric claims across 48 analytical/hybrid cases. 100 required source spans across 32 RAG/hybrid cases, 16 distinct source documents. All source passages match the original source documents line-for-line in the uploaded prior repository archive. No exact repeated question in dev. User's CSVs were used by local generator; not present here for independent arithmetic recomputation.
- Limitations: template variants share family patterns; hybrid queries combine financial/documentary subquestions, sometimes only loosely related. This is not a completely independent blind external benchmark. Semantic rubrics, particularly safety/ambiguity and completeness, remain subject to independent review. A checksum is not proof of semantic quality.

## Measurement design before changes
Current candidate v2 is the starting reference for GEO2, frozen candidate SHA e2289e92eec7d26be14f94e69e2ee4767b9b2965df6acf04b25944f143f1e7fb, corrected legacy SHA 061619cbe316b9a9b841640d0f5ccbc2a2359c990ae7a4f5412594c23078555e. Optionally run corrected legacy separately on the same development set; this is NOT the historical initial baseline prior to repairs. No runtime, dataset or scorer change to existing v1.1. New harness reads only dev and verifies source hashes and frozen implementation.

- Route: expected only for answer cases; safety has no route gate.
- Behavior: candidate's explicit runtime labels; legacy fallback/answered proxy is not a semantic classification.
- Numerical diagnostic: explicit USD/percent literal presence with sign, tolerance and one-to-one matching. Does not prove metric/entity/period/scope/rank binding, correctness, or safety; never regarded as a PASS.
- Retrieval: expected source spans recovered, independently of chunk IDs. No claim that retrieved evidence was cited or semantically used.
- Semantic review pending; output holds full answer and references for later AI-assisted or human auditing. No formal accuracy rating, token counts or API cost estimate fabricated.
- Interleaved categories exercise all routes in first eight cases. Fixed run folder per engine, durable journal, one attempt per case, resumable completed batches, interrupted pending attempt blocks automatic retry. Local API retries within SDK not controlled by runner. Environment metadata checks prevent mixing different versions across batches. No API call made in builder.

## Run
Repo root with dedicated venv:
```powershell
& $py -m unittest discover -s operator_tests -p "test_geo2_baseline.py" -v
& $py -m evaluations.geo2_baseline --check --engine candidate-v2
```
If check succeeds, explicit user opt-in to paid API:
```powershell
& $py -m evaluations.geo2_baseline --live --engine candidate-v2 --batch-size 8
```
Review first eight runtime statuses. If valid, run remaining 72:
```powershell
& $py -m evaluations.geo2_baseline --live --engine candidate-v2
explorer.exe /select,"$PWD\outputs\geo2_baseline\candidate-v2\results.json"
```
Optional comparable experiment later: --engine legacy, separate output. Do not open heldout_sealed.json, and do not optimize before evaluating the reference.

9 targeted tests pass in the builder (synthetic matching/journal/case fixtures). Actual engine and all source checks must run on user's machine. No claims of live performance yet.
