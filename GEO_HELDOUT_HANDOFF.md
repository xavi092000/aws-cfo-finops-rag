# GEO freeze and held-out handoff | 2026-12-23

## Measured development outcome (candidate v2)
Source: user's development-run3.json, SHA256 0609e7b4017347a02e4082cf814e2e9d565ab609404b0d4415ffdde77486bf4d.
- Ten development cases: 10/10 matching routes and expected behaviors; 8 answered, 1 abstained, 1 clarified. Zero runtime failures.
- Four RAG/hybrid cases: passage coverage 1.0 each, including DEV-R01 now 1.0. The preflight and live run agree. Context tokens 343+314+311+363=1331. This is recall of annotated source passages, not answer accuracy.
- A03 now correctly lists Internal Data Platform $2,764.78, Analytics Platform $1,791.91, AI Assistant $1,600.81, in order.
- R01 now lists the hierarchy, all three temporary exceptions and next reporting cycle deadline, with the corresponding D corpus citations.
- A01/A02/A04/R02/H01/H02/U01/U02 remained satisfactory in qualitative AI-assisted review against frozen development criteria. Thus all ten responses appear satisfactory, subject to independent human validation. The A02 period is implicit in the selected-period metadata.
- All ten automated provisional framework results still say fail. Numeric literal claims cannot be semantically bound and text facts are not extracted; additionally H01's verdict-declaration heuristic flags conditional health criteria although the answer does not judge this company's actual spend. No formal PASS score or calibrated judge is claimed. Do not silently override the framework.
- Earlier experiments and decisions are recorded in GEO_CANDIDATE_HANDOFF.md and GEO_CANDIDATE_V2_HANDOFF.md. Main checkpoint files not overwritten.

## Freeze
Frozen exact dataset, candidate code, legacy code and validated development run bytes (see FROZEN in evaluations/geo_heldout.py). Canonical D corpus unchanged. BM25 k1=1.5, b=.75; exact cosine retrieval top5 and BM25 top5; union; existing cross-encoder reranking; top4/404 token cap; explicit hybrid decomposition; document-attributed interrogative facets; deterministic local computations; no HNSW in selected runtime (benchmark did not establish a quality advantage at 63 chunks). No candidate/runtime or golden dataset files changed by this patch. No paid API or AWS call from patch builder. No held-out cases inspected or run by patch builder.

The new runner verifies the freeze before reading held-out records. It records package versions, local input/dependency hashes, and actual OpenAI model at execution; development-run3 did not capture all these values, so full environment equality cannot be established. A durable exclusive lock and per-case JSONL journal protect against accidental re-execution. Only ordinary question and period are provided to the candidate; expected labels and evidence are joined after all answers are generated. The runner computes phrase-based held-out coverage independently of old chunk IDs, without modifying the development manifest. It marks semantic review pending and does not present a formal pass rate. This is a single final generalization test; do not use its outcomes to tune this candidate.

## Execute (repository root, Windows PowerShell)
```powershell
$py = "$HOME\aws-cfo-finops-rag\.venv-finops\Scripts\python.exe"
& $py -m unittest discover -s operator_tests -p "test_geo_heldout.py" -v
& $py -m evaluations.geo_heldout --check
```
Then explicit user authorization to incur normal model API charges:
```powershell
& $py -m evaluations.geo_heldout --live
explorer.exe /select,"$PWD\outputs\geo_candidate\heldout-run1.json"
```

## Verification and limits
Seven targeted runner tests passed in the builder, using synthetic fixtures only; no full local integration run, underlying data files and model cache unavailable here. The user's --check verifies the actual frozen bytes before live. If a failure occurs, retain the lock and journal; do not remove them or retry automatically. Final evaluation report may require human/AI-assisted review against acceptance criteria, and must clearly distinguish verified metrics, qualitative assessments, and unmeasured semantic scores. Once results are recorded, close this GEO cycle and move to the next architecture phase (any later tuning requires a fresh held-out set).
