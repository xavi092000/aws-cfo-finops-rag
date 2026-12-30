# GEO retrieval optimization — experimental patch
Independent of E-015. Adds only:
- evaluations/retrieval_optimization.py
- operator_tests/test_retrieval_optimization.py
- this handoff

Uses E-014 variants A/B/C, the published E-014 per-case A/k=4 token budgets,
the E-013 passage scorer, and the four existing development retrieval queries.
No new corpus, no production changes, no paid LLM or AWS. E-015 variants
are intentionally not loaded until their actual format/parent expansion
is known. Do not treat this script as production retrieval.

## Windows commands
From the repository root:
```powershell
$py = "$HOME\aws-cfo-finops-rag\.venv-finops\Scripts\python.exe"
& $py -m unittest discover -s operator_tests -p test_retrieval_optimization.py -v
& $py -m pip install optuna tiktoken
& $py -m pip install hnswlib
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $py -m evaluations.retrieval_optimization --config C --backend both --trials 30 --output outputs/retrieval_optimization/C-run1.json
```
The pip commands install free libraries into the dedicated virtual environment,
not the system Python. Package downloads require internet. hnswlib may require
a C++ build toolchain on Windows; if it cannot install, run the exact-only
search instead (do not claim HNSW measurements):
```powershell
& $py -m evaluations.retrieval_optimization --config C --backend exact --trials 30 --output outputs/retrieval_optimization/C-exact-run1.json
```
Use a new output filename on each run. The tokenizer and cached local models
must be available. Review dependency versions in the output; no paid API key
is required. For a faster first smoke run use --trials 3; 30 trials are
exploratory, not statistically conclusive. A and B can also be run separately.
The script refuses to run if E-014 input hashes change.

## Method
- One embedding pass per corpus and one per query. Cache BM25 and HNSW
  indexes, and each query/chunk cross-encoder score during tuning.
- Separate 24-setting HNSW fidelity sweep: M (8,16,32), ef_construction
  (64,128), ef_search (10,20,40,80), top-k=5. Compare exact neighbors.
- Optuna TPE varies tokenization, BM25 k1/b/k, semantic k,
  exact/HNSW backend (if enabled), graph parameters, union/RRF,
  RRF constant, reranker input limit and context cutoff.
- Objective: mean required-passage recall on four development queries;
  fixed per-case context-token budgets; tie-break lower context tokens,
  then fewer reranker inputs. Report all trials, including stage rankings.
- Re-run best result with uncached reranking; query vectors/index remain
  cached. Timing is not end-to-end production timing.
- E-014 budget-only context selection may differ from the new combined
  hard token and chunk cap; any baseline discrepancy is reported, not hidden.
- HNSW neighbor recall is not evidence recall; neither establishes
  answer quality. Small corpus, partial labels, no generalization claim.
- No held-out evaluation or tuning. No generative LLM calls.

## Verification here
12 focused unit tests passed with synthetic/mock model and dependency
adapters, plus actual source offset and dataset-hash validation. Actual
Optuna/HNSW/BM25/model integration and measured retrieval results are pending
execution in the local environment. No claims of successful real trials.
Do not run or overwrite the three shared project checkpoints while E-015
is active. After results arrive, record the actual experiment and acceptance
decision in those checkpoints; no automatic runtime promotion, commit or push.
