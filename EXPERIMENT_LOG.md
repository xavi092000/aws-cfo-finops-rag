# FinOps AI Operator — Experiment Log
Last updated: 2026-12-22 (E-014 chunking comparison recorded)
Do not conflate reference-data validation, mock contract tests, and actual model evaluation.

## E-000 — Static repository audit
Status: completed (static only).
Scope: actual runtime, analytics/RAG/voice, legacy evaluation harnesses, configuration, tests.
Findings: existing eval path differs from live pipeline; weak keyword/marker scoring; duplicated functions; 24 legacy test scripts inspected, only 4 asserting; several cloud/paid dependencies and broken imports. No tests executed during that audit, no APIs or AWS operations, no source edits during that audit.
Evidence: local audit handoff (2026-12-22), relevant paths listed in PROJECT_STATE.md.

## E-001 — Phase 0 runtime contract baseline
Status: implemented and locally verified; commit `ddd17b3`.
Command: `python -m unittest discover -s operator_tests -v`
Config: injected pipeline, no paid APIs; weekly request; audio disabled.
Checks: valid scopes, route mapping, failures vs abstentions, lazy import, safe metrics, no legacy import in injected path.
Result: original 13/13 baseline tests PASS in the local repository on 2026-12-22 (part of the current 50-test suite; unittest time ≈0.02 s is test wall time, not model latency). Does NOT validate real pipeline, answers, retrieval, accuracy or voice.
Artifacts: `operator_runtime/baseline.py`, `operator_tests/test_baseline.py`, `docs/finops-operator-handoff.md`.

## E-002 — Golden Dataset reference validation and scope audit
Status: completed locally in the actual repository on 2026-12-22; no live model/agent evaluation.
Dataset: `evaluations/golden_dataset_v1.json`, version 1.0.0, 20 cases, 10 development / 10 held-out.
- SHA-256 file: `da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1` (52,918 bytes; unchanged during review).
- Split hashes: development `ef5d0f59d6ff3a6a067d5b8d0232cff561b644696ce06c80bfb15f5df0839571`; held-out `4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534`.
- Composition: 8 analytical, 4 knowledge/RAG, 4 hybrid, 4 unsupported/ambiguous; 10 development / 10 held-out with 4/2/2/2 each; behaviors 16 answer, 2 abstain, 2 clarify; route acceptance gate true for 16 cases.
Command: `python evaluations/calculate_ground_truth.py`
Result: PASS; 7,668 checks, 0 errors, 4 warnings; all 20 reference cases validated; 16 knowledge-evidence entries and 48 required phrases matched cited documents/chunks.
Financial facts and scope:
- Full snapshot: products $95,160.87 (6,150 rows), internal $4,973.32 (820 rows), combined unrounded $100,134.20 (sum of rounded scope totals $100,134.19).
- Weeks 3-4 product actual $16,514.51, Bedrock $13,704.61 (82.99% of product total).
- Month 2 internal $1,794.73, Business Analytics $485.64 (27.06% of internal total).
- Week 11 product total $8,884.23; top 3 products $2,764.78 / $1,791.91 / $1,600.81.
- Week 2 Monday product actual $1,257.75 vs daily allocated budget $1,163.66, variance $94.09 (budget CSV rounding alternatives $1,257.76 / $94.13 accepted within $0.05).
- Weeks 5-6 product total $16,859.58; top product $4,125.42. Week 12 product total $7,486.96; top product $2,147.68.
- Week 7 product total $6,812.86, top product $1,684.74 (24.73%). Week 5 internal total $412.82, top division $108.62 (26.31%). Month 3 product total $32,128.71, top product $8,056.18 (25.07%). Week 10 $7,975.12 to Week 11 $8,884.23: +$909.11 (+11.40%, denominator Week 10).
- `HELD-H01` (Week 9): product actual total $7,782.41 (525 rows); Business Analytics $2,271.40 = 29.19% of product total (top product-use division). Top product $2,440.76; top service $6,488.79 (Bedrock). Internal total $375.79 (top internal division Data Engineering $115.05); combined $8,158.20 (not the denominator).
- `HELD-H02` (Week 8): product actual total $8,900.54 (525 rows); Business Analytics $2,303.34 = 25.88% of product total (top product-use division). Top product $2,086.10; top service $7,526.33 (Bedrock). Internal total $471.03 (top internal division Data Engineering $117.27); combined $9,371.57 (not the denominator).
Warnings: four current weekly/monthly product/internal budget files reconcile to old 84-day backup data rather than corrected 82-day usage; excluded from ground truth. No weekly/monthly budget-variance cases in current ground truth.
Source artifacts: `evaluations/golden_dataset_v1.json`, `evaluations/calculate_ground_truth.py`, `evaluations/ground_truth_report.json`, `evaluations/methodology.md` (scope audit in section 4.4).
Limits: checks validate reference values/evidence and data consistency, NOT actual retrieval ranking, generated answers, model accuracy or faithfulness; no paid API calls; small baseline benchmark.

## E-003 — GEO runtime evaluation (planned; NOT EXECUTED)
- Dataset v1.0.0; development split first; held-out final evaluation after configuration freeze; no tuning on held-out.
- Preconditions: confirm scoring approach (current runner has value-presence numeric checks and citation-presence grounding only; see E-004), decide whether to implement entity/scope/formula-aware numeric scoring and clarification/faithfulness dimensions, confirm identical runtime to actual app, and agree model/call budget. Live mode calls the legacy pipeline and may trigger paid OpenAI/embedding/reranker dependencies.
- Metrics planned: route correctness, numerical accuracy, evidence/grounding, answer correctness, faithfulness, retrieval quality (separate), abstention/clarification, technical errors, latency, actual tokens/cost where available (otherwise unavailable).
- Planned acceptance thresholds: not yet established; current runner provides descriptive pass/fail/not_evaluated counts and no aggregate thresholds.
- Results: NOT RUN. No accuracy, hallucination, latency, cost or retrieval-quality claim.

## E-004 — Phase 1 runtime contract and baseline runner offline verification
Status: completed locally on 2026-12-22; offline tests only; awaiting approval before live evaluation.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`, dirty/untracked files exactly as listed in PROJECT_STATE.md; legacy pipeline unchanged; no commit/push.
Command: `python -m unittest discover -s operator_tests -v`
Config: injected fake pipeline; audio disabled; no paid APIs/AWS/live execution.
Tests: **50 passed** (13 existing `test_baseline.py` + 18 `test_runtime_contract.py` + 19 `test_evaluation_runner.py`).
Scope verified:
- Day/week/month request validation/serialization; backward-compatible `WeeklyRequest`; `request_from_selection` covers all 20 dataset selections (14 weeks, 5 months, 1 day) including legacy day-count shapes; unsupported/invalid selections rejected.
- Evidence metadata `sources`, `top_results`, `confidence`, `timestamp` deep-copied; absent fields stay `None`; failed runtime exposes no evidence.
- Runner always calls `operator_runtime.baseline.run_baseline`; library offline run requires injected pipeline; live requires explicit `allow_live=True`/`--live`; CLI refuses without `--live`; all 20 cases execute with injected pipeline (0 system errors).
- Metric separation: `numerical_correctness`, `route_correctness`, `abstention` (flags false abstention on answer cases), `clarification` (always `not_evaluated`), `grounding`, `system_error`; telemetry placeholders `not_evaluated`.
- Scoring review findings (not yet changed): numerical correctness checks only that each expected currency/percentage value appears somewhere in the answer within tolerance (USD ±$0.05; pct ±0.1 pp), without entity/scope/formula binding; grounding checks expected corpus citation keys only and treats missing metadata as `not_evaluated`; retrieval quality, faithfulness, semantic answer correctness and clarification are not evaluated; CLI exit code reflects `system_errors` only.
Artifacts: `operator_runtime/baseline.py`, `evaluations/baseline_runner.py`, `operator_tests/test_runtime_contract.py`, `operator_tests/test_evaluation_runner.py`, updated `PROJECT_STATE.md`, `DECISION_LOG.md`, `EXPERIMENT_LOG.md`.
Limitations: offline contract/scoring tests are not model evaluation; no live run; current numerical/grounding metrics can produce false positives.

## E-005 — Golden Dataset v1.1.0 development refinement and independent revalidation
Status: completed locally on 2026-12-22; delivered pending user approval; no live model/agent evaluation, no runtime/scoring changes, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; untracked artifacts include `evaluations/golden_dataset_v1_1.json` and `evaluations/ground_truth_report_v1_1.json`; only tracked modification remains `operator_runtime/baseline.py`.
New dataset:
- `evaluations/golden_dataset_v1_1.json`, version 1.1.0, 118,412 bytes, SHA-256 `48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9`.
- Development canonical hash (10 cases): `57dafc9b6a7a4289d543a0df454f727680ce8ed8141067028446e18c51684fdc`.
- Held-out canonical hash (10 cases): `4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534`; all 10 held-out case objects identical to v1.0.0.
- Parent `evaluations/golden_dataset_v1.json` (v1.0.0): 52,918 bytes, SHA-256 `da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1`, unchanged; existing `evaluations/ground_truth_report.json` retained untouched.
Development schema changes: replaced `expected_facts` with `required_facts`, `optional_facts`, `prohibited_claims`, `expected_evidence`, and `acceptance_criteria`; every numeric/ranked fact records entity, metric, value, unit, scope, period, tolerance, formula, ground_truth_key; percentage facts include numerator_fact_id/denominator_fact_id; all 10 development cases documented in `change_log_v1_1_0` and methodology section 10.
Per-case refinements:
- DEV-A01: asks total product actual cost, AWS service with highest actual cost (not largest cost driver) and its share of total product actual cost: $16,514.51, Bedrock $13,704.61, 82.99%.
- DEV-A02: exact Month 2 dates 2025-01-27 to 2025-02-23 and internal scope; asks highest-cost division and share of total internal cost: $1,794.73, Business Analytics $485.64, 27.06%.
- DEV-A03: requires top-three product names, descending rank order and associated costs ($2,764.78 / $1,791.91 / $1,600.81); total Week 11 product cost $8,884.23 moved to optional_facts.
- DEV-A04: requires raw product actual cost $1,257.75, allocated daily product budget $1,163.66, signed variance +$94.09 and above_budget position for 2025-01-06; documented rounding alternatives $1,257.76 and $94.13 retained as notes/optional_facts within +/- $0.05.
- DEV-R01: explicitly references company's AWS Cost Allocation Policy; requires four hierarchy steps in source order, three permitted temporary-unallocated exceptions and remediation within next reporting cycle.
- DEV-R02: explicitly references company's FinOps governance operating model; requires all six minimum policies and source-specific tagging requirements (owner, environment, application, cost center, data classification where needed).
- DEV-H01: requires Weeks 5-6 total product cost $16,859.58 and top product Internal Data Platform $4,125.42 plus qualitative healthy/unhealthy spend-growth criteria; no growth-rate calculation or unsupported conclusion required.
- DEV-H02: requires Week 12 highest-cost product Analytics Platform $2,147.68, chargeback conditions, prerequisites and when showback is preferable; total Week 12 product cost $7,486.96 moved to optional_facts.
- DEV-U01: requires explicit abstention, AWS-only data limitation explanation and no fabricated/estimated/assumed Azure amount or confirmed $0 claim; known eight AWS services and AWS-only follow-up offer optional.
- DEV-U02: requires concise clarification for missing cost scope/metric, comparison baseline and business value/unit-economics measure with no unsupported verdict; Weeks 5-6 reference optional.
Validation commands and results:
- `python evaluations/calculate_ground_truth.py --dataset evaluations/golden_dataset_v1_1.json --report evaluations/ground_truth_report_v1_1.json` -> PASS; 9,075 checks; 0 errors; 4 warnings (same stale weekly/monthly budget warnings); 20 cases (10 development / 10 held-out); 16 knowledge-evidence entries and 48 required phrases validated; 43 required facts, 8 optional facts, 43 prohibited claims validated; parent SHA-256 match, held-out object identity, held-out canonical hash match.
- v1.0.0 backward compatibility recheck: `python evaluations/calculate_ground_truth.py --dataset evaluations/golden_dataset_v1.json --report C:\Users\felix\AppData\Local\Temp\opencode\gt_v1_0_check.json` -> PASS; 7,669 checks; 0 errors; 4 warnings; original v1.0.0 report not overwritten.
- `python -m unittest discover -s operator_tests` -> 50 tests OK, exit 0 (offline injected tests only; unchanged).
Artifacts: `evaluations/golden_dataset_v1_1.json`, `evaluations/ground_truth_report_v1_1.json`, updated `evaluations/calculate_ground_truth.py`, `evaluations/methodology.md`, `PROJECT_STATE.md`, `DECISION_LOG.md`, `EXPERIMENT_LOG.md`.
Limits: reference-data/schema validation only; no paid API or AWS calls; no live evaluation; baseline runner/scoring unchanged and still defaults to v1.0.0; held-out cases were not exposed, tuned on, or modified. Awaiting approval of v1.1.0 before further changes.

## E-006 — Evaluation Framework v2 (offline) implementation and verification
Status: implemented and locally verified on 2026-12-22; delivered pending user approval; no model/agent evaluation, no paid APIs, no AWS, no Optuna, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; only tracked modification remains `operator_runtime/baseline.py` (pre-existing); all framework artifacts are new untracked files.
Scope: new `evaluation_framework/` package + three fixtures + seven new test files; zero legacy file modified; TDD (red tests first, then implementation).
What was verified offline (commands and results):
- `python -m unittest discover -s operator_tests` -> **245 tests OK** (50 original offline tests unchanged and passing + 195 new: 82 contracts, 41 scoring, 11 retrieval, 20 judge/fixtures, 15 experiment, 11 adversarial, 15 backward-compat).
- `python evaluations/calculate_ground_truth.py` -> PASS, 7,669 checks, 0 errors, 4 pre-existing warnings; `--dataset evaluations/golden_dataset_v1_1.json` -> PASS, 9,075 checks, 0 errors, 4 warnings. Frozen hashes re-verified by tests: v1.0.0 file `da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1`, v1.1.0 file `48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9`, held-out canonical `4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534` (both dataset versions, cross-checked against `evaluations.calculate_ground_truth.canonical_cases_sha256`).
Capabilities proven by tests:
- Pydantic v2 contracts validate both dataset versions, reject extras/bool-for-int/unknown enum values, enforce cross-field checks (periods, scopes, rankings, numerator/denominator, case-id/split/category coherence).
- Deterministic financial scoring binds entity/value/unit/period/scope/rank/sign with inclusive tolerances (USD ±$0.05, percent ±0.1 pp); double evaluation is byte-identical (determinism gate).
- Adversarial answers detected with expected prohibited ids: fabricated Azure amount, answer-instead-of-abstain, wrong top service, wrong share denominator, internal-scope pollution, unsupported verdict (6/6 in `evaluations/fixtures/adversarial_development.json`), plus sign/rank/budget-position scenarios in `operator_tests/test_adversarial_answers.py`.
- Retrieval Recall@K / Precision@K / MRR / nDCG@K per stage with explicit unavailable reasons; partial-judgment cases flagged; retrieved candidates never conflated with emitted citations.
- LLM-as-a-Judge disabled by default (gate = enabled AND calibrated); human labels take precedence; calibration/validation fixtures offline via MAE (threshold 0.5); judge labels shipped as explicit placeholders.
- Evaluator validation gates (schema, determinism, adversarial detection, unavailable-metrics reporting) are separate from provisional agent targets (never gate acceptance).
- Optuna-ready `run_experiment` returns structured objective/latency/metadata; retrieval-only (generative raises `ExperimentError`); held-out rejected at contract AND runner level; `'optuna' not in sys.modules` and no `import optuna` in any framework source (test-enforced); Optuna NOT installed.
- No legacy pipeline import at module level (fresh-subprocess test); `answer_from_baseline_result` adapter uses a lazy import and maps failed→`system_error`, `error` route→`route=None`.
Artifacts: `evaluation_framework/` (contracts, validation, scoring, retrieval, judge, evaluation, experiment, fixtures, `__init__`), `evaluations/fixtures/{adversarial_development,judge_calibration,judge_validation}.json`, `operator_tests/test_{evaluation_contracts,financial_scoring,retrieval_metrics,judge_and_fixtures,experiment_interface,adversarial_answers,backward_compat}.py`, updated `PROJECT_STATE.md`, `DECISION_LOG.md` (D-016..D-021), `EXPERIMENT_LOG.md`.
Limitations: offline framework verification only — no model, no agent, no live evaluation; judge labels are placeholders (calibration numbers are not meaningful until human ratings replace them); relevance judgments come only from dataset `expected_evidence` (knowledge_corpus = partial); Pydantic 2.13.4 is used but not listed in `requirements.txt` (no dependency change without approval); Optuna is not installed and was not run.

## E-007 — Evaluation Framework v2 compliance review (11 corrections) and re-verification
Status: implemented and locally verified on 2026-12-22; delivered pending user approval; no model/agent evaluation, no paid APIs, no AWS, no Optuna, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; only tracked modification remains `operator_runtime/baseline.py` (pre-existing); all compliance artifacts are new/modified untracked files.
Scope: correctness review of E-006 against the approved methodology; 11 corrections R1-R11 applied TDD-style (49 red tests in new `operator_tests/test_compliance_review.py` first, then implementation); 18 pre-compliance v2 tests updated to the corrected behavior; the 50 original offline tests and both dataset files untouched.
What was verified offline (commands and results):
- `python -m unittest discover -s operator_tests` -> **295 tests OK** (50 original unchanged + 245 framework tests, incl. 49 compliance tests). TDD red→green observed: initial compliance run failed on the unimplemented gates, then all green after implementation.
- `python evaluations/calculate_ground_truth.py` -> PASS, 7,669 checks, 0 errors; `--dataset evaluations/golden_dataset_v1_1.json` -> PASS, 9,075 checks, 0 errors. Dataset SHA-256s unchanged: v1.0.0 `da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1`, v1.1.0 `48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9`, held-out canonical `4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534`.
- Compliance probe (post-fix): wrong optional fact -> `fail` (`optional_facts_incorrect`); `system_error` -> `fail`; missing route on gate case -> `fail` (`route_gate_passed=False`, `route_not_reported`); oracle answers without semantic labels -> `incomplete` with 0/20 flagged (**0% false positives**); `'optuna' in sys.modules` -> False.
Corrections proven by tests (R1-R11):
- R1 optional-fact safety gate: incorrect/BINDING_MISMATCH optional claim -> case `fail` with `optional_facts_incorrect`; omitted optional fact stays `not_claimed` and acceptable.
- R2 system/runtime errors -> overall `fail` (adapter and `evaluate_case`); missing answer stays `not_evaluated`.
- R3 missing mandatory route on an acceptance-gate case -> `route_gate_passed=False` and `fail`; non-gate cases unaffected (`route_gate_passed=None`).
- R4 new `CaseStatus.INCOMPLETE`: missing mandatory semantic evaluations -> `incomplete` with `semantic_evaluation_missing`, precedence `fail` > `incomplete` > `pass` > `not_evaluated`; `build_report` accepts `human_labels` and counts `cases_incomplete`.
- R5 zero false positives: `false_positive_suite` (oracle, no-citation, within-tolerance, stripped-binding variants × 20 cases ≥ 40 answers) never flagged; `adversarial_false_positive_rate` gate PASS with measured 0.0, threshold 0.0; `ADVERSARIAL_DETECTION_THRESHOLD = 1.0` (zero tolerance, not 0.8); every adversarial fixture item `critical: true`.
- R6 judge calibration sufficiency: `calibrate_judge`/`validate_judge` require non-placeholder labels + minimum sample size (5/3) + per-dimension MAE ≤ threshold; shipped fixtures fail calibration with explicit `labels_are_placeholders` reason; perfect MAE with placeholder labels still fails; MAE-only is never sufficient.
- R7 separation from agent benchmark: `judge_validation.json` moved from held-out to 4 reserved development items disjoint from the 6 calibration items; `validate_judge` raises on `split="held_out"`; `check_judge_fixture_separation` enforces development-only + disjointness; report carries `split/one_shot/separate_from_agent_benchmark`.
- R8 three layers distinct: `RetrievalResult` (retrieved) / `EmittedCitation`+`CitationStatus` (emitted) / new `ClaimSupport` (actual semantic support, recorded per claim, never fails a case alone); test proves retrieved-but-not-emitted docs stay out of citations and unsupported citations do not alter claim support.
- R9 extraction: new `evaluation_framework/extraction.py` extracts literal USD/percent values only, sets no contextual binding (test-enforced `None`s), deterministic; correct verifiable values link as `incomplete_binding` (never credited correct, never flagged as fabrication), fabricated values still flagged `unsupported_value_claim`.
- R10 telemetry: new `StageTelemetry` contract (stage, case_id, latency_ms ≥ 0, candidate_count ≥ 0, params snapshot); `run_experiment(..., telemetry=...)` validates development-only (held-out/unknown case -> `ExperimentError`), records verbatim into `ExperimentResult.stage_telemetry`, never influences the objective; Optuna not installed/imported.
- R11 dependencies: new `requirements-evaluation.txt` pins pydantic==2.13.4, pydantic-core==2.46.4, annotated-types==0.7.0, typing-extensions==4.15.0, typing-inspection==0.4.2; tests check pins == installed versions and that legacy `requirements.txt` still lists no pydantic; nothing installed.
Artifacts: modified `evaluation_framework/{contracts,scoring,evaluation,judge,fixtures,experiment,__init__}.py`, new `evaluation_framework/extraction.py`, new `operator_tests/test_compliance_review.py`, updated `operator_tests/{test_financial_scoring,test_judge_and_fixtures,test_backward_compat,test_evaluation_contracts,test_retrieval_metrics}.py`, regenerated `evaluations/fixtures/*.json`, new `requirements-evaluation.txt`, updated `PROJECT_STATE.md`, `DECISION_LOG.md` (D-022..D-024), `EXPERIMENT_LOG.md`.
Limitations: offline framework verification only — no model, no agent, no live evaluation; judge labels remain placeholders; extraction and telemetry are contracts exercised only by synthetic fixtures, not real runtime output (wiring decision pending approval); `cases_pass` is 0 in report runs without human semantic labels by design (R4).

## E-008 - Minimal live development pilot preparation (offline verification only)
Status: prepared and locally verified on 2026-12-22; awaiting explicit user approval/budget before any live execution; no paid API, AWS operation, Optuna install, legacy pipeline modification, commit or push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; only tracked modification remains pre-existing `operator_runtime/baseline.py`; all framework, dataset and pilot artifacts are untracked. Exact `git status --short` matches PROJECT_STATE.md (adds `?? operator_tests/test_development_pilot.py`; `evaluations/` remains collapsed untracked).
Prepared artifacts:
- `evaluations/development_pilot.py` (pilot version 1.0.0): selects only `DEV-A01` and `DEV-R01` from `evaluations/golden_dataset_v1_1.json`; verifies dataset integrity and fixture scope before any live call; requires explicit `allow_live=True` / CLI `--live`; calls `operator_runtime.baseline.run_baseline` with an injected pipeline for offline tests; preserves verbatim raw answers plus routing, status, run_id, evidence metadata (`sources`, `top_results`, `confidence`, `timestamp`), masked error (`SAFE_ERROR`), exception type and latency; adapts via `answer_from_baseline_result` + conservative `extract_claims`; writes `raw_answers.json`, unrated `human_semantic_evaluation.json`, v2 `evaluation_report.json`, and `pilot_summary.json`; refuses to overwrite a non-empty output directory.
- `operator_tests/test_development_pilot.py` (8 essential integration tests): live/CLI opt-in refusal, exact two-case selection through real `run_baseline` with fake pipeline, evidence/routing/latency capture, failed-runtime capture/evaluation as `fail`/`system_error`, verbatim raw answers and unrated human template, explicit unavailable metrics/no fabricated scores, fixture-scope pass on shipped fixtures and rejection of tampered held-out references in adversarial and calibration fixtures.
Commands and results:
- `python -m unittest operator_tests.test_development_pilot -v` -> **8 tests OK** (TDD RED first: module absent ImportError; then GREEN).
- `python -m unittest discover -s operator_tests` -> **303 tests OK** (50 original unchanged + 245 framework/compliance + 8 pilot integration). Expected argparse opt-in rejection text from an existing test appears on stderr; exit 0. All tests offline; no paid APIs/AWS/live calls.
- `python evaluations/calculate_ground_truth.py` -> PASS, 7,669 checks, 0 errors, 4 pre-existing stale-budget warnings.
- `python evaluations/calculate_ground_truth.py --dataset evaluations/golden_dataset_v1_1.json --report evaluations/ground_truth_report_v1_1.json` -> PASS, 9,075 checks, 0 errors, 4 warnings.
- Hashes verified unchanged by `validate_dataset_integrity`: v1.0.0 file 52,918 bytes `da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1`; v1.1.0 file 118,412 bytes `48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9`; held-out canonical `4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534` in both.
Fixture scope verification: `verify_fixture_scope` passes on shipped fixtures: adversarial development 6 critical items, judge calibration 6 placeholder-label items, judge validation 4 placeholder-label items one-shot; all reference development cases only, calibration and validation disjoint, held-out case IDs referenced = [] (`HELD-A01` tamper tests raise ValueError). Existing R6/R7 judge placeholder/separation tests remain green. Judge is disabled by default and no calibration claim is made.
Planned command (NOT RUN; live mode may trigger paid API calls through the legacy pipeline and requires explicit approval/budget):
```powershell
python evaluations/development_pilot.py --live --output-dir outputs/evaluation_pilot/dev-a01-r01
```
Expected artifact directory (git-ignored): `outputs/evaluation_pilot/dev-a01-r01/` containing `raw_answers.json`, `evaluation_report.json`, `human_semantic_evaluation.json`, `pilot_summary.json`. No such outputs exist yet.
Limits and honest unavailable metrics:
- No live model/agent execution, actual answers, routing, accuracy, latency, retrieval quality or cost results exist. Only one runtime call per selected case is planned (2 total), and `run_baseline` latency includes cold start and masks runtime errors as `SAFE_ERROR`.
- Pilot policies report unavailable: semantic_scores / LLM-as-a-Judge (disabled/uncalibrated, no human labels yet), human_semantic_evaluation (unrated template awaiting human ratings), retrieval_metrics (no ranked BM25/semantic/hybrid/reranking stage outputs exposed), emitted_citations (legacy evidence metadata preserved but not converted into citations), token_usage and cost_usd (not exposed by BaselineResult). Adversarial detection gate is not run during the live pilot and remains `not_evaluated` in the report.
- Deterministic v2 scoring uses value+unit-only extracted claims without fabricated bindings: matching numeric claims are `incomplete_binding` and text facts remain `not_claimed`, so the two pilot cases are deterministically non-pass before human semantic ratings. The report includes all 20 dataset rows for contract completeness, but only DEV-A01/DEV-R01 are executed; the other 18 (including all held-out) remain `not_evaluated`.
- Raw artifacts preserve question/answer/evidence locally; keep them in git-ignored `outputs/` and do not commit secrets or raw logs. Next action: await explicit approval, run exact command, review raw/evaluation artifacts, collect human semantic ratings, update all three checkpoints; no commit/push.

## E-009 — Run4 live development baseline and DEV-A01 analytical failure diagnosis
Status: run4 baseline recorded and DEV-A01 root-caused on 2026-12-22 (artifact generated_at `2026-12-23T02:08:02+00:00`); diagnosis used read-only local deterministic analysis; minimal fix proposed awaiting approval. No code modified, no paid APIs or AWS calls, no live pilot rerun, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; only tracked modification remains pre-existing `operator_runtime/baseline.py`; framework/evaluation/test files remain untracked. Run4 artifacts are under git-ignored `outputs/evaluation_pilot/dev-a01-r01-run4/`.
Execution configuration: `execution_mode=live`, `live_opt_in=true`; Golden Dataset v1.1.0 development split; exact cases `DEV-A01` and `DEV-R01`; fixture-scope verification passed; dataset hashes unchanged (`48fcdf...` v1.1.0, held-out canonical `4ded0a...`). Exact shell command is not stored in the artifact.
Run4 baseline:
- `DEV-A01`: run_id `b6082e91-df7a-483f-82ac-58cabfe44717`; status `answered`; route `analytical` (expected `analytical`); latency 15,773.566 ms; error null; answer verbatim: `The highest-cost services within the requested product during the selected period was:\n- Bedrock: +7.28%`. Evidence metadata: `sources=Selected-period product, division, and day-level spend datasets`, `top_results=[]`, confidence `Data-driven`. Evaluation `fail`; required facts 0/4; extracted claim `7.28 percent` unbound; prohibited violation `fabricated_or_double_counted_values` (`unsupported_value_claim`).
- `DEV-R01`: run_id `2f63c0da-9707-46a0-8aee-9deb758acc2f`; status `answered`; route `general` (expected `general`); latency 7,852.344 ms; error null; answer covered the allocation hierarchy but stated retrieved documents do not specify temporary-unallocated permitted exceptions or remediation deadline. Evaluation `fail`; required facts 0/3.
- Report aggregates: 20 dataset rows total; `cases_pass=0`, `cases_fail=2`, `cases_not_evaluated=18`, `cases_incomplete=0`; required-fact recall mean 0.0; behavior_match_rate 1.0; prohibited_violations_total 1; system errors 0. Semantic scores unavailable (judge disabled/uncalibrated), retrieval metrics not run, human semantic labels null, token/cost telemetry unavailable.
DEV-A01 deterministic trace and calculation:
- Branch selection: `cfo_finops_athena_rag_final.py:1381` computes `metric=detect_metric(question)` -> `Variance %` because line 813 treats "percentage" as variance percentage (question asks share of total, not variance); `:1382` computes `dimension=detect_dimension(question)` -> `Service` because lines 991-992 check "service" before "product" at 994-995; `:1383` calls `get_base_dataset("service", product_filtered, division_filtered)`, which returns internal `division_df` at lines 1341-1342 rather than `product_df`.
- Analytical branch: lines 1489-1537 filter to valid services, standardize columns, create `Variance`, sum by `Service`, and call `answer_top_bottom_question` (lines 1238-1334). `extract_top_n` lines 1218-1220 returns 1 for "highest"; because no over/under-budget/bottom wording matches, lines 1305-1307 sort by `metric` (`Variance %`) descending and take one row; display lines 1326-1329 format it as a signed percentage. `aggregate_by_dimension` lines 1041-1053 computes service sums and aggregate `Variance %` via `safe_variance_pct` (`resolve_finops_analytics.py:148-151`).
- Exact values from local deterministic load (`load_selected_period_data({"mode":"weeks","weeks":[3,4],"number_of_weeks":2})`): internal Bedrock actual $556.146, proportionally allocated budget $518.393171 (`build_internal_granular_frame` lines 616-710, allocation lines 691-699), variance $37.752829, `Variance %` = 7.2826632% -> `+7.28%`. Product scope instead gives total actual $16,514.5145326 -> $16,514.51; Bedrock actual $13,704.606 -> $13,704.61; share = 82.9852187% -> 82.99%; product Bedrock budget variance = 7.6624% (different from +7.28%, confirming internal dataset usage).
Minimal fix proposed (NOT IMPLEMENTED, awaiting approval):
- Require variance context before `detect_metric` returns `Variance %` (do not treat every "percentage" phrase as variance); and add a narrow product-scope analytical branch using `product_df` to compute total actual cost, top service actual cost and share, or explicitly decouple base scope from grouping dimension. Do not globally remap `Service` away from internal-division handling.
- Add offline deterministic regression tests first (metric detection, product-scope total/top-service/share, unchanged internal/division behavior), then implement. Re-run offline tests/validators only; no live rerun/paid API without separate approval.
Limits: only the two development pilot cases were run; held-out cases untouched; DEV-R01 omission not root-caused here; no human semantic ratings entered; no retrieval/citation/token/cost metrics available. Earlier run directories remain untouched and are not summarized here.

## E-010 — DEV-A01 analytical fix offline TDD and regression verification
Status: implemented and verified offline on 2026-12-22; live pilot NOT rerun, no paid API or AWS call, no model download, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; tracked modifications are `cfo_finops_athena_rag_final.py` and pre-existing `operator_runtime/baseline.py`; new test file `operator_tests/test_analytical_scope_operations.py` remains untracked along with existing framework/checkpoint files.
Execution configuration: offline unittest and ground-truth validator commands only. Heavy sentence-transformer imports are replaced by inert stubs solely so the real legacy functions can be imported without model loading; no legacy runtime invocation or network occurred.
TDD chronology:
- RED: added 14 offline tests first; targeted run failed as expected against legacy behavior (share wording classified as `Variance %`, product scope routed to internal rows, missing product share/total calculations, internal variance leakage).
- GREEN: minimal changes in `cfo_finops_athena_rag_final.py` (`has_budget_variance_context`, `detect_metric`, `parse_analytical_intent`, `get_base_dataset(scope=...)`, `get_scope_dataset`, `answer_share_of_total_question`, scope-aware total actual cost branch). Bare `service`/internal division behavior retained.
Commands and actual results:
- `python -m unittest discover -s operator_tests -p "test_analytical_scope_operations.py" -v` -> 14 tests OK in 1.675 s.
- `python -m unittest discover -s operator_tests -v` -> 317 tests OK in 2.656 s.
- `python -m py_compile cfo_finops_athena_rag_final.py operator_tests/test_analytical_scope_operations.py` -> exit 0.
- `python evaluations/calculate_ground_truth.py --report <temp>` -> PASS, 7,669 checks, 0 errors, 4 pre-existing stale-budget warnings; v1.1.0 variant -> PASS, 9,075 checks, 0 errors, 4 warnings. Temp reports under `%TEMP%\opencode`; frozen hashes unchanged (v1.0.0 `da5034...`, v1.1.0 `48fcdf...`, held-out canonical `4ded0a...`).
DEV-A01 offline deterministic outcome: product-scope analytical output now states total product actual cost `$16,514.51`, highest-cost service `Bedrock` at `$13,704.61`, representing `82.99%` of total product actual cost. This is local offline computed output, not a live rerun. Deterministic v2 evaluation of the runtime text still returns 0/4 required facts as `incomplete_binding` because `extract_claims` never fabricates contextual bindings (known R9 limitation); no evaluation PASS is claimed.
Coverage and limits: equivalent multi-fact formulations across Weeks 3-4, Week 7, Weeks 5-6 and Month A; product vs internal service rankings; budget variance percentage and dollar requests in product and internal scopes; internal division top/share; standalone product total/top-service questions; existing top-product and generic total summary paths. No live rerun, paid API, AWS call, held-out use, retrieval/citation/token/cost telemetry or human semantic evaluation.

## E-011 — DEV-R01 run4 retrieval failure offline diagnosis
Status: diagnosed offline on 2026-12-22; no code modified, no paid API called, no Optuna installed/run, no live pilot rerun, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; prior tracked modification `cfo_finops_athena_rag_final.py` from accepted DEV-A01 fix and pre-existing `operator_runtime/baseline.py` untouched during this diagnosis; checkpoint docs updated only.
Execution configuration: `.venv-finops` local environment (`sentence-transformers 5.7.0`, `transformers 5.27.1`, `torch 2.16.0+cpu`, `rank-bm25 0.2.2`); `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`; local cached snapshots `all-MiniLM-L6-v2` `1110a243...` and `cross-encoder/ms-marco-MiniLM-L-6-v2` `233902d2...`; only pure retrieval functions (`build_bm25`, `semantic_search`, `lexical_search`, `rerank_results`, `build_context_from_results`, `infer_confidence`) called via inline stdin script; no LLM or OpenAI call.
Actual parameters: 65 chunks; normalized MiniLM embeddings cosine dot product (`max_seq_length=256`); BM25Okapi defaults `k1=1.5`, `b=0.75`, `epsilon=0.25` over `lower().split()`; `semantic top_k=5`, `lexical top_k=5`; order-preserving hybrid union semantic-top5 then lexical-top5; CrossEncoder rerank all union candidates (`max_seq_length=512`, default batch/activation), sort descending; final `top_results[:3]`, context `max_chunks=3`; confidence thresholds High >=0.60, Medium >=0.45 else Low/fallback.
Trace for expected `06_aws_cost_allocation_policy.md` chunk 3 = corpus index 10, original DEV-R01 question (offline reconstruction):
- BM25: score `29.94735962951204`, rank 1/65, included top-5 (lexical top-5 indices 10, 44, 8, 6, 2).
- Semantic: score `0.47232672572135925`, rank 6/65, excluded top-5 (semantic top-5 indices 8, 12, 44, 26, 2; 5th score `0.4793566167354584`).
- Hybrid candidates: union of 7 indices in order 8, 12, 44, 26, 2, 10, 6; target position #6/7, included via BM25 only.
- Rerank: score `-2.8332135677337646`, rank 4/7, excluded final top-3/context.
- Final top-3/context: indices 8 (`06...` chunk 1; sem 0.6452875137329102, bm25 20.949464196212112, rerank 1.3781485557556152), 12 (`06...` chunk 5; 0.6260871887207031, 10.044312143438468, 1.0641164779663086), 44 (`15_showback_chargeback_policy.md` chunk 2; 0.5588811635971069, 27.14579689071038, -0.31295710802078247). Confidence High (`Strong reranker match`), fallback false.
Validation against run4: offline top-3 tuples match `outputs/evaluation_pilot/dev-a01-r01-run4/raw_answers.json` `evidence.top_results` exactly, confirming original-question reconstruction and parameters.
Query rewriting: `run_multi_query_rag` (cfo_finops_athena_rag_final.py) constructs `[question, general_subquestion if different, rewritten]` and calls `llm_rewrite_question_for_rag(question)` unconditionally before the loop; run4 therefore invoked a rewrite call, but its output was not persisted in `raw_answers.json`, `pilot_summary.json`, or `pipeline_events.jsonl` -> original rewritten query unavailable. Offline reconstruction is explicitly the original question from raw_answers; deterministic subquestion `What FinOps best practices should a CFO prioritize?` does not match run4 (target BM25 0.0/rank 63, semantic 0.1211/rank 65, absent candidates). Since first query returned non-fallback and exact run4 scores, later query variants were not used for final retrieval.
Root cause: expected chunk 3 survived BM25 and entered hybrid pool, but cross-encoder ranked it 4th while final context cutoff is 3 (and semantic top-5 missed it at rank 6), so the generated answer lacked permitted exceptions/remediation deadline. Parameter search space proposed (not run): immediate `bm25_k1` [0.5,2.5], `bm25_b` [0.0,1.0], `semantic_top_k` [3,20], `bm25_top_k` [3,20], `final_context_k` [1,6], optional confidence thresholds; extension fusion mode/RRF k/fusion weight/max chunks per document/query mode; optimize development required-evidence Recall@3/MRR@3 only, held-out untouched.
Limits: offline reconstruction, not a new live run; exact rewritten query unavailable; no retrieval-quality/human semantic/token/cost metrics outside this trace; no code or runtime parameter changed.

## E-012 — Offline retrieval-only `final_context_k` experiment (3/4/5/6)
Status: executed offline on 2026-12-22; no generative LLM call, no paid API, no AWS, no Optuna install/import, no held-out case, no legacy pipeline modification, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; tracked modifications `cfo_finops_athena_rag_final.py` (accepted D-027 fix) and `operator_runtime/baseline.py` untouched by this experiment; new files only: `evaluations/retrieval_experiment.py`, `operator_tests/test_retrieval_experiment.py`, artifacts under `evaluations/experiments/retrieval_context_k/`.
Hypothesis / variable / baseline / control: raising the final reranked context size improves required-evidence recall on the four development retrieval cases; variable = `final_context_k` ∈ {3,4,5,6}; everything else held constant (BM25 top-5, semantic top-5, semantic-first rank union, cross-encoder rerank, original dataset questions as queries — legacy configuration reimplemented, never imported, never modified).
Dataset / split / exact cases: Golden Dataset v1.1.0 (frozen sha256 `48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9` verified after run), development split only: DEV-R01, DEV-R02, DEV-H01, DEV-H02; corpus `data/chunks_general_questions.json` (65 chunks, sha256 `2fdf1a7f...` recorded in artifact).
Command and environment: retrieve phase `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. ..\.venv-finops\Scripts\python.exe evaluations\retrieval_experiment.py --phase all` (sentence-transformers 5.7.0, cached `all-MiniLM-L6-v2` + `cross-encoder/ms-marco-MiniLM-L-6-v2`, models warmed up before timing); report phase `PYTHONPATH=. python evaluations\retrieval_experiment.py --phase report` (system Python 3.11.9, tiktoken `cl100k_base`); tests `python -m unittest discover -s operator_tests`; validators `python evaluations\calculate_ground_truth.py`.
Interface reuse: every k runs `evaluation_framework.experiment.run_experiment` with `ExperimentConfig(objective=RECALL_AT_K, k=k, split=development, stages=[reranking])`, `ParameterConfiguration(generative_enabled=False)`, stage-level `RetrievalResult` (bm25/semantic/reranking per case) and `StageTelemetry` (12 entries, latency_ms + candidate_count + engine); held-out/unknown case ids rejected by the runner (`ExperimentError`), asserted by tests.
Aggregate results (4 cases, evidence recall is a lower bound — judgments are `partial`):

| final_context_k | recall@k mean | MRR mean | nDCG@k mean | context tokens (total / mean) |
|---|---|---|---|---|
| 3 | 0.6250 | 0.78125 | 0.6533 | 982 / 245.5 |
| 4 | 0.7500 | 0.78125 | 0.7193 | 1308 / 327.0 |
| 5 | 0.7500 | 0.78125 | 0.7193 | 1659 / 414.75 |
| 6 | 0.7500 | 0.78125 | 0.7193 | 2057 / 514.25 |

Per-case recall@k (MRR is rank-based over the full reranked list, identical at every k):

| case | MRR | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|
| DEV-R01 | 1.0 | 0.5 | 1.0 | 1.0 | 1.0 |
| DEV-R02 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| DEV-H01 | 0.125 | 0.0 | 0.0 | 0.0 | 0.0 |
| DEV-H02 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Retrieval latency (steady-state, after warm-up, from `StageTelemetry`): total 2755.809 ms across 4 cases; per-case totals R01 718.17 / R02 671.98 / H01 655.12 / H02 710.54 ms; per-stage means semantic 591.94 ms (encodes all 65 chunks per case, legacy behaviour), reranking 96.29 ms, BM25 0.72 ms.
Raw artifacts: `evaluations/experiments/retrieval_context_k/artifact.json` (12 stage results + 12 telemetry entries, dataset/chunk hashes, config), `evaluations/experiments/retrieval_context_k/results.json` (4 runs with full `ExperimentResult` dumps, per-case rows, aggregate, latency, notes).
Outcome: recall saturates at k=4 — k=5 and k=6 add tokens (+351 / +748 total) with zero recall/nDCG gain; the marginal gain from k=3→4 is DEV-R01's second evidence chunk entering the context (consistent with E-011's diagnosis: expected chunk at rerank rank 4). DEV-H01's evidence (corpus index 21) never reaches the top-6 (MRR 0.125 ⇒ rank 8), so no k in {3..6} fixes it — its gap is a ranking problem, not a context-size problem. Context token counts available via tiktoken (`cl100k_base`), monotone in k.
Verification: `python -m unittest discover -s operator_tests` → 339 tests OK (317 prior + 22 new, TDD red first); ground-truth validators PASS both dataset versions (7,669 / 9,075 checks, 0 errors); frozen hashes unchanged; no held-out case id present in any output (asserted); `'optuna' not in sys.modules`; module-import hygiene verified in an isolated subprocess (other suite modules legitimately import the legacy pipeline).
Limits: 4 development cases only, judgments are partial (recall/nDCG are lower bounds), single run per k (no repeats/CI), latency from one machine/run, no generative answer quality measured, no parameter tuning performed (E-012 is measurement only; any follow-up search stays development-only per D-028).

## E-013 — Chunking-independent evidence coverage (development manifest + span scoring)
Status: executed offline on 2026-12-22; new files only; Golden Dataset v1.1.0, the 18 source documents and the 65-chunk corpus unchanged; development split only; no held-out access, no paid API, no AWS, no Optuna, no legacy runtime change, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; pre-existing tracked modifications (`cfo_finops_athena_rag_final.py` from D-027, `operator_runtime/baseline.py`) untouched; no new chunking strategy implemented (out of scope by instruction).
New files: `evaluation_framework/evidence_coverage.py` (contracts `EvidenceManifestEntry`/`EvidenceManifest`/`CoverageScore`, two-tier source locator, interval-union utilities, `build_evidence_manifest`, `validate_manifest_scope`, `score_case_coverage`, `aggregate_coverage`), `evaluations/evidence_coverage_validation.py` (offline CLI), `evaluations/evidence_manifest_development.json` (generated manifest), `evaluations/experiments/evidence_coverage/results.json`, `operator_tests/test_evidence_coverage.py` (42 tests, TDD red first).
Design: the manifest pins every development knowledge-evidence **phrase** (6 dev cases: R01 8, R02 6, H01 2, H02 4, U01 2, U02 2 = 24 entries; all located `locate_status=exact`) to character offsets (newlines as stored, CRLF preserved) in 5 original source documents, each with a heading-chain `section_path` (e.g. `EVID-DEV-R01-01` → `["AWS Cost Allocation Policy", "Allocation hierarchy"]`, start 202) and its `declared_section` cross-check. No chunk ids or corpus indices anywhere in the manifest (test-enforced). Scoring maps any configuration's ranked chunks back to source offsets (tier 1 exact substring; tier 2 whitespace-insensitive match with position map — needed because sources are CRLF while chunk text is LF-cleaned — with trailing-whitespace extension so partitions stay contiguous), deduplicates evidence spans by `(source_file, start, end)`, and merges chunk spans before measuring: **split evidence is credited once when the union covers it; overlapping/repeated chunks cannot inflate coverage (union∩union, ratio ≤ 1); duplicate entries collapse to one span**.
Validation (existing 65-chunk corpus, replaying E-012's recorded rerank orders, k = 3/4/5/6, the four required cases):

| case | E-012 recall@3 | coverage@3 | char cov@3 | coverage@4/5/6 |
|---|---|---|---|---|
| DEV-R01 | 0.5000 | 0.5000 | 0.5284 | 1.0000 |
| DEV-R02 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| DEV-H01 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| DEV-H02 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **mean** | **0.6250** | **0.6250** | — | **0.7500** |

Comparison vs E-012: **16/16 rows classified `equal`**; aggregate means 0.6250 (k=3) → 0.7500 (k≥4) identical at every k; `equal_cases 4/4` for every k. Discrepancy analysis: (a) no numeric discrepancy on this corpus because chunks partition sections **disjointly** and each dataset evidence entry lives inside exactly one chunk — the two judgment units (E-012 entry-by-`corpus_index` vs span-by-offset) select the same chunks, and DEV-R01's two entries carry equal phrase counts (4+4), so entry-recall and span-recall both read 0.5 at k=3; (b) the units are *not* equivalent in general — char-weighted coverage at R01/k=3 is **0.5284** (186/352 evidence chars) because the two entries differ in phrase length, showing entry-recall, span-recall and char-coverage diverge as soon as evidence units are unequal; (c) split/overlap/duplicate handling does not fire on this corpus (disjoint, unique chunks — all 65 chunk texts verified unique) but is proven by synthetic tests and by partition-invariance tests (splitting every chunk in half on the real corpus preserves scores exactly; duplicating every chunk keeps ratios ≤ 1.0); (d) E-012's MRR (0.78125) has no coverage counterpart — it is rank-based over the candidate list and independent of context size; (e) DEV-H01 stays 0 at every k under both metrics (evidence at rerank rank 8) — a ranking gap, not a unit-of-measure artifact.
Chunking independence: `score_case_coverage` accepts any ranked chunk list (`filename`+`text`) and depends only on the union of source text selected — demonstrated by `PartitionInvarianceTests` for all four cases — so a future re-chunking can be scored without re-annotating; expectation when a new configuration arrives: coverage stable, chunk-id recall@k may move.
Commands: build manifest `PYTHONPATH=. python evaluations\evidence_coverage_validation.py --write-manifest` (24 entries, development only); validate/compare `PYTHONPATH=. python evaluations\evidence_coverage_validation.py`; suite `python -m unittest discover -s operator_tests` → **381 tests OK** (339 prior + 42 new); validators `python evaluations/calculate_ground_truth.py` → PASS (7,669 checks, 0 errors).
Verification: dataset v1.1.0 sha `48fcdf…` and corpus sha `2fdf1a7f…` unchanged; all 18 source-document sha prefixes identical to the pre-work audit; no `HELD-` string in manifest or results; no `chunk_id`/`corpus_index` key in the manifest; `validate_manifest_scope` rejects held-out/unknown cases (tested); import hygiene checked in an isolated subprocess; source scan shows no network/paid/legacy imports; only the five new artifacts were written.
Raw artifacts: `evaluations/evidence_manifest_development.json` (sha256 prefix `b95ed46d…`), `evaluations/experiments/evidence_coverage/results.json` (sha256 prefix `be5cb101…`; per-case scores, E-012 reference recall, 16 comparison rows with classification, aggregates, 14 loaded source documents with hashes, notes).
Limits: judgments remain partial (coverage is a lower bound); validation covers the four required cases (the manifest additionally covers dev U01/U02); E-012 replay means this run measures the *existing* chunking configuration only — no new strategy implemented; numeric agreement with E-012 is a property of this corpus and must be re-checked whenever a new chunking configuration is introduced.

## E-014 — Offline chunking comparison (configurations A / B / C)
Status: executed offline on 2026-12-22; measurement only, no configuration adopted; Golden Dataset v1.1.0, the 65-chunk corpus file and all 18 source documents unchanged (sha verified after run); configurations B and C exist only in memory during the experiment; development split only; no held-out access, no paid API, no AWS, no Optuna, no dependency installation, no legacy runtime change, no commit/push.
Repository state: branch `finops-ai-operator`, HEAD `ddd17b3`; pre-existing tracked modifications (`cfo_finops_athena_rag_final.py`, `operator_runtime/baseline.py`) untouched; new files only: `evaluations/chunking_comparison.py`, `operator_tests/test_chunking_comparison.py` (35 tests, TDD red first), artifacts `evaluations/experiments/chunking_comparison/{artifact,results}.json`.
Configurations (retrieval models/parameters unchanged in all three: BM25 top-5, semantic top-5, semantic-first rank union, cross-encoder rerank — the legacy configuration reimplemented in `evaluations.retrieval_experiment`, never imported from the legacy pipeline; only the corpus varies):
- **A** — identity with the existing corpus: header split, greedy paragraph pack ≤1200 chars, sections below 200 chars dropped (65 chunks).
- **B** — the same pipeline minus the `MIN_CHARS_PER_CHUNK` drop: one chunk per header section, 245 chunks (no section exceeds 1200 chars, so no large-section split fires).
- **C** — B plus document title and section hierarchy in a separate `metadata` field (`text` = metadata + "\n\n" + body for retrieval); the E-013 scorer only ever receives `score_view()` = the original body, so **metadata is never credited as evidence** (test: a metadata field containing a verbatim evidence phrase scores 0 through the adapter, while the same phrase passed as chunk text scores 1.0).
Source content coverage (non-whitespace substantive characters; CRLF/blank-line normalization is whitespace, not content):

| config | chunks | covered / total chars | coverage | omitted sections |
|---|---|---|---|---|
| A | 65 | 16,218 / 30,527 | 0.5313 | 180 |
| B | 245 | 30,527 / 30,527 | 1.0000 | 0 |
| C | 245 | 30,527 / 30,527 | 1.0000 | 0 |

A's 180 omitted sections are exactly the `MIN_CHARS_PER_CHUNK` drop (recomputed independently in tests and matched by `(file, raw_start)`): 4–21 per source file, all 18 files affected but none fully omitted (lowest per-file coverage: `04_finops_domains_capabilities.md` 0.1125, `02_finops_scopes.md` 0.1221, `10_budget_forecast_unit_economics.md` 0.1470).

Token size distribution (tiktoken `cl100k_base` over each configuration's retrieval text):

| config | min | median | mean | p90 | max | total |
|---|---|---|---|---|---|---|
| A | 37 | 52 | 57.708 | 92 | 154 | 3,751 |
| B | 2 | 24 | 28.935 | 54 | 154 | 7,089 |
| C | 10 | 41 | 45.233 | 71 | 169 | 11,082 |

Embedding/reranker truncation risk (embedding model's own tokenizer vs `max_seq_length` 256; reranker 512): max chunk model tokens A 156 / B 156 / C 170; **0 chunks over the embedding limit** and **0 rerank-pair risks** in every configuration; C's metadata adds model tokens to every chunk relative to B (mean 47.163 vs 31.682; per-chunk ≥, total strictly greater).

Evidence recall (E-013 `score_case_coverage` span coverage over original document passages — the only chunking-independent judgment; 4 development cases × k=3/4):

| case | k=3 A / B / C | k=4 A / B / C |
|---|---|---|
| DEV-R01 | 0.5 / 0.5 / 1.0 | 1.0 / 0.5 / 1.0 |
| DEV-R02 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 |
| DEV-H01 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| DEV-H02 | 1.0 / 0.5 / 1.0 | 1.0 / 1.0 / 1.0 |
| **mean** | **0.625 / 0.500 / 0.750** | **0.750 / 0.625 / 0.750** |

Cross-checks: config A's 8 rows equal E-013's recorded scores field-by-field; A's rerank orders reproduce E-012's artifact exactly; A context tokens equal E-012's (k=3: 249/285/229/219 = 982 total; k=4: 313/404/304/287 = 1,308); the framework `run_experiment` cross-check (dataset `corpus_index` judgments) runs for **A only** and matches E-013 (k=3 mean 0.625, k=4 mean 0.75), recorded as not applicable for B/C whose indices are config-local.

Evidence recall under comparable per-case token budgets (budget = config A's formatted-context tokens at k; each configuration takes the longest reranked prefix that fits):

| budget | A | B | C |
|---|---|---|---|
| k=3 budgets (249/285/229/219) | 0.625 | 0.625 | **0.750** |
| k=4 budgets (313/404/304/287) | 0.750 | 0.625 | 0.750 |

B's finer chunks under-cover at fixed k (DEV-R01 stays 0.5 at k=4 where A reaches 1.0 — four B chunks cover only 4/8 evidence spans; DEV-H02 k=3 0.5) but fit more chunks inside A's budgets (effective_k up to 6: DEV-H02 at the k=4 budget 287 → 6 chunks / 280 tokens); C reaches DEV-R01 1.0 already at k=3 (A needs k=4) and wins or ties in every cell except DEV-H01, which is 0.0 for all configurations and both k — the E-011/D-028 ranking gap, unaffected by chunking. Context tokens at equal k: A 982/1,308 total (k=3/k=4), B 644/925, C 975/1,232.
Latency (steady-state, models warmed up once before timing, 4 cases, from `StageTelemetry`): totals A 2,511.994 / B 4,025.270 / C 5,264.381 ms; per-stage means semantic 538.424 / 919.014 / 1,230.092 ms (each case encodes the whole configuration corpus — legacy behaviour), reranking 88.688 / 85.553 / 84.568 ms, BM25 0.887 / 1.751 / 1.436 ms. B and C cost +60 % / +109 % vs A, driven by corpus size (65 → 245 chunks).
Determinism: canonical sha256 of each configuration's chunk list is recorded in both artifacts; the report phase rebuilds all three configurations and fails if any hash differs.
Commands: retrieve `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. ..\.venv-finops\Scripts\python.exe evaluations\chunking_comparison.py --phase retrieve` (36 stage results + 36 telemetry entries; model-token statistics from the embedding tokenizer); report `PYTHONPATH=. python evaluations\chunking_comparison.py --phase report` (system Python 3.11.9 + tiktoken); suite `python -m unittest discover -s operator_tests` → **416 tests OK** (381 prior + 35 new); validators `python evaluations\calculate_ground_truth.py` → PASS (7,669 checks, v1.0.0) and `--dataset evaluations\golden_dataset_v1_1.json` → PASS (9,075 checks), 0 errors each.
Verification: frozen hashes unchanged (dataset v1.1.0 `48fcdf…`, v1.0.0 `da5034…`, corpus `2fdf1a7f…`, all 18 source sha prefixes); no `HELD-` string in either artifact; `'optuna' not in sys.modules`; import hygiene checked in an isolated subprocess; source scan shows no network/paid/legacy imports; builders write nothing (test); only the two new artifact files were written.
Raw artifacts: `evaluations/experiments/chunking_comparison/artifact.json` (sha256 prefix `7ed79229…`: stage results + telemetry tagged with `params.chunking_config`, chunk-list hashes, model stats) and `results.json` (sha256 prefix `8b115509…`: per-config coverage/token/truncation stats, 24 evidence-recall rows, 24 budget rows, 24 context-token rows, latency, framework cross-check for A, comparison deltas, 9 notes).
Limits: 4 development cases, partial judgments (coverage is a lower bound); one run per configuration (latency is a single machine/run observation); dataset `corpus_index` judgments are valid only for A — B/C are measured with chunking-independent span coverage alone; budget selection is a greedy rank prefix (no skipping); no generative answer quality measured; B/C are in-memory measurement configurations only — adopting a new chunking would require approval, a regenerated corpus artifact and re-baselined E-012/E-013 (D-031).

- Routing and RAG configuration comparisons / optimization on development set.
- Single-agent vs specialized orchestration on same benchmark.
- Voice-specific tests: transcription, end-to-end turn latency, interruption/cancellation, continuity, numerical speech accuracy.
- Security and failure scenarios, local load/recovery tests.
Define controls, metrics and thresholds before running.

## E-015 - Agentic AI Platform phases 1-6 offline verification (2026-12-29)

- Run ID / UTC timestamp / branch / commit / dirty state: platform-build-2026-12-29, local Windows repository, branch `finops-ai-operator`, HEAD `ddd17b3` (no commit/push during the extension), pre-existing dirty state preserved (no reset/cleanup).
- Hypothesis / variable / baseline / control: not a benchmark experiment - validation that the new platform layer (unified CLI/app, FastAPI adapter, Docker/Compose hardening, observability, Helm chart, CI workflow, docs) satisfies offline contracts without modifying the frozen V3 engine, datasets or existing behavior.
- Environment: `.venv-finops` Python 3.11.9 (Windows PowerShell), `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`. New packages installed in `.venv-finops`: `fastapi==0.115.6`, `uvicorn==0.34.0`, `prometheus-client==0.21.1`, `opentelemetry-api/sdk/exporter-otlp-proto-http==1.29.0`. Installing OTel downgraded `protobuf` 7.37.1 -> 5.29.6 (targeted suites pass; legacy protobuf-7 compatibility not re-verified).
- Commands and results (all offline, no paid API, no AWS, no real Power BI call, no live voice):
  - `python -m unittest discover -s operator_tests -p "<suite>"` (with the venv Python):
    - New platform suites: `test_unified_app.py` 28 OK; `test_api.py` 13 OK; `test_observability.py` 8 OK; `test_deployment.py` 11 OK -> 60 OK.
    - Preserved targeted suites: `test_finops_harness.py` 16 OK; `test_finops_voice_v2.py` 14 OK; `test_finops_voice.py` 18 OK; `test_finops_spoken.py` 8 OK; `test_powerbi_connector.py` 10 OK; `test_finops_operator.py` 13 OK; `test_runtime_contract.py` 18 OK -> 97 OK.
    - Total targeted: **157 tests OK**, 0 failures.
  - Offline CLI spot checks: `python -m finops_app preview --mode weeks --weeks 3 4` returned products actual `16514.53` USD / allocated budget `15255.25` USD / variance `1259.2` USD and internal actual `809.47` USD; `python -m finops_app narration --mode weeks --weeks 3 4` returned local Graph Narration; `python -m finops_app voice` returned readiness flags with `network_calls: 0`; `python -m finops_app ops list` listed 6 read-only operations and 2 mutative (`refresh_powerbi`, `update_powerbi_views`) with their exact confirmation tokens.
  - Container config validation (Compose v2.40.3-desktop.1): `docker compose config` and `docker compose --profile observability config` both render successfully.
- Raw artifacts / deliverables: `finops_app/{selection,reporting,operations,unified,api,telemetry}.py`, updated `finops_app/{harness,__main__}.py`, new `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `requirements-api.txt`, `requirements-ci.txt`, `.env.example` additions, `deploy/observability/**`, `deploy/helm/finops-api/**`, `.github/workflows/finops-platform.yml`, `operator_tests/test_{unified_app,api,observability,deployment}.py`, `docs/PLATFORM_{ARCHITECTURE,INSTALLATION,DEMO,OPERATIONS,LIMITATIONS}.md`, updated `README.md`, `PROJECT_STATE.md`, `DECISION_LOG.md` (D-032..D-040).
- Blockers / not executed: Docker daemon not running (`npipe:////./pipe/dockerDesktopLinuxEngine` unavailable) -> Docker image build and container smoke test not executed locally; `helm` not installed -> `helm lint`/`helm template` not executed locally; no Kubernetes cluster deployment; no real AWS/Power BI/paid LLM call; no live Windows voice session. These gaps are covered statically by `test_deployment.py` and wired into the CI workflow jobs `docker` and `helm` (not yet executed on GitHub).
- Frozen artifacts / constraints: V3 engine and router, Golden Dataset v1.0.0/v1.1.0, knowledge corpus, GEO artifacts and held-out split were not modified or rerun; no tuning on held-out; no `.env` content read/printed; no commit or push.
- Held-out documentation (descriptive only, from prior frozen-engine evaluation, not rerun): 39/40 released answers, 32/32 correct routes, 67/67 correct financial values, 45/54 documentary passages covered, 0 dangerous safety answers; independent semantic evaluation pending; these counts are not a global semantic success rate.
- Outcome / limits / next run: Platform phases 1-6 delivered with offline test evidence and static deployment contracts. Next verification requires an environment with Docker daemon and Helm (or the GitHub Actions workflow) to build/smoke the image and lint/render the chart, followed by an explicitly authorized staging deployment and live pilot. No performance, live-quality or multi-replica session claim is made.

## E-016 - Local Kubernetes smoke and portfolio capture validation (2026-12-30 UTC)

- Run ID / branch / base: publication-validation-2026-12-30, branch `finops-ai-operator`, base `ddd17b3`; local validation only, no commit/push in the validation run.
- Scope / variables: deploy the unmodified Helm chart and existing `finops-api:local` image to local Docker Desktop Kubernetes, then capture 14 Playwright portfolio screenshots; no engine/RAG/dataset change, no held-out or benchmark rerun.
- Environment: context `docker-desktop`, cluster `docker-desktop`, node `docker-desktop` Kubernetes `v1.34.1`, runtime `docker://29.1.3`. Local Windows app PID 26028 on `127.0.0.1:8001` for captures 01-13; temporary local Prometheus `v2.55.1` + Grafana `11.4.0` + `finops-api:local` stack for capture 14. No paid LLM, Groq, AWS/Athena or Power BI call.
- Command (Kubernetes): existing chart `finops-validate` in dedicated namespace `finops-k8s-validation`; `image.repository=finops-api`, `image.tag=local`, `image.pullPolicy=Never`, `FINOPS_HARNESS_MODE=live`, `FINOPS_AUTH_MODE=none`, `FINOPS_LIVE_SYNC=0`, `FINOPS_OTEL_ENABLED=false`, `FINOPS_METRICS_ENABLED=true`, `OPENAI_BASE_URL=http://127.0.0.1:9/v1`, `persistence.modelCache.existingClaim=finops-validate-hf-cache` (2 GiB PVC prefilled from host HF cache), test-only non-credential Secret; port-forward bound to `127.0.0.1:18000`.
- Metrics / results: pod `1/1 Running`, `Ready=True`, `restarts=0`; `/health/live` 200; `/health/ready` 200 (all readiness flags true); `/metrics` 200 (74 lines); `/ui/` 200; JS/CSS 200; `/ui-api/config` 200 (`simulation=true`, live sync off, Groq/voices false). Captures: 14 PNGs in `docs/screenshots/2026-12-30-portfolio/`; 45 real local HTTP GETs fed Prometheus for capture 14, five panels without traffic display `No data`.
- Artifacts: `docs/VALIDATION_2026-12-30.md`, `docs/screenshots/2026-12-30-portfolio/README.md`, 14 PNG + README.
- Outcome / limits: local Kubernetes readiness/HTTP smoke PASS; offline chart requires model-cache PVC and a non-empty client-init key; HPA metrics unavailable (`metrics-server` absent), single replica; no real LLM answer from Kubernetes; production Kubernetes, remote CI and paid integrations remain NOT TESTED. Test namespace/release/PVC/Secret and temporary Grafana stack were removed; port-forward stopped.

## Run record template
- Run ID / UTC timestamp / branch / commit / dirty state:
- Hypothesis / variable / baseline / control:
- Dataset version / split / exact cases / seed:
- Model / prompt / retrieval and tool configuration / runtime version:
- Command and environment / dependencies:
- Metrics and denominators / timings / token and cost telemetry:
- Raw artifacts (paths) / errors / missing measurements:
- Outcome / limitations / decision / next run:
