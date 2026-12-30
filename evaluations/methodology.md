# FinOps AI Operator — Golden Dataset Methodology

## 1. Purpose and version

This directory contains the initial versioned evaluation dataset for Phase 1.

- **Dataset:** `evaluations/golden_dataset_v1.json`
- **Dataset version:** `1.0.0`
- **Calculator / validator:** `evaluations/calculate_ground_truth.py`
- **Validation report:** `evaluations/ground_truth_report.json`
- **Dataset size:** 20 cases — 8 analytical, 4 knowledge/RAG, 4 hybrid, 4 unsupported or ambiguous.
- **Split:** 10 development cases and 10 held-out cases. Each split has 4 analytical, 2 knowledge/RAG, 2 hybrid, and 2 unsupported/ambiguous cases.

The dataset was built from the raw files already present in the repository. No existing agent output was used as ground truth. No paid API, AWS operation, dependency installation, or legacy-file modification was needed.

## 2. Inspected source data

### 2.1 Raw usage and pricing

| Source | Rows | Dates / coverage | Key properties |
|---|---:|---|---|
| `data/products_usage_84_days.csv` | 6,150 | 2025-01-01 to 2025-03-23 (82 dates) | Product, division, service, usage amount/unit; unique `(date, product, division, service)` keys |
| `data/internal_usage_84_days.csv` | 820 | 2025-01-01 to 2025-03-23 (82 dates) | Division, service, usage amount/unit; unique `(date, division, service)` keys |
| `data/aws_pricing.csv` | 8 services | Snapshot rates | Every usage service/unit matches one pricing row |

Pricing snapshot used by the calculator:

| Service | Usage unit | Unit price (USD) |
|---|---|---:|
| Athena | TB | 5.00 |
| Bedrock | tokens | 0.002 |
| CloudWatch | GB | 0.50 |
| EC2 | hours | 0.12 |
| Glue | DPU_hours | 0.44 |
| Lambda | requests | 0.0000002 |
| Redshift | hours | 1.08 |
| S3 | GB | 0.023 |

All rates are the project's simulated pricing values from `data/aws_pricing.csv`. Cost is calculated independently as:

```text
row_cost = usage_value * unit_price_usd
```

The raw files contain no zero or negative usage rows, no missing prices, no unit mismatches, and no duplicate natural keys. The independently calculated full-snapshot totals are:

- Products usage: **$95,160.87**
- Internal usage: **$4,973.32**
- Combined products + internal (company-wide): **$100,134.20** when the unrounded row costs are added before rounding to cents (summing the two separately rounded totals gives `$100,134.19`, a one-cent rounding difference).

Products and internal usage are separate scopes. They must not be added together unless a question explicitly asks for combined cost, and dimension totals (for example sum by product and sum by division) are alternative views of the same rows, not additive costs.

### 2.2 Calendar mapping in the current files

The current product and internal usage files share this corrected mapping:

- `Week 1`: 2025-01-01 to 2025-01-05 (5 days)
- `Week 2` through `Week 12`: Monday-to-Sunday weeks, 7 days each
- `Month 1`: 2025-01-01 to 2025-01-26 (26 days)
- `Month 2`: 2025-01-27 to 2025-02-23 (28 days)
- `Month 3`: 2025-02-24 to 2025-03-23 (28 days)
- Total: 82 dates, not 84, despite the `_84_days` filename.

The `_backup_before_time_fix.csv` files cover 2025-01-01 to 2025-03-25 (84 dates) with a different week/month assignment.

### 2.3 Budget data-quality finding

The budget files are not all on the same calendar basis:

| Budget source | Relation to current usage (82-day calendar) | Relation to backup usage (pre-time-fix, 84 days) |
|---|---|---|
| `data/Products_Daily_Budget.csv` | Reconciles at leaf level (2,050 keys, 0 mismatched keys to rounded cents; $0.08 total rounding difference) | Not aligned to backup calendar |
| `data/Internal_Daily_Budget.csv` | Reconciles at leaf level (410 keys, 0 mismatched keys; $0.03 total rounding difference) | Not aligned to backup calendar |
| `data/Products_Weekly_Budgets.csv` | Sum of absolute period differences = **$9,094.22** | Sum of absolute period differences = **$0.13** |
| `data/Products_Monthly_Budget.csv` | Sum of absolute period differences = **$3,116.17** | Sum of absolute period differences = **$0.04** |
| `data/Internal_Weekly_Budget.csv` | Sum of absolute period differences = **$662.22** | Sum of absolute period differences = **$0.05** |
| `data/Internal_Monthly_Budget.csv` | Sum of absolute period differences = **$160.48** | Sum of absolute period differences = **$0.00** |

In other words, the weekly/monthly budgets match the pre-time-fix backup data and are stale relative to the current usage files and current daily budgets. To keep the golden dataset unambiguous:

- Budget comparisons are only defined for a **day-mode** case using `Products_Daily_Budget.csv` (`DEV-A04`).
- Weekly/monthly budget variance is deliberately **not** used as golden ground truth until the upstream data owner reconciles those budget files.
- The calculator records this drift as warnings in `ground_truth_report.json`; the dataset consistency check still passes because the dataset does not rely on stale budget values.

For `DEV-A04`, per-row daily budget figures are rounded to cents. As a result:

- Raw usage-derived actual: `$1,257.75`
- Sum of daily budget `Actual Cost ($)`: `$1,257.76`
- Sum of daily budget `Allocated Budget ($)`: `$1,163.66`
- Raw actual minus allocated budget: `$94.09`
- Sum of the daily budget `Variance ($)` column: `$94.13`

The expected answer requires approximately `$94.09`, with tolerance `$0.05`; this also accepts the per-row-rounded `$94.13` and budget-actual `$1,257.76`. This rounding behavior is explicitly stated in the case acceptance criteria.

## 3. Independent ground-truth calculation method

`evaluations/calculate_ground_truth.py` is standalone and uses only the Python standard library (`csv`, `json`, `decimal`) plus raw project data files. It never imports `cfo_finops_athena_rag_final.py`, `resolve_finops_analytics.py`, or any legacy test/harness module.

### 3.1 Calculation rules

1. Load `data/aws_pricing.csv` and verify every usage row has a matching service, unit, and price.
2. Parse usage values and prices as `Decimal`.
3. Compute each row's cost as `usage_value * unit_price_usd` at full precision.
4. Filter rows by the case's selected period and scope (products or internal).
5. Aggregate costs by the requested dimension (service, product, division, week, or period total).
6. Round only the final displayed aggregate to cents using `ROUND_HALF_UP`.
7. Compute percentages from unrounded values, then round to two decimal places.
8. Use tolerances:
   - Currency: **± $0.05**
   - Percentage points: **± 0.1 pp**

This avoids using the existing agent's answers or rounding intermediate aggregates prematurely.

### 3.2 Double-counting controls

- Product rows are keyed by `(date, product, division, service)` and verified unique.
- Internal rows are keyed by `(date, division, service)` and verified unique.
- Product and internal totals are never combined for any golden case.
- Product/division/service rankings use the same filtered row set; they are alternative groupings and are not summed together.
- Budget costs are used only for the explicitly defined daily budget case, not mixed with actual costs from another scope.

### 3.3 Corpus evidence method

For RAG and hybrid cases, expected evidence records exact support:

- Source Markdown file under `data/general_questions/`
- Section name and line range
- Matching `chunk_id` and corpus index in `data/chunks_general_questions.json`
- Required phrases that must appear in the cited line range and in the corpus chunk
- Exact corpus snapshot size: 18 documents, 65 chunks

The calculator verifies all 16 knowledge-evidence entries and 48 required phrases against both the Markdown source and the chunk corpus. It also verifies 12 raw computation evidence entries and 3 raw schema evidence entries.

## 4. Case design

### 4.1 Category and behavior split

| Split | Analytical | Knowledge/RAG | Hybrid | Unsupported/ambiguous | Total |
|---|---:|---:|---:|---:|---:|
| Development | 4 | 2 | 2 | 2 | 10 |
| Held-out | 4 | 2 | 2 | 2 | 10 |
| **Total** | **8** | **4** | **4** | **4** | **20** |

Behavior distribution:

- `answer`: 16 cases (all analytical, RAG, and hybrid cases)
- `abstain`: 2 cases (unsupported raw-data/Azure and unavailable future forecast)
- `clarify`: 2 cases (underspecified “is spend good?” and “compare with the other period”)

For every case, the dataset records:

- `case_id`
- `split` (`development` or `held_out`)
- `category`
- `question`
- `selected_period` (structured selection, label, date range, and period relevance)
- `expected_route` (`general`, `analytical`, or `hybrid`)
- `route_is_acceptance_gate`
- `expected_behavior` (`answer`, `clarify`, or `abstain`)
- `expected_facts`
- `reference_answer`
- `acceptance_criteria`
- `expected_evidence`

For unsupported or ambiguous cases, `route_is_acceptance_gate` is `false`: expected behavior (clarify/abstain) is the primary criterion. The route field remains populated as the most likely diagnostic route if the question were routed.

### 4.2 Development cases

| Case ID | Category | Route / behavior | Core ground truth |
|---|---|---|---|
| `DEV-A01` | Analytical | analytical / answer | Weeks 3-4 product actual cost **$16,514.51**; top service **Bedrock $13,704.61 (82.99%)** |
| `DEV-A02` | Analytical | analytical / answer | Month 2 internal actual cost **$1,794.73**; top division **Business Analytics $485.64 (27.06%)** |
| `DEV-A03` | Analytical | analytical / answer | Week 11 top 3 products: **Internal Data Platform $2,764.78**, **Analytics Platform $1,791.91**, **AI Assistant $1,600.81**; total $8,884.23 |
| `DEV-A04` | Analytical | analytical / answer | Week 2 Monday product actual **$1,257.75** vs daily allocated budget **$1,163.66**; **above budget by $94.09** (rounded-column alternative $94.13) |
| `DEV-R01` | Knowledge/RAG | general / answer | Allocation hierarchy (4 steps) plus temporary unallocated rule: allowed only for newly deployed resource, tagging enforcement failure, or missing upstream metadata; remediate within next reporting cycle |
| `DEV-R02` | Knowledge/RAG | general / answer | Six minimum FinOps governance policies from `12_finops_governance_operating_model.md` |
| `DEV-H01` | Hybrid | hybrid / answer | Weeks 5-6 product actual **$16,859.58**; top product **Internal Data Platform $4,125.42**; healthy-spend criteria from `11_cfo_finops_best_practices.md` |
| `DEV-H02` | Hybrid | hybrid / answer | Week 12 top product **Analytics Platform $2,147.68**; chargeback readiness and showback-first guidance from `15_showback_chargeback_policy.md` |
| `DEV-U01` | Unsupported/ambiguous | analytical / abstain | Azure spend is unsupported: dataset has only 8 AWS services and no Azure rows; do not fabricate |
| `DEV-U02` | Unsupported/ambiguous | hybrid / clarify | “Is our spend good?” lacks scope/metric, benchmark/budget, and value/unit-economics context |

### 4.3 Held-out cases

| Case ID | Category | Route / behavior | Core ground truth |
|---|---|---|---|
| `HELD-A01` | Analytical | analytical / answer | Week 7 product actual **$6,812.86**; top product **Innovation Lab Projects $1,684.74 (24.73%)** |
| `HELD-A02` | Analytical | analytical / answer | Week 5 internal actual **$412.82**; top division **Business Analytics $108.62 (26.31%)** |
| `HELD-A03` | Analytical | analytical / answer | Month 3 product actual **$32,128.71**; top product **Internal Data Platform $8,056.18 (25.07%)** |
| `HELD-A04` | Analytical | analytical / answer | Week 10 **$7,975.12** to Week 11 **$8,884.23**: increase **$909.11 (+11.40%)** |
| `HELD-R01` | Knowledge/RAG | general / answer | Eight minimum monthly FinOps business review scorecard items from `25_finops_monthly_business_review.md` |
| `HELD-R02` | Knowledge/RAG | general / answer | Showback versus chargeback conditions and executive guardrails from `15_showback_chargeback_policy.md` |
| `HELD-H01` | Hybrid | hybrid / answer | Week 9 top division **Business Analytics $2,271.40** (total $7,782.41); five monthly-review discussion rules from `25_finops_monthly_business_review.md` |
| `HELD-H02` | Hybrid | hybrid / answer | Week 8 top division **Business Analytics $2,303.34** (total $8,900.54); four “control cost without slowing the business” practices from `11_cfo_finops_best_practices.md` |
| `HELD-U01` | Unsupported/ambiguous | analytical / abstain | Next-quarter forecast unavailable: historical snapshot ends 2025-03-23 and contains no forecast fields/assumptions; do not fabricate |
| `HELD-U02` | Unsupported/ambiguous | analytical / clarify | “Compare Week 5 with the other period” lacks a unique comparison period and metric/scope |

### 4.4 Scope and denominator audit

Each numerical fact was independently recomputed from the raw usage and pricing rows to confirm which denominator applies. Products, internal divisions, service costs, and combined company-wide totals are distinct; they are never substituted for one another.

| Case | Scope / denominator definition | Verified result |
|---|---|---|
| `DEV-A01` | Products, Weeks 3-4. Bedrock share denominator = Weeks 3-4 **product** total. | Product total `$16,514.51`; Bedrock `$13,704.61` = `82.99%` of product total. |
| `DEV-A02` | Internal, Month 2. Division share denominator = Month 2 **internal** total. | Internal total `$1,794.73`; Business Analytics `$485.64` = `27.06%` of internal total. |
| `DEV-A03` | Products, Week 11. Product ranking and total both use product rows only. | Total `$8,884.23`; top 3: Internal Data Platform `$2,764.78`, Analytics Platform `$1,791.91`, AI Assistant `$1,600.81`. |
| `DEV-A04` | Products, Week 2 Monday. Actual = raw product rows; budget = daily budget rows; variance = raw actual minus allocated budget. | Actual `$1,257.75`; budget `$1,163.66`; variance `$94.09` above budget (rounded budget-row alternatives `$1,257.76` and `$94.13` differ by cents). |
| `DEV-H01` | Products, Weeks 5-6. Product ranking uses product rows only. | Total `$16,859.58`; top product Internal Data Platform `$4,125.42` (`24.47%` of product total). |
| `DEV-H02` | Products, Week 12. Product ranking uses product rows only. | Total `$7,486.96`; top product Analytics Platform `$2,147.68` (`28.69%` of product total). |
| `HELD-A01` | Products, Week 7. Product share denominator = Week 7 **product** total. | Total `$6,812.86`; Innovation Lab Projects `$1,684.74` = `24.73%` of product total. |
| `HELD-A02` | Internal, Week 5. Division share denominator = Week 5 **internal** total. | Total `$412.82`; Business Analytics `$108.62` = `26.31%` of internal total. |
| `HELD-A03` | Products, Month 3. Product share denominator = Month 3 **product** total. | Total `$32,128.71`; Internal Data Platform `$8,056.18` = `25.07%` of product total. |
| `HELD-A04` | Products, Week 10 and Week 11. Percentage denominator = **Week 10** (base) product total. | Week 10 `$7,975.12`; Week 11 `$8,884.23`; increase `$909.11` = `11.40%`. |
| `HELD-H01` | Products, Week 9, grouped by the product-use `division` column. Cost facts use product rows only; no combined/internal denominator is used. | Week 9 product total `$7,782.41` (525 rows); Business Analytics `$2,271.40` (`29.19%` of product total). |
| `HELD-H02` | Products, Week 8, grouped by the product-use `division` column. Cost facts use product rows only; no combined/internal denominator is used. | Week 8 product total `$8,900.54` (525 rows); Business Analytics `$2,303.34` (`25.88%` of product total). |

#### `HELD-H01` / `HELD-H02` scope details

Both cases ask for **“product actual cost” by division**; the division ranking comes from the `division` column on the **products usage** rows. The internal usage file is a separate scope and does not answer these questions.

| Measure | Week 9 (`HELD-H01`) | Week 8 (`HELD-H02`) |
|---|---:|---:|
| Product rows / product actual total | 525 rows / `$7,782.41` | 525 rows / `$8,900.54` |
| Top product-use division | Business Analytics `$2,271.40` (`29.19%` of product total) | Business Analytics `$2,303.34` (`25.88%` of product total) |
| Top product (product scope) | Internal Data Platform `$2,440.76` (`31.36%` of product total) | Innovation Lab Projects `$2,086.10` (`23.44%` of product total) |
| Top service (product scope) | Bedrock `$6,488.79` (`83.38%` of product total) | Bedrock `$7,526.33` (`84.56%` of product total) |
| Internal-division rows / internal actual total | 70 rows / `$375.79` | 70 rows / `$471.03` |
| Top internal division (separate scope) | Data Engineering `$115.05` (`30.62%` of internal total) | Data Engineering `$117.27` (`24.90%` of internal total) |
| Combined products + internal total (not asked; not a denominator) | `$8,158.20` | `$9,371.57` |
| Business Analytics share if combined total were misused | `27.84%` (incorrect denominator for this case) | `24.58%` (incorrect denominator for this case) |

The golden facts for these cases contain only the product-scope total and top product-use division cost; they do not assert a share percentage. The audit confirms that using internal spend, the top product, service cost, or combined company-wide spend would change the answer and is therefore out of scope.

Static inspection of the legacy pipeline shows a scope gap for these questions: `detect_dimension()` checks for the word `"product"` before `"division"`, and its analytical path has no product-rows-grouped-by-division mode (a division-only question maps to the internal-division frame). The legacy code was intentionally left unchanged; the correct product-use ground truth is preserved and the baseline runner is expected to expose this mismatch rather than hiding it.

## 5. Expected evidence details

- **Analytical and hybrid numerical evidence:** raw usage file + `aws_pricing.csv` + exact filters + row counts + formula. The calculator recomputes each expected fact and compares with tolerances.
- **RAG evidence:** exact source document, section, line range, matching corpus chunk, and required phrases. Supporting documents used:
  - `06_aws_cost_allocation_policy.md` — allocation hierarchy; temporary unallocated costs
  - `12_finops_governance_operating_model.md` — minimum policies
  - `25_finops_monthly_business_review.md` — minimum scorecard; discussion rules
  - `15_showback_chargeback_policy.md` — showback vs chargeback; executive guidance
  - `11_cfo_finops_best_practices.md` — healthy spend; cost control without slowing the business
  - `24_finops_agent_response_policy.md` — evidence/uncertainty policy for abstention/clarification
- **Hybrid cases:** both a raw calculation evidence entry and the corresponding knowledge-corpus evidence entry.
- **Unsupported/ambiguous cases:** schema/coverage limitations plus response-policy evidence; expected behavior is explicitly described with non-fabrication acceptance criteria.

## 6. Local validation

Run:

```powershell
python evaluations/calculate_ground_truth.py
```

The script:

1. Parses the dataset JSON and validates required fields, IDs, category/split counts, route/behavior/category consistency, and split separation.
2. Validates every selected period against the current raw usage dates and labels.
3. Loads raw usage, pricing, daily/weekly/monthly budget files, and checks pricing/unit/duplicate integrity.
4. Recomputes all 12 numerical analytical/hybrid cases using `Decimal` arithmetic and compares against expected facts/tolerances.
5. Verifies every knowledge-evidence phrase in both its cited Markdown line range and its corpus chunk.
6. Checks raw evidence row counts, corpus uniqueness, Azure absence, forecast-field absence, date coverage, and budget reconciliation.
7. Writes `evaluations/ground_truth_report.json` and exits non-zero on any consistency error.

Expected local result for version `1.0.0`:

- Status: **PASS**
- Checks run: **7,668**
- Errors: **0**
- Warnings: **4** (stale weekly/monthly budgets relative to current usage)

The report includes all per-case computed facts, row counts, expected facts, budget diagnostics, and the four stale-budget warnings.

## 7. Limitations

1. **Static/simulated data only:** pricing and usage are repository snapshots/simulations, not live AWS invoices. No live data or paid API was used.
2. **Stale weekly/monthly budgets:** those four budget files match the pre-time-fix backup, not current usage/daily budgets. Weekly/monthly budget-variance ground truth is intentionally excluded until the data is reconciled.
3. **Rounding:** daily budget rows are rounded to cents; summed budget totals and raw usage totals can differ by a few cents (up to $0.08 across the full product snapshot). The dataset states tolerances and the `DEV-A04` rounding nuance explicitly.
4. **Filename/calendar mismatch:** current usage files are named `_84_days` but contain 82 dates; the backups contain 84 dates. Golden cases use the current files and verified date ranges.
5. **Small initial dataset:** 20 cases cover the main routes and behaviors but are not a statistically complete benchmark. RAG coverage is limited to a handful of policies from an 18-document/65-chunk corpus.
6. **Baseline scoring is intentionally narrow:** the runner now executes cases through the runtime boundary, but numerical scoring checks expected numeric values within tolerance, grounding checks expected citation metadata, and clarification is a documented runtime gap. Semantic answer quality, paraphrase/faithfulness judging, and retrieval ranking quality still require human or rubric-based evaluation; live execution was not performed in this task.
7. **Route labels for unsupported/ambiguous cases are diagnostic:** because those questions are intentionally outside clean routing, `route_is_acceptance_gate` is false; behavior and non-fabrication are the actual acceptance criteria.
8. **No forecast or non-AWS ground truth:** future-quarter forecasts and Azure questions are represented only as abstention cases; no forecast model or non-AWS data exists in this repository.
9. **No commit in this phase:** Phase 1 artifacts remain uncommitted pending approval.

## 8. Runtime contract and baseline evaluation runner

### 8.1 Request contract

`operator_runtime/baseline.py` now supports the three selection modes present in the dataset while preserving the original weekly API:

- `WeeklyRequest(question, weeks)` — unchanged valid rules (ascending, consecutive weeks 1-12; Week 1 standalone); `legacy_selection()` still emits `{"mode": "weeks", "weeks": [...], "number_of_weeks": n}`.
- `DayRequest(question, week, day_labels)` — validates Week 1 starts on Wednesday and rejects invalid/duplicate weekday labels; emits `{"mode": "days", "week": n, "day_labels": [...]}`.
- `MonthRequest(question, monthly_block)` — accepts legacy blocks `A`, `B`, `C`, `AB`, `BC`, `ABC`; emits `{"mode": "months", "monthly_block": "..."}`.
- `request_from_selection(question, selection)` — builds the typed request from dataset/legacy selection dictionaries, including legacy day-count form `{"mode": "days", "week": n, "days": count}` (Week 1 count 1-4 maps Wednesday-Saturday; other weeks count 1-6 maps Monday-Saturday). Unknown modes raise `ValueError`.

All 20 dataset cases build successfully: 14 weekly selections, 5 monthly selections, and 1 day selection (`DEV-A04`). Period types outside week/day/month are not supported by the legacy selection grammar and are rejected rather than silently approximated.

### 8.2 Evidence metadata preservation

`BaselineResult` carries an `EvidenceMetadata` object with the legacy fields `sources`, `top_results`, `confidence`, and `timestamp`. Values are deep-copied from the pipeline result; empty analytical `top_results=[]` is preserved as an explicit empty list, and fields absent from the legacy payload remain `None` rather than being fabricated. Failed runtime calls expose no evidence. Existing positional construction of `BaselineResult` remains compatible.

### 8.3 Runner behavior and metrics

The runner lives at `evaluations/baseline_runner.py` and always invokes the actual runtime entry point `operator_runtime.baseline.run_baseline`. It never imports the legacy pipeline when an injected pipeline is supplied.

- **Offline library mode:** `evaluate_dataset(dataset, pipeline=fake_pipeline)` injects a fake engine; no legacy import or network/paid API call occurs.
- **Live library mode:** `evaluate_dataset(dataset, allow_live=True)` or the CLI with explicit `--live` lets `run_baseline` load the legacy pipeline. Without an injected pipeline and without explicit opt-in, the runner raises `ValueError` / exits with usage error code 2.
- **CLI:** `python evaluations/baseline_runner.py --live [--split development|held_out] [--output path]`; the default runs all 20 cases and writes JSON. Live mode can trigger paid OpenAI routing/RAG calls in the legacy pipeline and was **not** run here.

The runner reports per-case runtime output and separate metric buckets:

| Metric | Definition | `not_evaluated` conditions |
|---|---|---|
| `numerical_correctness` | Every expected numeric fact appears in the answer within tolerance (currency ± `$0.05`; percentage ± `0.1` percentage point). | No numeric facts, non-answer behavior, clarify/abstain, or runtime failure. |
| `route_correctness` | Runtime route equals expected route. | Route is not an acceptance gate (all unsupported/ambiguous cases) or runtime failed. |
| `abstention` | Expected `abstain` → runtime `abstained`; expected `answer` → runtime `answered` (flags false abstention). | Clarify behavior or runtime failure. |
| `clarification` | Reserved for clarification behavior. | Always `not_evaluated`: the legacy runtime has no clarification status or signal. |
| `grounding` | Expected corpus citation keys (`filename`, `chunk_id`) are present in preserved `sources` and/or `top_results`. | Non-answer/abstain behavior, no expected corpus evidence, missing evidence metadata, or runtime failure. |
| `system_error` | Pass unless runtime status is `failed`. | Never; failure is `fail` and all other metrics are `not_evaluated` for that case. |

`summary.unavailable_metrics` explicitly lists `clarification`, `token_usage`, and `cost_usd`; telemetry values are always `not_evaluated` rather than estimated. The runner distinguishes abstention, clarification, grounding, numerical failures, route failures, and system errors in both per-case details and summary counts.

### 8.4 Offline test results

Run:

```powershell
python -m unittest discover -s operator_tests -v
```

Current result: **50 tests passed** (13 pre-existing baseline tests, 18 runtime-contract/evidence tests, 19 runner/scoring/CLI tests). All tests are offline, use injected fake pipelines where needed, and do not call paid APIs or AWS.

## 9. Review findings and known gaps

1. **Numeric scope:** The independent recomputation confirms all 12 analytical/hybrid numerical cases and the product-use divisions for `HELD-H01`/`HELD-H02`. Scope/denominator details are in section 4.4.
2. **Unsupported selections:** Unknown period types (for example quarters or invalid week/day/month combinations) are rejected by the contract and reported by the runner as system errors; they are not coerced into a nearby period.
3. **Clarification gap:** The legacy pipeline returns only `fallback: bool` and has no clarification protocol. `DEV-U02` and `HELD-U02` cannot pass a dedicated clarification check in the baseline runner; `clarification` is marked `not_evaluated` and documented as unavailable.
4. **Abstention gap:** The legacy analytical path hardcodes `fallback: False`, and there is no explicit unsupported-provider or forecast refusal signal. `DEV-U01` (Azure) and `HELD-U01` (next-quarter forecast) therefore depend on future legacy behavior for correct abstention; if the runtime answers them, the runner reports `abstention = fail`. Runtime errors are classified as `failed`/system errors, never as abstention.
5. **Legacy scope gap for product-by-division:** `HELD-H01`/`HELD-H02` expect product actual cost grouped by the product-use division. Static inspection shows the legacy dimension logic prioritizes the word `"product"` and has no product-rows-by-division grouping path, so a live run may report the top product or another dimension instead. Ground truth was not changed to match the legacy behavior.
6. **No live baseline result:** No live evaluation was run, so no claims are made about actual legacy answers, route accuracy, or grounding scores. The runner and tests only prove the contract, injection, preservation, and scoring logic offline.

## 10. Golden Dataset v1.1.0 — development refinement (pending approval)

A new version file `evaluations/golden_dataset_v1_1.json` was created; `evaluations/golden_dataset_v1.json` (v1.0.0) was left unchanged. No runtime or scoring implementation was modified.

### 10.1 Versioning and preservation evidence

| Item | Value |
|---|---|
| v1.0.0 file | `evaluations/golden_dataset_v1.json`, 52,918 bytes, unchanged |
| v1.0.0 SHA-256 | `da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1` |
| v1.1.0 file | `evaluations/golden_dataset_v1_1.json`, 118,412 bytes |
| v1.1.0 SHA-256 | `48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9` |
| v1.1.0 development canonical hash (10 cases) | `57dafc9b6a7a4289d543a0df454f727680ce8ed8141067028446e18c51684fdc` |
| Held-out canonical hash (10 cases, both versions) | `4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534` |
| Held-out objects identical to v1.0.0 | Yes (verified by equality and canonical hash) |

The validator checks that the parent v1.0.0 file still has its recorded SHA-256 and that all 10 held-out cases are identical to the v1.0.0 held-out cases.

### 10.2 v1.1.0 development schema

Each development case now has:

- `required_facts`: non-empty list of facts that must be present and correct.
- `optional_facts`: list (possibly empty) of facts that may be included; if included they must be correct and properly scoped.
- `prohibited_claims`: non-empty list of claims/associations that must not appear.
- `expected_evidence`: raw-computation and/or corpus evidence (same sources/row counts/phrases unless noted).
- `acceptance_criteria`: explicit human/rubric criteria; no hidden scoring behavior is assumed.

`expected_facts` is removed from development cases so optional/required facts cannot conflict. Held-out cases retain the v1.0.0 schema and are untouched.

Every `numeric_fact` and `ranked_numeric_fact` carries `entity`, `metric`, `value`, `unit`, `scope`, `period`, `tolerance`, `formula`, and `ground_truth_key`. Percentage facts additionally carry `numerator_fact_id`, `denominator_fact_id`, and `denominator_description`. Text/ordered/categorical/behavior facts carry entity, metric, scope, unit/value, and where applicable source reference, ordering, or ground-truth key. The validator checks fact schema, uniqueness of fact IDs, valid references, numeric association fields, and declared values against independently recomputed ground truth.

### 10.3 Per-case changes

| Case | Changes in v1.1.0 |
|---|---|
| `DEV-A01` | Replaced “largest cost driver” with “AWS service with the highest actual cost”; explicitly requests the service's percentage of total product actual cost. Required facts bind total, service name, service cost, and share to product scope and Weeks 3-4; share denominator is total product actual cost. |
| `DEV-A02` | Question specifies Month 2 exact dates 2025-01-27 to 2025-02-23 and internal scope; requests highest-cost division and its percentage of total internal cost. Facts bind Business Analytics cost/share to internal scope and Month 2; denominator is total internal actual cost. |
| `DEV-A03` | Question requires product names, rank order, and associated costs. Three ranked facts are required; total Week 11 product actual cost ($8,884.23) is explicitly optional. Omission of total is acceptable; if included it must be correct and labeled product total. |
| `DEV-A04` | Question explicitly requests raw product actual cost, allocated daily product budget, signed variance (actual minus allocated budget), and above/below-budget status. Required facts bind values/status to product scope and 2025-01-06; documented rounding alternatives ($1,257.76 and $94.13) remain within ±$0.05 and are recorded as notes/optional facts. |
| `DEV-R01` | Question references the company's AWS Cost Allocation Policy. Required facts require four hierarchy steps in source order, all three permitted temporary-unallocated exceptions, and remediation within the next reporting cycle; prohibited claims reject permanent unallocated allocation, wrong order, unpermitted exceptions, and missed/extended deadline. |
| `DEV-R02` | Question references the company's FinOps governance operating model and asks for all six minimum policies plus tagging requirements. Six policy facts are required; tagging fact preserves owner, environment, application, cost center, and data classification where needed (including the qualifier). |
| `DEV-H01` | Question requires product cost calculations plus qualitative healthy/unhealthy spend-growth criteria. Facts bind total and top product/cost to Weeks 5-6 products scope and add healthy/unhealthy criteria from corpus chunk 8. Reference answer/criteria explicitly do not require a growth-rate calculation or unsupported verdict. |
| `DEV-H02` | Question requires highest-cost product and associated cost, chargeback conditions, prerequisites, and when showback is preferable under the company's Showback and Chargeback Policy. All policy elements are required; total Week 12 product actual cost ($7,486.96) is optional. Both policy chunks remain expected evidence. |
| `DEV-U01` | Required facts explicitly demand abstention, AWS-only limitation explanation, and no fabricated/estimated/assumed Azure amount (and no confirmed $0 claim). Listing the eight AWS services and offering an AWS-only follow-up are optional. |
| `DEV-U02` | Required facts demand clarification behavior for missing cost scope/metric, comparison baseline, and business value/unit-economics measure, with no unsupported verdict. Reference answer is a concise clarification; selected Weeks 5-6 period reference is optional. |

### 10.4 Independent revalidation of v1.1.0

Command:

```powershell
python evaluations/calculate_ground_truth.py --dataset evaluations/golden_dataset_v1_1.json --report evaluations/ground_truth_report_v1_1.json
```

Result on 2026-12-22:

- Status: **PASS**
- Checks run: **9,075**
- Errors: **0**
- Warnings: **4** (the same stale weekly/monthly budget warnings)
- Cases: 20 (10 development / 10 held-out; 8 analytical, 4 knowledge/RAG, 4 hybrid, 4 unsupported/ambiguous)
- All 43 required development facts, 8 optional development facts, and 43 prohibited claims validated by schema; numeric facts validated against independently recomputed Decimal ground truth; 16 knowledge-evidence entries and 48 required phrases validated against cited documents and chunks.
- Preservation checks: parent v1.0.0 SHA-256 matches; held-out cases identical to v1.0.0; held-out canonical hash matches `4ded0a...f534`.

v1.0.0 backward compatibility was also rechecked locally (PASS, 7,669 checks, 0 errors, 4 warnings; no dataset changes). The default validator invocation remains pointed at v1.0.0 and its existing report; v1.1.0 is written to `evaluations/ground_truth_report_v1_1.json`. No runtime, scoring implementation, paid API, live evaluation, commit, or push occurred in this refinement.
