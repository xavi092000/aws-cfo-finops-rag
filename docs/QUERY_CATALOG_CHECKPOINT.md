# GEO2 Query Understanding phase — Catalog + bounded model pilot
Confirmed Windows CSV headers: usage and pricing comma separated; daily budgets
semicolon separated. Reader uses UTF-8 BOM-aware decoding, exact headers,
strict period availability and price-key presence; no financial answers are
computed. Observed entities are selected-period-specific and scope-specific.
Daily budget capability checks coverage of daily dimension keys and nonempty
allocated budget; it does NOT certify numeric budget values or data quality.
Month A/B/C maps weeks 1–4, 5–8, 9–12 per existing benchmark.
The exact local rows, week/day labels, price keys, and completeness still need
the user's read-only preflight; 11 tests use synthetic fixtures only.
No runtime files from v1 overwritten, no live API calls, no held-out access.

## Apply
Run the 11 offline tests, then:
python -m evaluations.query_understanding_pilot --check --output outputs/query_understanding/catalog-check.json

The preflight validates all 80 development selections, prints a concise summary,
and writes period statistics. It checks the frozen development file hash;
never reads held-out. It fails closed on unknown schemas/price keys/periods.
If it fails, investigate and do not weaken the checks blindly.

## Subsequent optional live pilot (not run, requires valid API key and
## two explicit supported distinct model IDs)
python -m evaluations.query_understanding_pilot --live --generator-model MODEL1 --judge-model MODEL2 --output outputs/query_understanding/pilot1.json

Six fixed development questions, max 24 chat completion requests, SDK retries
disabled, 3000 completion-token limit per request, timeout 60 sec. Standard
Chat Completions call, no SDK model compatibility validated; exact model IDs
must be chosen/verified locally. Model identity difference does not imply
statistical independence. The full benchmark is not run by this CLI.
No gold claims, expected behavior or expected route are sent to either model.
Expected route/behavior included in report only for later manual comparison.
No execution, no retrieval, no formal accuracy claimed. Judge not calibrated.
