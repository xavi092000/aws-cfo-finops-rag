# CFO FinOps — local live synchronization
Install over the guided-completed-v1 working tree. No V3 or dataset files are changed.
57 web tests passed with isolated local CSV fixtures and mocked external services.
No calls to AWS, Power BI, Groq or OpenAI were made.

## Start
Stop the old local web server first. In the project PowerShell:
```powershell
$env:FINOPS_LIVE_SYNC = "1"
& $py -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8001 --no-access-log
```
Open http://127.0.0.1:8001/ui/ and apply a period. In step 4 use the separate
Live Athena & Power BI synchronization panel. The existing simulation buttons
remain simulation-only. Without FINOPS_LIVE_SYNC=1 the live endpoints are disabled.
The web guard permits only local same-origin ports 8000 and 8001.

The real preview uses no network. Verify the selected dates/weeks, Athena profile,
region, database, workgroup, result S3 path, Power BI workspace and dataset and
the SQL before confirming. Execution checks Power BI history/guards, verifies
period coverage using two Athena SELECT queries, runs three fixed view replacements
in order, checks refresh guards again, then submits one refresh. No automatic retry.
Use Check real refresh status; completion requires a matching requestId, not the
latest unrelated refresh. The automatic choice retains the 20-minute cooldown and
3 attempts/hour guard from the legacy flow plus local recent-429 cooldown.

## Sources and scope
Uses the two existing complete daily marts (mart_product_cfo_daily_full and
mart_division_cfo_daily_full), instead of deleting S3 prefixes and rebuilding
tables in day mode. This requires full marts to exist with complete selected
periods and compatible schema. The historical product/internal service scope
for months vs day/week is preserved in the Athena views; the local dashboard
is still based on local CSVs and may differ in scope or freshness.
The Power BI report opens separately; filters, connection to the three views,
report visibility and equality to local CSVs are not verified by this feature.

## Failure/recovery
Athena updates are not transactional across the three views. If status is partial
or unknown, do not retry blindly. Verify actual Athena query history and all three
view definitions and Power BI refresh history. The pending marker
outputs/live_sync_pending.json blocks further writes even across app restarts.
It is normally removed only after matching Power BI completion. If recovering
manually, inspect and reconcile the actual resources first, then archive the
marker out of this path while the app is stopped; never clear it merely to bypass
the protection. If a refresh returns no correlatable request ID, inspect Power BI
manually. Closing browser or server does not cancel submitted cloud work.
Use a single local worker; do not run legacy or other writers concurrently.
Shared cloud permissions, datasource config, actual AWS charges and Power BI
quota/capacity are not verified. This is not a Kubernetes deployment path.

## Local configuration
Reuse project/parent .env variable names; do not embed secrets in this archive.
AWS_PROFILE (default terraform-runner), AWS_REGION, ATHENA_DATABASE,
ATHENA_WORKGROUP, ATHENA_RESULTS_S3; TENANT_ID, CLIENT_ID, CLIENT_SECRET,
WORKSPACE_ID, DATASET_ID. AWS must authorize the two data reads, three DDL
operations and query-results access. Power BI must authorize refresh history
and dataset refresh. No new credentials are requested or printed.

## Disable
Stop the server and use Remove-Item Env:FINOPS_LIVE_SYNC -ErrorAction SilentlyContinue
before restarting (also remove any explicit FINOPS_LIVE_SYNC=1 in .env, if added).
