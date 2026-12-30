# CFO FinOps — Guided experience completion

Apply this patch over the working tree used to create finops-guided-resume.zip.
The original guided implementation is preserved. The patch changes only the web
presentation, dashboard JavaScript and HTML, and adds two regression tests.

## Corrections
- Analysis identity includes the whole preview, so internal budget changes invalidate stale narration.
- Charts explicitly distinguish product and internal scopes.
- The dashboard labels recorded CSV variance separately from actual minus budget and flags reconciliation discrepancies.
- Narration is disabled for pending selection changes until the user applies the period.

## Validation
137 targeted Python tests passed with isolated synthetic CSV fixtures and mocked
providers: web 38, unified CLI 28, API 13, voice 32, harness 16, Power BI 10.
JavaScript syntax checks passed. All 43 Python files from finops_app and
operator_runtime are unchanged from the supplied archive.
No paid API calls, real AWS/Power BI mutations, or held-out reruns.

The supplied archive did not contain production CSVs. Fixtures used for local
tests are not included in this patch. Browser interaction, live microphone/audio,
real data reconciliation and actual deployment remain to be verified on Windows.
Athena and refresh controls in the guided flow remain simulations; the Power BI
report link is external and not synchronized. Hands-free voice is half duplex
(listening pauses during speech).

## Launch
Stop any previous Uvicorn instance before applying this patch.
From the repository root, in PowerShell:
```powershell
$py = "$HOME\aws-cfo-finops-rag\.venv-finops\Scripts\python.exe"
& $py -m unittest discover -s operator_tests -p "test_finops_web*.py" -v
& $py -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log
```
Open http://127.0.0.1:8000/ui/ and hard-refresh. Test guided mode from the greeting
through period selection, preview, simulated operations, narration and CFO
questions. Only explicitly enabled live voice/chat may incur provider costs.
