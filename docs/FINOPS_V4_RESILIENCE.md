# CFO FinOps V4 — resilience acceptance tests

Run from the repository root:

```powershell
& $py -m evaluations.finops_resilience
```

The standalone command runs nine fault-injection scenarios using the existing
FastAPI application and Harness with an injected deterministic worker. The
ASGI HTTP transport does not open a network socket. The Python audit guard
rejects external connection attempts, DNS and subprocess launch. No credentials
are needed and no cloud integrations or V3 engine/model initialization are
requested. Production defaults and frozen datasets are unchanged.

| Scenario | Expected contract |
|---|---|
| Worker exception | HTTP 500, sanitized error, previous history unchanged, next request succeeds |
| Malformed release | HTTP 500, no answer or internal trace released, recovery |
| Validation gate block | HTTP 422, no blocked answer released, recovery |
| Running timeout | HTTP 504, slot retained until actual completion; other user gets 429; no late answer |
| Running cancel | HTTP 408, slot retained, late answer discarded; recovery |
| Queued cancel | HTTP 408, queued job never executed, running user unaffected |
| Telemetry observer failure | Released turn remains successful despite observer exception |
| Unavailable harness | Live 200, ready 503, request 503; fresh configured startup restores service |
| Shutdown with running job | Readiness 503 and truthful undrained shutdown; late result suppressed, worker eventually drains |

Each scenario runs in a separate in-process application/harness with bounded
waiting and deterministic worker events. The report contains scenario results
and counts, not application questions, answer text, credentials or provider
traces. The CLI exits 0 only when all scenarios pass and there are no detected
external operation attempts. Result: outputs/finops_resilience/v4-fault-injection.json.

## Interpretation and limits

These are local application-level failure tests, not live model-provider or
infrastructure failure measurements. The synthetic worker can block or raise;
it does not contact a real provider. A running Python thread cannot be forcibly
cancelled by the harness. Cancellation/timeout suppresses delivery and retains
the slot until the worker actually stops. A real stuck provider could occupy
that slot much longer. The fresh-app startup test is not automatic failover or
persistent session recovery. No Docker/Kubernetes failure, retry/circuit breaker,
network outage, production performance or real cost measurement is claimed.
