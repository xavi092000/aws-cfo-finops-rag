# CFO FinOps V4 — phase 2: alerting

Phase 1 Windows baseline: 1/10/50/100-session bursts (synthetic 100 ms worker,
actual API and harness, ASGI transport). Five waves per configuration, 5/15/15/15
released answers, 0/35/235/485 expected backpressure responses and no unexpected
HTTP outcomes. Successful-answer p95: 104.05 / 312.562 / 374.43 / 409.176 ms.
The Windows report was written after a platform metadata compatibility fix.
These are not real provider latencies, sustained load, or production SLOs.

## Rules

| Alert | Threshold (initial demo setting) | Interpretation |
|---|---|---|
| FinOpsScrapeDown | target down 1 minute | Metrics scrape failure; not business readiness |
| FinOpsHarnessSaturated | >=90% occupied, capacity positive, 2 minutes | Admission slots persistently full |
| FinOpsBackpressureHigh | >20% overloaded over 5m, >=20 turns, 2m | Backpressure elevated, not necessarily failure |
| FinOpsHarnessErrors | >=3 harness errors in 5m, 2m | Unexpected harness errors, not provider-specific |
| FinOpsTimeouts | >=3 timeouts in 5m, 2m | Requests exceed time budget |
| FinOpsReleasedLatencyHigh | histogram-estimated p95 >15s, >=10 releases in 5m, 2m | Includes execution/queue time; only successful released turns |
| FinOpsValidationBlocksHigh | >25% blocked over 5m, >=20 turns, 2m | Investigate drift; blocks can be correct safety behavior |
| FinOpsObservedCostHigh | observed reported cost >1 USD over 1h, 5m | not an invoice or hard budget; missing usage not zero cost |

Thresholds are deliberately provisional. The ASGI benchmark is not used to
fabricate production SLOs. Rules aggregate per job/instance, preserving
instance-level visibility. No changes to frozen V3 or its gates. A missing
event counter can mean no events have occurred; no idle ratio alert.
A disabled harness may intentionally report capacity zero. No provider-specific
error or true dollar billing coverage is claimed.

## Integration

Add the rule file to the existing Prometheus config and mount it read-only in
the existing Compose service. The patch installer checks both exact anchors
and required files before making changes. No new dependencies/services.
Alert evaluation is visible on Prometheus /alerts, not sent to a pager.
Alertmanager/notification routing and escalation policy remain future work.

## Validation

Use existing Prometheus image (v2.55.1), never pull an image for this test:

```powershell
$rules = (Resolve-Path ".\deploy\observability").Path
docker run --rm --pull never --network none -v "${rules}:/rules:ro" -w /rules --entrypoint /bin/promtool prom/prometheus:v2.55.1 check rules alerts.yml
docker run --rm --pull never --network none -v "${rules}:/rules:ro" -w /rules --entrypoint /bin/promtool prom/prometheus:v2.55.1 test rules alerts.test.yml
```

The test file checks pending, firing and recovery for all eight rules plus
idle/disabled cases. Input time series are synthetic, not observed production
anomalies. Run promtool check config using a container mount matching the
Compose paths. No need to start the API or perform paid calls.
