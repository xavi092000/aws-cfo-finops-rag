# FinOps V4 — Phase 1: offline capacity baseline

This additive experiment does not change the frozen V3 engine, release gates,
datasets, existing workflows, or deployment configuration.

## Protocol

- Actual FastAPI application, UnifiedFinOpsApp and single-worker Harness.
- HTTPX in-process ASGI transport; no TCP socket or external service.
- Synthetic worker with fixed 100 ms service time and a clearly marked fake answer.
- First probe: 100 simultaneous session creation requests with the default 32-session cap.
- Second probe: separate question tests with the session cap explicitly raised to 128
  to isolate contention on the default three admission slots (one worker + two pending).
- Five synchronized bursts each at 1, 10, 50 and 100 distinct sessions; one
  warmup turn excluded. Requests are not retried. No queue backlog is carried
  between bursts. Measure accepted/released throughput and refusal throughput
  separately; fast 429s must not improve the released-answer latency percentiles.
- Check worker concurrency never exceeds one, sampled occupied slots never exceed
  capacity, rejected requests do not execute, and all created sessions are cleaned up.
- Runtime safety: simulated application, empty Power BI connector configuration,
  tracing off, Python audit hook blocks outbound socket connect/DNS and process
  launches; no live model, cloud query, dataset refresh or benchmark dataset access.
- Optional local Prometheus instrumentation: use `--metrics` if installed.
  The hosted baseline used metrics disabled because prometheus_client was unavailable.

## Run from the existing repository

```powershell
& $py -m unittest discover -s operator_tests -p "test_finops_load_baseline.py" -v
& $py -m evaluations.finops_load_baseline --output outputs/finops_load_baseline/v4-asgi.json
```

Run `--metrics` independently to measure configuration-specific overhead, not as
an interchangeable result. The report includes configuration and actual
outcomes, latency percentiles, request rate, goodput and safety checks.

## Initial observations (assistant-hosted snapshot, not Windows)

The API and Harness files were checked against the published main branch.
Four new unit tests passed. In a separate metrics-disabled experimental run,
the 100-session probe accepted 32 and refused 68. The question bursts yielded:

| Users | Requests | Released | Backpressure | Other errors | Released p95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 0 | 0 | 110.12 |
| 10 | 50 | 15 | 35 | 0 | 358.366 |
| 50 | 250 | 15 | 235 | 0 | 468.507 |
| 100 | 500 | 15 | 485 | 0 | 622.622 |

These are burst-level, fixed-service-time, in-process observations. They are
not production throughput, sustained load, network, GPU or provider performance.
Only five or fifteen successful samples per cell: p95/p99 are coarse descriptive
statistics. The guarded backpressure design worked; it does not support a
claim of serving 100 simultaneous successful inference requests. Operating
system, Python, dependency versions, metrics and client scheduling can change
timings. Repeat on the actual Windows environment before comparing configs.

## Next decision

Preserve the frozen engine; use observed saturation as a baseline, then add
alert rules and test them. Do not increase pending slots blindly: larger queues
trade rejection rate for queue latency. Redis/session persistence and multi-replica
performance need separate experiments and explicit safety invariants.
