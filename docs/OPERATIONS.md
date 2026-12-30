# FinOps Agentic Platform — Operations (compatibility alias)

> **Canonical document:** [`PLATFORM_OPERATIONS.md`](PLATFORM_OPERATIONS.md).
> This file is a compatibility entry point; the canonical runbook holds health
> endpoints, metrics, logs, spans, Grafana panels, error contract and
> validation procedures.

Validated locally on 2026-12-29/30:

- **Health/metrics:** `/health/live` 200; `/metrics` 200 with
  `finops_http_requests_total`; `/health/ready` 503 `not_ready` when
  `FINOPS_HARNESS_MODE=disabled` (harness not configured/open), as designed.
- **Docker container:** default CMD `finops_web.server:app`, UID/GID 10001,
  read-only rootfs, cap drop ALL, no-new-privileges; `/ui/`, JS/CSS,
  `/ui-api/config`, `/ui-api/selection/validate`, `/ui-api/analysis` 200 with
  `FINOPS_LIVE_SYNC=0`; untrusted Host 400, untrusted Origin 403.
- **Prometheus/Grafana (Compose demo profile):** target
  `http://api:8000/metrics` `up` with no scrape error; Grafana datasource
  `finops-prometheus` health OK; `finops-overview` 9 panels; actual panel
  expressions queried through `/api/ds/query` returned data. Anonymous Viewer
  is demo-only; external Grafana reporting/update/plugin checks disabled.
- **OpenTelemetry:** test-only OTLP/HTTP protobuf receiver received
  `http.request` spans (service `finops-api`, request IDs, routes, status
  200). No production collector/Tempo/Jaeger is bundled.
- **Local Kubernetes smoke (Docker Desktop):** existing `finops-api:local`
  (no rebuild, `pullPolicy=Never`) reached pod `1/1 Running`, Ready, and `200`
  on `/health/live`, `/health/ready`, `/metrics`, `/ui/`, assets and
  `/ui-api/config` via loopback port-forward, using a pre-populated HF cache PVC
  and test-only Secret. HPA metrics were unavailable (`metrics-server` absent),
  no LLM/AWS/Power BI call was made, and test resources were removed.
- **NOT TESTED:** production/staging Kubernetes, HPA scaling, remote GitHub
  Actions CI (branch push does not trigger it), live full harness/LLM answer,
  paid AWS/Athena/Power BI/LLM calls, live voice.

See [`PLATFORM_OPERATIONS.md`](PLATFORM_OPERATIONS.md) for commands and
exact reproduction steps, and [`LIMITATIONS.md`](LIMITATIONS.md).
