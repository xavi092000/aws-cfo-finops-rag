# FinOps Agentic Platform — Demo (compatibility alias)

> **Canonical document:** [`PLATFORM_DEMO.md`](PLATFORM_DEMO.md).
> This file is a compatibility entry point; the canonical guide holds the full
> 5–8 minute walkthrough, commands and honest status.

What the demo covers:

- **Offline deterministic steps** (no paid API): unified CLI period preview and
  narration, operations catalogue, guided web UI on `/ui/` (served by
  `finops_web.server:app` and by the container default CMD), local CSV preview
  and analysis via `/ui-api/analysis`.
- **Live steps** (explicit opt-in, not executed in the 2026-12-29/30 validation
  pass): FastAPI sessions ending with live models, AWS/Athena/Power BI sync
  (`FINOPS_LIVE_SYNC=1` and same-origin/local only), Power BI mutations via CLI
  typed confirmation, local Windows Voice Agent V2.
- **Deployment evidence shown locally:** rebuilt `finops-api:local`
  (`sha256:dc839abda9dc...`), hardened container smoke checks, Compose
  Prometheus/Grafana with live data, test-only OTLP/HTTP trace reception,
  Helm 3.16.4 lint/template, and a local Docker Desktop Kubernetes smoke (pod
  Ready, health/UI/metrics endpoints `200`, no LLM call). See
  [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).
- **NOT TESTED:** production/staging Kubernetes or HPA scaling, remote GitHub
  Actions run (branch push does not trigger it), live full harness/LLM answer
  in the container, paid integrations, voice session.

See [`PLATFORM_DEMO.md`](PLATFORM_DEMO.md) for the script and
[`LIMITATIONS.md`](LIMITATIONS.md) for the evidence boundary.
