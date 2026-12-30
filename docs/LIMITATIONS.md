# FinOps Agentic Platform — Limitations (compatibility alias)

> **Canonical document:** [`PLATFORM_LIMITATIONS.md`](PLATFORM_LIMITATIONS.md).
> This file is a compatibility entry point; the canonical page holds the full
> built-vs-tested matrix, architectural/security boundaries and pre-deployment
> checklist.

Summary of the 2026-12-29/30 evidence boundary:

- **Executed locally:** 175 offline tests (12 suites); rebuilt
  `finops-api:local` (`sha256:dc839abda9dc...`, cached pip layers) and hardened
  default-container smoke (API + `/ui/` + assets + `/ui-api/*`, UID 10001,
  read-only rootfs); Compose Prometheus scrape + Grafana datasource/dashboard
  panel query with live data; test-only OTLP/HTTP trace reception; Helm 3.16.4
  `lint` + `template` (default and HPA); local reproduction of CI steps; local
  Docker Desktop Kubernetes smoke (pod Ready, HTTP `200` for health/metrics/UI,
  no LLM call, single replica). See
  [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).
- **NOT TESTED:** production/staging Kubernetes deployment, HPA scaling
  (`metrics-server` absent), remote GitHub Actions workflow run, live full
  harness/LLM answer in the container or Kubernetes, paid AWS/Athena/Power
  BI/LLM calls, live voice session, held-out benchmark rerun.
- **Known constraints:** sessions are process-local (chart defaults
  `maxReplicas: 1`); `/metrics` has no auth; Grafana anonymous Viewer is
  demo-only; `TrustedHostMiddleware` requires explicit `FINOPS_ALLOWED_HOSTS`
  for new hostnames; container offline live use needs a pre-populated model
  cache; no production collector, alert rules or TLS/NetworkPolicy manifests.
- **Held-out figures are descriptive only** (39/40 answers, 32/32 routes,
  67/67 values, 45/54 passages, 0 dangerous answers); not a semantic success
  rate.

See [`PLATFORM_LIMITATIONS.md`](PLATFORM_LIMITATIONS.md) and
[`OPERATIONS.md`](OPERATIONS.md).
