# FinOps Agentic Platform — Installation (compatibility alias)

> **Canonical document:** [`PLATFORM_INSTALLATION.md`](PLATFORM_INSTALLATION.md).
> This file is a compatibility entry point; the canonical guide holds the full
> commands, environment variables and validation details.

Quick pointers:

- **Local Python / CLI / API / guided UI:** see sections 1–4 of
  [`PLATFORM_INSTALLATION.md`](PLATFORM_INSTALLATION.md). The container default
  CMD and the combined server is `finops_web.server:app` (serves `/ui/`,
  `/ui-api/*` and the API); `finops_app.api:app` is API-only.
- **Docker Compose (API + observability profile):** section 5. Offline smoke
  tests use `FINOPS_HARNESS_MODE=disabled`, `FINOPS_AUTH_MODE=none`,
  `FINOPS_LIVE_SYNC=0`; never commit or print a real `.env`.
- **Helm / Kubernetes:** section 6. Helm 3.16.4 `lint` and `template` were
  executed locally, followed by a local Docker Desktop Kubernetes readiness/HTTP
  smoke (pod Ready, endpoints `200` with a pre-populated HF cache PVC and a
  test-only Secret). Production/staging Kubernetes and HPA scaling remain
  **NOT TESTED**; see [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).
- **Validation commands:** section 7. 175 offline tests passed locally on
  2026-12-29/30; remote GitHub Actions CI was not triggered by this branch
  (the workflow runs on `main`/`master` pushes, PRs or manual dispatch).

See also [`PLATFORM_LIMITATIONS.md`](PLATFORM_LIMITATIONS.md) and
[`OPERATIONS.md`](OPERATIONS.md).
