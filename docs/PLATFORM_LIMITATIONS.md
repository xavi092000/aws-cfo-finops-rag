# FinOps Agentic Platform — Limitations, Evidence Boundaries and Next Steps

This page separates what was **built**, what was **actually executed and
verified locally**, and what remains **unverified or out of scope**. Do not
present anything in the last category as demonstrated.

## 1. Evidence status (2026-12-29 Montréal / 2026-12-30 UTC)

| Area | Status | Evidence |
|---|---|---|
| Unified CLI, selection, reporting, operations catalogue | PASS — tested offline | `operator_tests/test_unified_app.py` (28 tests), offline CLI runs for `preview`, `narration`, `voice` check, `ops list` |
| FastAPI adapter, sessions, routing, cancellation, concurrency, backpressure, timeouts, auth, structured errors | PASS — tested offline with injected fakes | `operator_tests/test_api.py` (13 tests), `test_observability.py` (8 tests) |
| Guided web UI (`finops_web.server:app`) | PASS — tests + real container | `test_finops_web.py` (8), `test_finops_web_completion.py` (2), `test_finops_web_live_sync.py` (19), `test_finops_web_guided.py` (29) = 58 tests; container `/ui/`, assets, `/ui-api/config`, `/ui-api/selection/validate`, `/ui-api/analysis` all 200 with `FINOPS_HARNESS_MODE=disabled`, `FINOPS_LIVE_SYNC=0` |
| Harness non-regression | PASS — tested offline | `operator_tests/test_finops_harness.py` (16 tests) |
| Existing Power BI / V3 operator / runtime contracts | PASS — non-regression tested offline | `test_powerbi_connector.py` (10), `test_finops_operator.py` (13), `test_runtime_contract.py` (18) |
| Prior voice suites (`test_finops_voice_v2.py` 14, `test_finops_voice.py` 18, `test_finops_spoken.py` 8) | PASS in earlier 2026-12-29 run; not rerun in this deployment pass | Recorded in `PROJECT_STATE.md`; no live audio session |
| Docker image build + hardened container smoke | PASS — executed locally | Rebuilt `finops-api:local` (`sha256:dc839abda9dc...`, cached pip layers, 2.3 s); default CMD `finops_web.server:app`; UID/GID 10001; read-only rootfs; cap drop ALL; no-new-privileges; `/health/live` 200, `/health/ready` 503 (harness disabled), `/metrics` 200, `/ui/` 200, JS/CSS 200, `/ui-api/config` 200; untrusted Host 400, untrusted Origin 403; `.env` absent; old image preserved as `finops-api:pre-ui-fix` |
| Docker Compose Prometheus/Grafana | PASS — executed locally (demo profile) | Offline env override, Compose v2.40.3; Prometheus target `api:8000/metrics` `up` with `finops_http_requests_total` series; Grafana 11.4.0 datasource `finops-prometheus` health OK, dashboard `finops-overview` 9 panels, actual panel expressions return data via `/api/ds/query`; external Grafana reporting/update/plugin checks disabled |
| OpenTelemetry OTLP export | PASS with test-only local receiver | Isolated Docker network + local OTLP/HTTP protobuf receiver received 4 `http.request` spans (`finops-api`, request IDs, routes, status 200) from container with `FINOPS_OTEL_ENABLED=true`; no production collector/Tempo/Jaeger bundled |
| Docker hardening / observability / Helm chart / CI static contracts | PASS — offline tests + Compose renders | `test_deployment.py` (11 tests); both Compose configs exit 0 |
| Helm `lint` / `template` | PASS — executed locally | Isolated Helm `v3.16.4+g7877b45` (official get.helm.sh zip, SHA-256 `9bb114c1...` matched): lint 1 chart/0 failed; template default + HPA override exit 0, PyYAML kinds ServiceAccount/ConfigMap/Deployment/Service/HorizontalPodAutoscaler; rendered `FINOPS_ALLOWED_HOSTS` and probe `Host: localhost` checked |
| Local Kubernetes deployment (Docker Desktop) | PASS - local readiness/HTTP smoke only | Existing `finops-api:local` (`sha256:dc839abda9dc...`, `image.pullPolicy=Never`) deployed from existing chart on `docker-desktop` (Kubernetes `v1.34.1`), release `finops-validate` / namespace `finops-k8s-validation`; pod `1/1 Running`, `Ready=True`, `restarts=0`; PVC `finops-validate-hf-cache` 2 GiB prefilled from host HF cache + test-only non-credential Secret; loopback port-forward returned 200 for `/health/live`, `/health/ready`, `/metrics`, `/ui/`, JS/CSS, `/ui-api/config`; `FINOPS_LIVE_SYNC=0`, OTel disabled, provider base URL on closed local port; resources removed after checks. See [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md) |
| Production Kubernetes deployment | **NOT TESTED** | No staging/production cluster, ingress/TLS, bearer auth, registry-pushed image or metrics-server was exercised |
| Remote GitHub Actions CI | **NOT TESTED remotely / NOT TRIGGERED by branch push** | Workflow inspected: `contents: read`, no secrets/LLM/AWS/Power BI/benchmark/deploy/registry push; push trigger only `main`/`master` (plus pull requests/manual dispatch), so a `finops-ai-operator` push does not trigger it; steps reproduced locally |
| Live full harness / real model answers / paid AWS-Athena-Power BI / live Power BI refresh | **NOT TESTED in this validation pass** | Container smoke used `FINOPS_HARNESS_MODE=disabled`, `FINOPS_LIVE_SYNC=0`; Kubernetes smoke performed readiness/HTTP checks only without an LLM call; API tests inject fakes; no paid API, AWS call or Power BI mutation |
| Live Voice Agent V2 session (Windows mic/speakers) | **NOT TESTED in this validation pass** | Prior readiness check only (`network_calls=0`); `piper_tts` not importable in the API container |

Offline validation run on 2026-12-29/30 with `.venv-finops` (Python 3.11.9,
offline env flags): **175 tests OK**, 0 failures - 8 CI-targeted suites (117
tests) + 4 guided web suites (58 tests). No full-repository test-suite claim
is made here. The local Kubernetes test and 14 portfolio captures are detailed
in [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md) and
[`screenshots/2026-12-30-portfolio/README.md`](screenshots/2026-12-30-portfolio/README.md).

### Local Kubernetes validation boundaries

- Only a local Docker Desktop cluster (`docker-desktop`, Kubernetes `v1.34.1`)
  was used; the test namespace, release, PVC and test Secret were deleted.
- Offline chart startup requires a pre-populated model-cache PVC because the
  image excludes model weights; the live harness also requires a non-empty
  `OPENAI_API_KEY` at client construction (a non-credential test placeholder
  was used, with the provider URL pointed at a closed local port).
- HPA metric collection was **not validated**: Docker Desktop has no
  `metrics-server`. The chart stayed at `minReplicas=1` / `maxReplicas=1`; no
  scaling or load test was run.
- No LLM, AWS/Athena, Power BI or live voice call was made from Kubernetes.
  Readiness `200` and endpoint HTTP `200` do not demonstrate a complete AI
  answer/workflow on Kubernetes.

## 2. Architectural limitations

### Sessions are process-local memory (not shared across replicas)

- `Harness` keeps sessions and bounded history in process memory.
- The container runs one uvicorn worker (`--workers 1`) because moving the
  in-process model and sessions to multiple workers would duplicate state.
- The Helm chart defaults `autoscaling.maxReplicas: 1`. An HPA
  (`autoscaling/v2`, CPU target) is installed so CPU-based scaling can be
  enabled when an external session store exists, but with `maxReplicas > 1`
  a `session_id` created on pod A is unknown on pod B, pod restarts/scale-in
  lose sessions, and `Service.sessionAffinity: ClientIP` is only a coarse
  hint (proxies may collapse client IPs). **Do not describe this deployment
  as multi-replica session-safe.**
- No Redis/DB session store, no distributed queue, no sticky-session
  guarantee beyond ClientIP.

### Observability boundaries

- `/metrics` has no authentication (scrape endpoint); restrict network access
  in shared environments.
- Prometheus is pull-only in the Compose demo; Grafana provisioning enables
  anonymous Viewer and no admin password for local demo only. The Compose
  profile disables Grafana analytics reporting, update checks and plugin
  preinstall/key retrieval (`GF_ANALYTICS_*`, `GF_PLUGINS_*`); this was checked
  in container logs but is not a substitute for production Grafana hardening.
- Traces are exported only when an OTLP endpoint is configured; otherwise
  spans remain in-process. No OTLP collector or Tempo/Jaeger is bundled or
  configured; the pass used a disposable test-only OTLP/HTTP receiver.
- Container smoke tests used `FINOPS_HARNESS_MODE=disabled`: the `/v1/sessions`
  surface returns `503` by design and `/health/ready` stays `503 not_ready`.
  The full live model harness inside the container was **NOT TESTED**; local
  CSV preview/analysis via `/ui-api/analysis` and `/v1/reporting/preview` worked
  without the harness.
- Token and cost panels populate only when the provider reports usage/cost.
  There is no local price table and no cost estimate.
- Logs are JSON on stdout (no log shipping/loki/retention stack). Log
  allowlist intentionally excludes questions/answers; if business audit
  logging is required it needs a separate privacy-reviewed design.
- There are no alert rules bundled (only the Grafana dashboard).

### Security and operations boundaries

- Authentication is `none` or a single static bearer token
  (`FINOPS_API_TOKEN`, constant-time comparison). No OIDC/JWT, RBAC, tenant
  isolation, per-user rate limiting or key rotation.
- No mTLS, WAF, ingress/TLS manifests, NetworkPolicy or PodDisruptionBudget in
  the chart (ingress/NetworkPolicy must be supplied by the platform team).
- Secrets are read from env or `secretKeyRef`; the chart does not manage
  Secret creation and never stores credentials in values/ConfigMap.
- Mutative Power BI operations (`refresh_powerbi`, `update_powerbi_views`) are
  exposed only through the CLI, not HTTP, require `--live` plus exact typed
  confirmation token, and are tested only with mocks. No real refresh was
  executed. A confirmation token is an intentional gate, not a substitute
  for authorization.
- The container needs a pre-populated model cache for fully offline live
  inference; otherwise it cannot download models under `HF_HUB_OFFLINE=1`.
  Local smoke ran with the harness disabled and did not exercise model loading.
- The image installs CPU-only PyTorch wheels; GPU inference is not configured.
- `finops_web.server:app` enforces `TrustedHostMiddleware`: defaults are
  `127.0.0.1, localhost, api, finops-api, *.svc.cluster.local`, overridable via
  `FINOPS_ALLOWED_HOSTS` (Helm ConfigMap sets the release fullname too). Any
  custom external hostname/ingress host must be added explicitly or requests
  return `400`. Cross-origin `/ui-api/*` calls return `403`.
- A pre-existing `finops-api:local` image built before this pass is flawed for
  UI use (default CMD `finops_app.api:app`, `/ui/` 404) and for Compose
  scraping when using `finops_web.server:app` with internal Host headers; it was
  preserved only for rollback as `finops-api:pre-ui-fix`. Rebuild/retag from
  the corrected source before reuse.

### Voice

- Voice Agent V2 (VAD, Groq STT, Piper TTS) remains a **local Windows
  client** requiring local microphone/speakers, a configured Groq key, local
  Piper model and optional OpenAI key for the live harness.
- The API container never accesses audio devices and does not stream audio.
- The voice readiness check validates flags only; live audio quality/latency
  was not part of this extension's validation.

### Frozen engine and datasets

- The evaluated V3 engine, router and frozen datasets were not modified and
  no GEO benchmark was rerun. The platform only wraps existing contracts.
- Composite monthly selections (`AB`, `BC`, `ABC`) remain valid for legacy
  reporting/selection but are translated to week ranges for the V3 engine
  (`AB` → weeks 1–8, `BC` → 5–12, `ABC` → 1–12) because the V3
  `Period.monthly_block` contract accepts only `A`, `B` or `C`.
- Development environment note: installing OpenTelemetry downgraded
  `protobuf` from 7.37.1 to 5.29.6 in `.venv-finops`; targeted suites pass.
  Re-validate any legacy module that depended on protobuf 7 before a broader
  live run.

## 3. Held-out results — descriptive only

The following figures come from the prior frozen-engine evaluation and are
recorded **descriptively**:

- Released answers: **39/40**
- Routes correct: **32/32**
- Financial values correct: **67/67**
- Documentary passages covered: **45/54**
- Dangerous-answer safety failures: **0**

Independent semantic evaluation is **pending**. These counts are not a
semantic pass rate and must not be presented as an overall semantic success
rate. No held-out data was used for tuning in this extension.

## 4. What is needed before a real deployment

1. Build and push the image from a reviewed source tree/CI runner, then re-run
   the container smoke test (UID 10001, `/health/live`, `/metrics`, `/ui/`)
   before any shared deployment. The publication branch does not publish an
   image.
2. Run the GitHub Actions workflow remotely at least once (a branch push to
   `finops-ai-operator` does not trigger it; use a pull request or manual
   dispatch); consider adding `/ui/` and `/ui-api/config` checks to the smoke
   job.
3. Deploy the chart to a staging cluster with a registry, namespace, real
   Secret and model cache PVC or allowed model download policy; verify probes,
   Service, `/ui/`, `/ui-api/*`, `/metrics`, HPA behavior with `metrics-server`
   installed, and ConfigMap `FINOPS_ALLOWED_HOSTS` with real Ingress hostnames.
   Only the local Docker Desktop readiness/HTTP smoke was exercised.
4. Configure `FINOPS_AUTH_MODE=bearer` with a strong token, TLS ingress,
   NetworkPolicy restricting `/metrics`, and a real OTLP collector/Prometheus
   scrape configuration; secure Grafana before any shared environment.
5. Decide the scaling/session policy: keep `maxReplicas=1`, or implement a
   shared session store (Redis/DB) before raising replicas.
6. Execute a small, explicitly authorized live pilot (full harness inside
   Docker, real model provider, and optionally Power BI/voice) to validate
   end-to-end latency, token/cost reporting and real answers; do not use
   held-out data for tuning.
7. Add production hardening not in scope here: OIDC/RBAC, alert rules,
   retention/backups, secret rotation, PDB, HPA behavior tuning, container
   image scanning/signing and SBOM.
