# FinOps Agentic Platform — Installation and Launch Guide

This guide covers local Windows/PowerShell use, the HTTP API, the guided web UI,
Docker Compose, the observability stack and the Helm chart. Commands assume the
repository root `C:\Users\felix\aws-cfo-finops-rag\aws-cfo-finops-rag-original`
and the existing virtual environment `..\.venv-finops\Scripts\python.exe`
(Python 3.11.9). Adjust paths if your environment differs.

Validated locally on 2026-12-29 (Montréal) / 2026-12-30 UTC: Docker image and
hardened container smoke, Compose Prometheus/Grafana data flow, local OTLP/HTTP
receiver test, Helm 3.16.4 lint/template, 175 offline tests, and a local Docker
Desktop Kubernetes readiness/HTTP smoke. Production Kubernetes, HPA scaling
(`metrics-server` absent), real LLM answers inside Kubernetes and remote GitHub
Actions execution were **NOT TESTED**; see [`PLATFORM_LIMITATIONS.md`](PLATFORM_LIMITATIONS.md)
and [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).

> Never commit `.env` or real credentials. `.env.example` lists variable names
> only. No step below provisions AWS resources or authorizes a Power BI
> mutation.

## 1. Local Python environment

```powershell
$py = "..\.venv-finops\Scripts\python.exe"
# Existing environment (or create one):
# python -m venv ..\.venv-finops
# & $py -m pip install -r requirements.txt

# Lightweight API/observability dependencies for a CPU-only setup:
& $py -m pip install -r requirements-api.txt
```

`requirements.txt` remains the full legacy/local dependency set (including
local voice libraries). `requirements-api.txt` is the API/container set and
excludes local audio packages (`piper-tts`, `sounddevice`).
`requirements-ci.txt` is the lightweight set used by offline CI tests.

Prepare non-secret configuration (optional locally):

```powershell
Copy-Item .env.example .env
# Edit .env locally. Do not commit it. The CLI and live harness read .env;
# the API reads FINOPS_* variables from the process/container environment.
```

## 2. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `FINOPS_ROOT` | repo root / `/app` in image | Root containing `data/`, `models/`, outputs |
| `FINOPS_AUTH_MODE` | `none` | `none` or `bearer` |
| `FINOPS_API_TOKEN` | empty | Required when `FINOPS_AUTH_MODE=bearer` (secret) |
| `FINOPS_HARNESS_MODE` | `live` | `live` starts the V3 harness; `disabled` makes readiness report not-ready and question endpoints return 503 |
| `FINOPS_MAX_PENDING` | `2` | Global in-flight question limit (0 = unbounded) |
| `FINOPS_TIMEOUT_SECONDS` | `45` | Per-question timeout |
| `FINOPS_MAX_SESSIONS` | `32` | In-memory session capacity |
| `FINOPS_HISTORY_LIMIT` | `8` | Bounded conversational history per session |
| `FINOPS_METRICS_ENABLED` | `true` | Enables `/metrics` (Prometheus) |
| `FINOPS_OTEL_ENABLED` | `true` | Enables OpenTelemetry spans |
| `FINOPS_LOG_LEVEL` | `INFO` | JSON log level (`configure_logging`) |
| `FINOPS_ALLOWED_HOSTS` | empty → `127.0.0.1,localhost,api,finops-api,*.svc.cluster.local` | Comma-separated TrustedHost allowlist for `finops_web.server:app`; Helm renders the release fullname too |
| `FINOPS_LIVE_SYNC` | empty/`0` (disabled) | Guided UI live Athena/Power BI sync; requires `1`, local same-origin client and explicit confirmation. Keep disabled for offline/validation work |
| `OTEL_SERVICE_NAME` | `finops-api` | Service name for spans |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | empty | Optional OTLP HTTP endpoint; spans are kept in-process when empty |
| `OPENAI_API_KEY` | empty | Secret used only by the live harness when answering |
| `POWERBI_*`, `TENANT_ID`, `CLIENT_ID`, `CLIENT_SECRET`, `WORKSPACE_ID`, `DATASET_ID` | empty | Existing Power BI connector settings (see `.env.example`) |
| `HF_HOME`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | image: `/cache/huggingface`, `1`, `1` | Model cache and offline mode |

## 3. Offline CLI (no network, no paid API)

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"; $env:PYTHONDONTWRITEBYTECODE = "1"
$py = "..\.venv-finops\Scripts\python.exe"

# Preserved legacy commands
& $py -m finops_app check
& $py -m finops_app report
& $py -m finops_app history --live
& $py -m finops_app ask --live --question "..." --selection-json '...'

# Unified platform commands
& $py -m finops_app preview --mode weeks --weeks 3 4
& $py -m finops_app narration --mode weeks --weeks 3 4
& $py -m finops_app ops list
& $py -m finops_app ops powerbi-check
& $py -m finops_app ops refresh --live          # returns confirmation_required (exit 2), no call
& $py -m finops_app voice                        # local readiness check, network_calls=0
```

Note on PowerShell: JSON passed to `--selection-json` is easiest via flags
(`--mode weeks --weeks 3 4`) because PowerShell strips quotes from native
arguments. In cmd/bash, JSON quoting works directly.

Interactive chat (requires `--live`, which may call the configured LLM):

```powershell
& $py -m finops_app chat --live --mode weeks --weeks 3 4
```

Mutative operations are **real external actions**. Only with explicit
authorization and after reviewing the operation:

```powershell
# Do not run unless a Power BI refresh is actually intended:
# & $py -m finops_app ops refresh --live --confirm CONFIRM_REFRESH_POWERBI
# & $py -m finops_app ops update-views --live --confirm CONFIRM_UPDATE_POWERBI_VIEWS --mode weeks --weeks 3 4
```

## 4. Launch the API and guided web UI locally

API-only (no `/ui/`):

```powershell
# Optional bearer auth:
# $env:FINOPS_AUTH_MODE = "bearer"; $env:FINOPS_API_TOKEN = "<local token>"
# Optional disable live harness for an offline smoke test:
# $env:FINOPS_HARNESS_MODE = "disabled"
# $env:FINOPS_LIVE_SYNC = "0"

& $py -m uvicorn finops_app.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

API + guided UI (the container default CMD):

```powershell
& $py -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log
# Open http://127.0.0.1:8000/ui/
```

Checks:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready
(Invoke-WebRequest http://127.0.0.1:8000/metrics).Content -split "`n" | Select-String finops_
(Invoke-WebRequest http://127.0.0.1:8000/ui/).StatusCode        # 200 with finops_web.server:app
Invoke-RestMethod http://127.0.0.1:8000/ui-api/config
```

`finops_web.server:app` rejects non-allowed `Host` headers (`400`) and non-local
browser origins on `/ui-api/*` (`403`). Internal Compose/Kubernetes names are
allowed by default; override with `FINOPS_ALLOWED_HOSTS` if needed.

API docs are at `http://127.0.0.1:8000/docs`. Endpoints:

| Method | Path | Notes |
|---|---|---|
| GET | `/health/live` | Liveness, no auth |
| GET | `/health/ready` | Readiness (harness open, operations configured, data present) |
| GET | `/metrics` | Prometheus text, no auth, only when `FINOPS_METRICS_ENABLED=true` |
| POST | `/v1/sessions` | Create session from selection (`201`) |
| GET | `/v1/sessions/{id}` | Selection + bounded history |
| PATCH | `/v1/sessions/{id}/selection` | Change period of an idle session |
| DELETE | `/v1/sessions/{id}` | Close session |
| GET | `/v1/sessions/{id}/history` | Bounded history |
| POST | `/v1/sessions/{id}/cancel` | Cancel active request |
| POST | `/v1/sessions/{id}/questions` | Auto-routed question |
| POST | `/v1/sessions/{id}/questions/analytical` | Analytical route |
| POST | `/v1/sessions/{id}/questions/documentary` | Documentary route |
| POST | `/v1/sessions/{id}/questions/hybrid` | Hybrid route |
| POST | `/v1/reporting/preview` | Local CSV preview for a selection |
| POST | `/v1/reporting/narration` | Local Graph Narration for a selection |

## 5. Docker and Docker Compose

Prerequisites: Docker Desktop/Engine with Compose v2. The image is non-root
(UID/GID 10001), uses CPU-only PyTorch wheels, excludes `.env*`, models,
outputs and tests via `.dockerignore`, has a `HEALTHCHECK` on `/health/live`,
and defaults to `uvicorn finops_web.server:app` so both API and guided UI
(`/ui/`, `/ui-api/*`) are served.

Validated locally with Docker CLI/server 29.1.3 and Compose v2.40.3:

```powershell
# Both compose configurations render:
docker compose config > $null
docker compose --profile observability config > $null

# Build/retag from source (cached pip layers on rebuild):
docker build -t finops-api:local .

# Offline smoke: never read/print secrets; disable harness/live sync for the test.
$env:FINOPS_HARNESS_MODE = "disabled"
$env:FINOPS_AUTH_MODE = "none"
$env:FINOPS_LIVE_SYNC = "0"
$env:FINOPS_METRICS_ENABLED = "true"
$env:FINOPS_OTEL_ENABLED = "false"
docker compose up -d --no-build api
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health/live
(Invoke-WebRequest http://127.0.0.1:8000/metrics).Content | Select-String finops_http_requests_total
(Invoke-WebRequest http://127.0.0.1:8000/ui/).StatusCode        # 200
Invoke-RestMethod http://127.0.0.1:8000/ui-api/config
# With harness disabled: /health/ready is 503 not_ready and /v1/sessions is 503.
docker compose --profile observability up -d
# Prometheus: http://127.0.0.1:9090  (scrapes api:8000/metrics every 15 s)
# Grafana:    http://127.0.0.1:3000  (anonymous Viewer, dashboard "FinOps Agentic Platform — Overview")
docker compose --profile observability down
```

If an existing local `.env` is present, the explicit process variables above
override the smoke-test values for the `api` service. For a normal live run,
unset them and configure the required secrets/model cache only under explicit
authorization. Container smoke tests do **not** execute the live full harness
or any paid AWS/Athena/Power BI/LLM call.

- Secrets come from a local `.env` (optional, `required: false`) at runtime,
  never baked into the image; `/app/.env` was confirmed absent.
- Volumes: named `finops-hf-cache` → `/cache/huggingface`, `finops-outputs` →
  `/app/outputs`, `./models:/app/models:ro`, `./data:/app/data:ro`.
- No audio device or `/dev/snd` is passed to the container. Voice remains a
  local Windows client; `piper_tts` and Piper weights are not in the API image
  (host `models/` can be mounted read-only, but TTS synthesis requires the
  local client/package setup).
- `FINOPS_HARNESS_MODE=disabled` makes `/health/ready` report `503 not_ready`,
  `/v1/sessions` return `503 service_unavailable`, while `/ui/` local CSV
  preview/analysis (`/ui-api/analysis`, `/v1/reporting/preview`) and `/metrics`
  remain available.
- For offline live inference, pre-populate `./models` (or a model cache volume)
  with the required Hugging Face snapshots; `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` are set in the image. A complete live full-harness
  turn inside Compose was **NOT TESTED**; the local Kubernetes smoke started
  the harness with an offline cache and a closed provider port, without any
  LLM call.
- The local Compose Grafana profile disables anonymous external analytics,
  update checks and plugin preinstall/public-key retrieval; anonymous Viewer
  remains demo-only. See [PLATFORM_OPERATIONS.md](PLATFORM_OPERATIONS.md) for
  metrics, logs, traces and runbook.

## 6. Kubernetes / Helm

Prerequisites: Kubernetes cluster, `kubectl`, Helm 3. Chart path:
`deploy/helm/finops-api/`.

```powershell
helm lint deploy/helm/finops-api
helm template finops deploy/helm/finops-api
helm template finops deploy/helm/finops-api --set autoscaling.maxReplicas=4

kubectl create namespace finops
kubectl -n finops create secret generic finops-api-secrets `
  --from-literal=FINOPS_API_TOKEN='<token>' `
  --from-literal=OPENAI_API_KEY='<key>'
helm upgrade --install finops-api deploy/helm/finops-api `
  --namespace finops `
  --set image.repository=<registry>/finops-api `
  --set image.tag=<tag>
kubectl -n finops get pods,svc,hpa
kubectl -n finops port-forward svc/finops-api 8000:8000
```

The chart deploys a non-root pod with read-only root filesystem, dropped
capabilities, startup/liveness/readiness probes (sending `Host: localhost`),
resource requests/limits, ConfigMap, optional Secret keys, `emptyDir` or
existing PVCs for model cache and outputs. The ConfigMap also sets
`FINOPS_ALLOWED_HOSTS` (default `127.0.0.1,localhost,<release-fullname>,*.svc.cluster.local`)
so the combined web/API server accepts in-cluster Service DNS names without
weakening the untrusted-Host `400` guard. `values.yaml` defaults
`autoscaling.maxReplicas` to **1** because sessions are in-process memory and
are not shared across replicas; `ClientIP` session affinity is a coarse hint
only. See the chart `README.md` and
[PLATFORM_LIMITATIONS.md](PLATFORM_LIMITATIONS.md).

**Helm local validation executed (2026-12-29/30)** with an isolated official
`helm-v3.16.4` download (SHA-256 verified against `get.helm.sh`):

```powershell
$helm = "$env:TEMP\opencode\helm-v3.16.4\windows-amd64\helm.exe"
& $helm version --short            # v3.16.4+g7877b45
& $helm lint deploy/helm/finops-api
& $helm template finops deploy/helm/finops-api
& $helm template finops deploy/helm/finops-api `
  --set autoscaling.enabled=true --set autoscaling.maxReplicas=4 `
  --set service.sessionAffinity=ClientIP
```

Results: lint `1 chart(s) linted, 0 chart(s) failed`; both renders exit 0;
PyYAML asserted `ServiceAccount`, `ConfigMap`, `Deployment`, `Service` and
`HorizontalPodAutoscaler`. Rendered `FINOPS_ALLOWED_HOSTS` and probe headers
were inspected.

**Local Kubernetes runtime smoke (2026-12-30 UTC):** validated on the local
Docker Desktop cluster (`docker-desktop`, Kubernetes `v1.34.1`) using the
existing chart and existing image `finops-api:local` (`image.pullPolicy=Never`,
digest `sha256:dc839abda9dc...`), release `finops-validate` in a dedicated test
namespace. Startup required a 2 GiB model-cache PVC prefilled from the host
Hugging Face cache (`persistence.modelCache.existingClaim`) and a test-only
non-credential Secret; `FINOPS_HARNESS_MODE=live`, `FINOPS_AUTH_MODE=none`,
`FINOPS_LIVE_SYNC=0`, `FINOPS_OTEL_ENABLED=false`, `FINOPS_METRICS_ENABLED=true`
and `OPENAI_BASE_URL=http://127.0.0.1:9/v1` (closed local port). The pod was
`1/1 Running`, Ready with 0 restarts. A loopback port-forward
(`127.0.0.1:18000 -> 8000`) returned `200` for `/health/live`, `/health/ready`,
`/metrics`, `/ui/`, JS/CSS assets and `/ui-api/config`. The HPA could not read
CPU metrics because Docker Desktop has no `metrics-server`; the single replica
was kept. No LLM, AWS/Athena or Power BI call was made. Test resources were
removed after checks. See [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).

Production/staging Kubernetes deployment remains **NOT TESTED** and requires a
registry image, real Secret, ingress/TLS/auth hardening, model cache PVC (or an
allowed download policy), a cluster with `metrics-server` for HPA validation,
and real Ingress hostnames.

## 7. Validation commands

Executed locally on 2026-12-29/30 with `.venv-finops` (Python 3.11.9) and
offline flags; **175 tests OK** across 12 suites (117 CI-targeted + 58 web):

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
$py = "..\.venv-finops\Scripts\python.exe"

# 8 suites mirrored by CI (117 tests)
foreach ($t in @("test_unified_app.py", "test_finops_harness.py",
                 "test_api.py", "test_observability.py",
                 "test_deployment.py", "test_powerbi_connector.py",
                 "test_finops_operator.py", "test_runtime_contract.py")) {
    & $py -m unittest discover -s operator_tests -p $t
}

# Guided web suites (58 tests)
foreach ($t in @("test_finops_web.py", "test_finops_web_completion.py",
                 "test_finops_web_live_sync.py", "test_finops_web_guided.py")) {
    & $py -m unittest discover -s operator_tests -p $t
}
```

Local container/CI-equivalent checks executed:

```powershell
docker compose config > $null
docker compose --profile observability config > $null
docker run --rm finops-api:local id -u        # 10001
# Disabled-harness smoke (default CMD now serves API + /ui/):
#   /health/live 200, /metrics contains finops_http_requests_total, /ui/ 200
```

Full CI (`.github/workflows/finops-platform.yml`) runs the offline suites
with `requirements-ci.txt`, builds the Docker image, checks UID 10001, starts
a `FINOPS_HARNESS_MODE=disabled` container, curls `/health/live` and
`/metrics`, and runs `helm lint` / `helm template` with YAML assertions. The
workflow was **not triggered remotely** in this validation pass; its checks
were reproduced locally. Note: workflow smoke currently checks `/health/live`
and `/metrics` but not `/ui/`; `/ui/` was verified locally.
