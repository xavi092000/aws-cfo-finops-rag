# FinOps Agentic Platform — Demo Guide

A 5–8 minute walkthrough suitable for a portfolio review or technical
interview. It separates **offline deterministic steps** (always available, no
paid API) from **live steps** (require the local model cache, provider key and
explicit opt-in).

## Demo narrative (30 seconds)

> "CFO FinOps started as an interactive analytics + RAG assistant. I extended
> it into an agentic platform without rewriting the evaluated V3 engine:
> one selection contract, one harness for bounded execution, one unified CLI,
> a thin FastAPI service, local voice, typed confirmation for mutations,
> OpenTelemetry/Prometheus/Grafana observability, Docker Compose, a hardened
> Helm chart and GitHub Actions CI."

## Step 1 — Offline period analysis and operations catalogue

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
$py = "..\.venv-finops\Scripts\python.exe"

& $py -m finops_app preview --mode weeks --weeks 3 4
& $py -m finops_app narration --mode weeks --weeks 3 4
& $py -m finops_app ops list
```

Talking points:

- `preview` computes period totals locally from CSV data (Weeks 3–4 example:
  products actual `16514.53` USD, allocated budget `15255.25` USD, variance
  `1259.2` USD; internal actual `809.47` USD).
- `narration` produces the dashboard narration locally; no network.
- `ops list` clearly separates read-only operations from mutative ones
  (`refresh_powerbi`, `update_powerbi_views`) and publishes their exact
  confirmation tokens.

Show that a mutation is refused before any backend call:

```powershell
& $py -m finops_app ops refresh --live
# {"status": "confirmation_required", "operation": "refresh_powerbi", "expected_token": "CONFIRM_REFRESH_POWERBI"}
```

## Step 2 — Local voice readiness (client-side)

```powershell
& $py -m finops_app voice
```

Shows configuration flags (`groq_key_configured`, `openai_key_configured`,
`sounddevice_installed`, `piper_installed`, `voice_model_present`, `voice_config_present`,
`network_calls: 0`). Voice remains a **local Windows client** (microphone and
speakers local; VAD + Groq STT + Piper TTS); the API container never touches
audio devices. Live voice (only if configured and authorized):

```powershell
# Uses local microphone/speakers and may call configured external services:
# & $py -m finops_app voice --live --mode weeks --weeks 3 4 --language en --max-turns 3
```

## Step 3 — HTTP API walkthrough (live harness) and guided UI

For the guided web UI, launch the combined server (`finops_web.server:app`,
also the container default CMD) and open `http://127.0.0.1:8000/ui/`:

```powershell
& $py -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log
```

The offline validation pass exercised `/ui/` and `/ui-api/*` only with
`FINOPS_HARNESS_MODE=disabled` and `FINOPS_LIVE_SYNC=0` (local CSV preview and
static assets worked; `/health/ready` and `/v1/sessions` returned `503`; no
paid/live calls). The live-harness steps below require model access and explicit
authorization.

Terminal A:

```powershell
$env:FINOPS_AUTH_MODE = "none"   # or "bearer" with $env:FINOPS_API_TOKEN = "<token>"
$py = "..\.venv-finops\Scripts\python.exe"
& $py -m uvicorn finops_app.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Terminal B:

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health/live"
Invoke-RestMethod "$base/health/ready"

$headers = @{}
# With bearer auth uncomment:
# $headers["Authorization"] = "Bearer <token>"
# $headers["X-Request-ID"] = "demo-req-001"

$session = Invoke-RestMethod -Method Post -Uri "$base/v1/sessions" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ mode = "weeks"; weeks = @(3, 4) } | ConvertTo-Json)
$sid = $session.session_id
$session | ConvertTo-Json -Depth 5

$answer = Invoke-RestMethod -Method Post -Uri "$base/v1/sessions/$sid/questions" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ question = "Which products drove cost variance in the selected period?" } | ConvertTo-Json)
$answer | ConvertTo-Json -Depth 6

# Follow-up uses the session's bounded in-memory history (followup=true default):
$follow = Invoke-RestMethod -Method Post -Uri "$base/v1/sessions/$sid/questions" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ question = "What about the top AWS service for this period?" } | ConvertTo-Json)
$follow | ConvertTo-Json -Depth 6

# Explicit documentary route:
$doc = Invoke-RestMethod -Method Post -Uri "$base/v1/sessions/$sid/questions/documentary" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ question = "What is the policy for temporary unallocated costs?" } | ConvertTo-Json)
$doc | ConvertTo-Json -Depth 6

# Offline reporting endpoints (do not need the LLM):
Invoke-RestMethod -Method Post -Uri "$base/v1/reporting/preview" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ mode = "weeks"; weeks = @(3, 4) } | ConvertTo-Json)
Invoke-RestMethod -Method Post -Uri "$base/v1/reporting/narration" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ mode = "weeks"; weeks = @(3, 4) } | ConvertTo-Json)

# History, selection change, cancel, close:
Invoke-RestMethod "$base/v1/sessions/$sid/history" -Headers $headers
Invoke-RestMethod -Method Patch -Uri "$base/v1/sessions/$sid/selection" `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ mode = "months"; monthly_block = "AB" } | ConvertTo-Json)
Invoke-RestMethod -Method Post -Uri "$base/v1/sessions/$sid/cancel" -Headers $headers
Invoke-RestMethod -Method Delete -Uri "$base/v1/sessions/$sid" -Headers $headers
```

Talking points to demonstrate:

- Responses include `endpoint_route`, `session_id`, `status`, `behavior` and
  public answer fields; raw traces are never returned.
- Structured errors: ask a malformed question/selection (`422`), reuse an
  unknown session (`404`), send two concurrent requests to one session
  (`409 session_busy`), exceed `FINOPS_MAX_PENDING` (`429 backpressure`), or
  force a short `FINOPS_TIMEOUT_SECONDS` (`504 timeout`). Query-validation
  gate failures return `422 answer_blocked` with a sanitized message.
- Every response carries `X-Request-ID` and `X-Correlation-ID`.
- `FINOPS_HARNESS_MODE=disabled` is only for a health/metrics smoke test:
  `/health/ready` returns `503 not_ready` and question endpoints return `503`.

## Step 4 — Observability

```powershell
(Invoke-WebRequest "$base/metrics").Content -split "`n" |
  Select-String "finops_(http_requests_total|ask_total|validation_gate_blocked_total|stage_latency_seconds_count|harness_saturation_ratio|llm_tokens_total)"
```

With Docker Compose observability profile (validated locally 2026-12-29/30):

```powershell
docker compose --profile observability up -d
# Grafana: http://127.0.0.1:3000  -> dashboard "FinOps Agentic Platform — Overview"
# Prometheus: http://127.0.0.1:9090
```

Locally observed with offline env (`FINOPS_HARNESS_MODE=disabled`,
`FINOPS_LIVE_SYNC=0`, `FINOPS_AUTH_MODE=none`, host ports 8000/9090/3000):
Prometheus target `http://api:8000/metrics` was `up` with no scrape error and
returned `finops_http_requests_total` series for `/health/live`,
`/ui-api/config`, `/ui-api/selection/validate` and `/ui-api/analysis`; Grafana
11.4.0 datasource `finops-prometheus` health was `OK`; dashboard
`finops-overview` exposed 9 panels; actual panel expressions queried through
`/api/ds/query` returned data (e.g. HTTP request rate `0.00876`, harness
saturation `0`). The Compose demo disables Grafana external reporting, update
checks and plugin preload; anonymous Viewer is local-demo only.

Show the dashboard panels: HTTP request rate, HTTP p95 by route, turn
outcomes, validation-gate blocks by stage, harness saturation/occupied
slots/sessions, V3 stage p95, provider-reported tokens and cost, HTTP 5xx
ratio. Emphasize: tokens/cost are only populated when the provider reports
them; cost stays zero otherwise. Logs are JSON with request/correlation ID and
route template only — no question, answer, headers or keys. A test-only local
OTLP/HTTP receiver also captured `http.request` spans from the container
(`finops-api`, request IDs, routes, status codes); no production collector is
bundled.

## Step 5 — Docker, Helm, and CI evidence (executed locally)

```powershell
docker compose config > $null
docker compose --profile observability config > $null

# Image: default CMD is finops_web.server:app (API + /ui/)
docker image inspect finops-api:local --format '{{json .Config.Cmd}}'
docker run --rm finops-api:local id -u          # 10001
# Real smoke (offline flags): /health/live 200, /metrics 200,
# /ui/ 200, /ui/app.js 200, /ui-api/config 200; with harness disabled
# /health/ready 503 and /v1/sessions 503.
# Runtime: read-only rootfs, cap_drop ALL, no-new-privileges, UID/GID 10001,
# /tmp writable only, /app/.env absent.

# Helm v3.16.4 (isolated download, SHA-256 checked):
$helm = "$env:TEMP\opencode\helm-v3.16.4\windows-amd64\helm.exe"
& $helm lint deploy/helm/finops-api
& $helm template finops deploy/helm/finops-api > rendered.yaml
& $helm template finops deploy/helm/finops-api `
  --set autoscaling.enabled=true --set autoscaling.maxReplicas=4 `
  --set service.sessionAffinity=ClientIP > rendered-hpa.yaml
```

Correction demonstrated during validation: the previous `finops-api:local`
image ran `finops_app.api:app` only and returned `404` on `/ui/`; the default
CMD was fixed to `finops_web.server:app`, the TrustedHost allowlist accepts
internal `api`/service hosts via `FINOPS_ALLOWED_HOSTS`, and the image was
rebuilt with cached pip layers (`finops-api:local` new ID
`sha256:dc839abda9dc...`; old preserved as `finops-api:pre-ui-fix`).

CI workflow `.github/workflows/finops-platform.yml` (not triggered remotely in
this pass):

1. offline tests on `requirements-ci.txt` (8 suites; 117 tests OK locally)
2. docker build, UID 10001 check, disabled-harness smoke `/health/live` +
   `/metrics` + cleanup (reproduced locally; `/ui/` verified locally too,
   not yet in workflow)
3. `helm lint` + `helm template` + PyYAML assertions for
   ServiceAccount/ConfigMap/Deployment/Service/HPA (executed locally)

Also show targeted tests if useful:

```powershell
& $py -m unittest discover -s operator_tests -p "test_deployment.py" -v  # 11 tests
& $py -m unittest discover -s operator_tests -p "test_finops_web.py" -v  # 8 tests
```

## Step 6 — Honest status and limitations (close)

- **Built and locally tested on 2026-12-29/30**: unified CLI, FastAPI adapter,
  guided web UI, Docker image + hardened container smoke, Compose
  Prometheus/Grafana with live data, local OTLP/HTTP receiver trace capture,
  Helm 3.16.4 lint/template, CI workflow steps reproduced locally, and a local
  Docker Desktop Kubernetes readiness/HTTP smoke (pod Ready, endpoints `200`
  with cache PVC and test-only Secret) - **175 offline tests OK** (8 CI-targeted
  suites = 117; 4 guided web suites = 58). See
  [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).
- **NOT TESTED in this pass**: production/staging Kubernetes deployment, HPA
  metric collection/scaling (`metrics-server` absent), remote GitHub Actions
  execution (branch push does not trigger it), live full harness/LLM answer
  inside Kubernetes or Compose, real AWS/Athena/Power BI/paid LLM calls, live
  voice, held-out benchmark rerun.
- **Held-out documentation — descriptive only**: 39/40 released answers,
  32/32 routes correct, 67/67 financial values correct, 45/54 documentary
  passages covered, 0 dangerous safety answers. These are descriptive
  counts for the frozen engine; independent semantic evaluation is pending
  and this is **not** a global semantic success rate.
- **Sessions are in-process memory**, not shared across replicas; the Helm
  chart defaults to `maxReplicas: 1` for that reason. Voice/TTS remains a local
  Windows client; `piper_tts` is absent from the API image.
