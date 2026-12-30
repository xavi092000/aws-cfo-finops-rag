# FinOps Agentic Platform — Operations, Observability and Runbook

This guide describes what the platform emits, how to inspect it, and how to
validate a deployment. Local validation was executed on 2026-12-29 (Montréal) /
2026-12-30 UTC: hardened Docker container smoke, Compose Prometheus/Grafana with
live data, local OTLP/HTTP receiver capture, Helm 3.16.4 lint/template, 175
offline tests, and a local Docker Desktop Kubernetes readiness/HTTP smoke (pod
Ready, endpoint checks through a loopback port-forward). **NOT TESTED**:
production/staging Kubernetes, HPA metric collection/scaling (`metrics-server`
absent), real LLM/AWS/Athena/Power BI/voice calls, and remote GitHub Actions
execution (a `finops-ai-operator` push does not trigger the workflow). See
[`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md) for details and cleanup.

## 1. Health endpoints

| Endpoint | Auth | Meaning |
|---|---|---|
| `GET /health/live` | none | Process is alive; always `200 {"status":"ok","service":"finops-api","version":"1.0.0"}` |
| `GET /health/ready` | none | `200` only when harness is configured/open, operations configured and `data/Products_Daily_Budget.csv` exists; otherwise `503 {"status":"not_ready","checks":{...}}` |
| `GET /metrics` | none | Prometheus text exposition; only registered when `FINOPS_METRICS_ENABLED=true` (else `404` structured error) |

`/metrics` is intentionally unauthenticated for Prometheus scraping. Keep the
Service internal or restrict `/metrics` with a Kubernetes NetworkPolicy /
ingress rule. Do not expose it on the public internet.

## 2. Prometheus metrics

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `finops_http_requests_total` | counter | `method`, `route`, `status` | HTTP requests; `route` is the route template (e.g. `/v1/sessions/{session_id}/questions`) or `unmatched` |
| `finops_http_request_duration_seconds` | histogram | `method`, `route` | HTTP request latency |
| `finops_ask_total` | counter | `status` | Harness turn outcomes (`released`, `blocked`, `timeout`, `cancelled`, `session_busy`, `overloaded`, `invalid_question`, `invalid_request`, `error`, `live_required`, `unknown_session`, `closed`, `other`) |
| `finops_ask_duration_seconds` | histogram | `status` | Harness turn latency |
| `finops_stage_latency_seconds` | histogram | `stage` | V3 stage latency (`query_understanding`, `analytical_execution`, `knowledge_retrieval`, `response_gate`, `other`) |
| `finops_validation_gate_blocked_total` | counter | `stage` | Blocked queries by validation gate stage |
| `finops_llm_tokens_total` | counter | `kind` (`prompt`, `completion`, `total`) | Provider-reported tokens; incremented only when reported |
| `finops_llm_cost_usd_total` | counter | — | Provider-reported cost in USD; only incremented when `cost_usd > 0` is reported |
| `finops_harness_occupied_slots` | gauge | — | Occupied worker slots |
| `finops_harness_capacity` | gauge | — | Worker concurrency capacity |
| `finops_harness_sessions` | gauge | — | Active in-memory sessions |
| `finops_harness_saturation_ratio` | gauge | — | `occupied / capacity` (0 when capacity is 0) |

Harness gauges are refreshed when `HARNESS` starts/closes and on every scrape
of `/metrics`. Each application instance gets its own Prometheus registry.

**Tokens and cost caveat**: the platform does not estimate or fabricate cost.
If the configured provider response does not include token usage or
`cost_usd`, token counters stay at zero and cost stays at zero. Dashboard
panels say "reported by the provider".

## 3. Structured logs

`configure_logging()` attaches one JSON formatter to the `finops` logger
(level from `FINOPS_LOG_LEVEL`, default `INFO`). Each HTTP request emits:

```json
{"timestamp":"2026-...Z","level":"INFO","logger":"finops.api","message":"http_request",
 "event":"http_request","request_id":"...","method":"POST",
 "route":"/v1/sessions/{session_id}/questions","status_code":200,"elapsed_ms":31.0}
```

Allowlisted extra fields: `event`, `request_id`, `correlation_id`, `method`,
`route`, `status_code`, `elapsed_ms`, `operation`, `error_type`, `stage`.
Never logged: question text, answers, prompts, raw traces, Authorization or
API keys, request bodies, raw URL paths/query strings. `X-Request-ID` is
validated (`^[A-Za-z0-9._:-]{1,128}$`) before being accepted and returned as
`X-Request-ID` and `X-Correlation-ID`; invalid values are replaced.

## 4. OpenTelemetry traces

When `FINOPS_OTEL_ENABLED=true` (default), manual spans are created:

- `http.request`: attributes `http.method`, `http.route` (template),
  `http.status_code`, `finops.request_id`; 5xx responses set span error and
  `error.type=http_5xx`.
- `finops.ask`: attributes `finops.endpoint_route`, `finops.harness_status`,
  `finops.behavior`, `finops.context_used`; the harness observer annotates
  `finops.turn_duration_ms`, `finops.block_stage`, `finops.stage_ms.<stage>`,
  `finops.tokens.<kind>`, `finops.cost_usd` when available; non-released
  outcomes set span error `harness_<status>`.

Export: if `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` or
`OTEL_EXPORTER_OTLP_ENDPOINT` is set, spans are sent with the OTLP HTTP
exporter (`BatchSpanProcessor`). Otherwise spans stay in-process (useful for
tests with an in-memory exporter). Providers are shut down cleanly on API
lifespan exit. No question, answer, prompt, key or header is attached.

Local validation (2026-12-29/30): a test-only OTLP/HTTP protobuf receiver in an
isolated Docker network received `POST /v1/traces` (`application/x-protobuf`,
999 bytes, 4 spans) from the container with `FINOPS_OTEL_ENABLED=true` and
`OTEL_EXPORTER_OTLP_ENDPOINT=http://finops-otlp-receiver:4318`. Spans were named
`http.request`, service `finops-api`, with attributes `http.method`,
`finops.request_id`, `http.route`, `http.status_code` and trace/span IDs for
requests `/health/live`, `/ui-api/config`, and the mounted `/ui/` route
(`route="unmatched"`). This proves OTLP export works; **no production
collector, Tempo or Jaeger is bundled or configured**. Spans only leave the
process when an endpoint is configured.

## 5. Grafana dashboard and Prometheus

- `deploy/observability/prometheus.yml` scrapes `api:8000/metrics` every 15 s
  (Compose network DNS name `api`).
- `deploy/observability/grafana/provisioning/datasources/prometheus.yml`
  provisions Prometheus with UID `finops-prometheus` as default datasource.
- `deploy/observability/grafana/provisioning/dashboards/dashboards.yml` loads
  JSON dashboards from `/var/lib/grafana/dashboards`.
- `deploy/observability/grafana/dashboards/finops-overview.json` (UID
  `finops-overview`) contains 9 panels:
  1. HTTP request rate by route
  2. HTTP p95 latency by route
  3. Turn outcomes (released/blocked/timeout/errors)
  4. Queries blocked by validation gate (by stage)
  5. Harness concurrency and saturation (occupied/capacity/sessions/ratio)
  6. V3 stage p95 latency
  7. Provider-reported LLM tokens
  8. Provider-reported LLM cost (USD)
  9. HTTP 5xx ratio

Start locally:

```powershell
docker compose --profile observability up -d
# Grafana http://127.0.0.1:3000 (anonymous Viewer, demo only)
# Prometheus http://127.0.0.1:9090
docker compose --profile observability down
```

The Grafana profile sets `GF_AUTH_ANONYMOUS_ENABLED=true` with Viewer role and
no admin password, and for the local demo disables external analytics/update/
plugin checks (`GF_ANALYTICS_REPORTING_ENABLED=false`,
`GF_ANALYTICS_CHECK_FOR_UPDATES=false`,
`GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES=false`,
`GF_PLUGINS_PREINSTALL_DISABLED=true`,
`GF_PLUGINS_PUBLIC_KEY_RETRIEVAL_DISABLED=true`). It is for local demo only;
secure Grafana before any shared deployment. A production deployment should
add OTLP collector/tracing backend (`OTEL_EXPORTER_OTLP_ENDPOINT`),
persistence and proper auth.

Local validation with Compose project `finops-validation` (offline env:
`FINOPS_HARNESS_MODE=disabled`, `FINOPS_AUTH_MODE=none`,
`FINOPS_LIVE_SYNC=0`, host ports 8000/9090/3000):

- API container ran the new default CMD `finops_web.server:app`, healthy,
  UID/GID 10001, read-only rootfs, cap drop ALL.
- Prometheus target `http://api:8000/metrics` health `up`, `lastError=''`,
  query `finops_http_requests_total` returned 7 series (then 8) including
  `/health/live`, `/health/ready`, `/metrics`, `/ui-api/config`,
  `/ui-api/selection/validate`, `/ui-api/analysis`.
- Grafana 11.4.0 `/api/health` database `ok`; datasource name `Prometheus`,
  uid `finops-prometheus`, url `http://prometheus:9090`, health
  `OK / Successfully queried the Prometheus API`; dashboard `finops-overview`
  provisioned with 9 panels; actual panel expressions queried through
  `/api/ds/query` returned status 200 (`HTTP request rate by route` value
  `0.008760301059848003`, `Harness concurrency and saturation` value `0`);
  datasource proxy `sum(finops_http_requests_total)` returned `14`. Fresh
  Grafana logs had 0 external/update/plugin matches after hardening.

The Prometheus scrape endpoint requires internal hostname `api`; the default
CMD was corrected to `finops_web.server:app` and TrustedHost now accepts
`api`/`finops-api`/`*.svc.cluster.local` (configurable via
`FINOPS_ALLOWED_HOSTS`). Without that fix Prometheus received HTTP `400`.

## 6. HTTP error contract

All errors return:

```json
{"error": {"code": "...", "message": "...", "request_id": "...", "details": null}}
```

| Condition | HTTP | `code` |
|---|---|---|
| Invalid period selection | 422 | `invalid_selection` / `invalid_request` |
| Blank/invalid question | 422 | `invalid_question` |
| Unknown session | 404 | `session_not_found` |
| Same session already running a request | 409 | `session_busy` |
| Global pending capacity reached | 429 | `backpressure` |
| Question timed out | 504 | `timeout` |
| Request cancelled | 408 | `cancelled` |
| Blocked by V3 validation gates | 422 | `answer_blocked` |
| Harness disabled/closed | 503 | `service_unavailable` |
| Session capacity reached | 503 | `session_capacity` |
| Missing/invalid bearer token | 401 | `unauthorized` |
| Unexpected error | 500 | `internal_error` |

Error messages are generic and sanitized; internal exceptions and provider
bodies are never returned.

## 7. Runbook

| Symptom | Signals | First checks / action |
|---|---|---|
| High latency | Dashboard p95, `finops_stage_latency_seconds`, `finops_tokens_total` | Identify dominant stage; check model/provider latency and queue saturation; lower `FINOPS_MAX_PENDING` or raise capacity only with memory headroom; keep one uvicorn worker per pod |
| Timeouts (`504`) | `finops_ask_total{status="timeout"}` | Check provider/model availability and `FINOPS_TIMEOUT_SECONDS`; inspect harness closed state; retry after capacity frees |
| Backpressure (`429`) | `finops_ask_total{status="overloaded"}`, saturation ratio → 1 | Scale replicas only if sessions can be recreated per pod (in-memory sessions are not shared); prefer queuing/retry at client; check model load time |
| Session busy (`409`) | `status="session_busy"` | Client must wait for the in-flight turn, cancel with `/cancel`, or create a new session |
| Gate-block spike | `finops_validation_gate_blocked_total{stage=...}` | Inspect stage: query understanding, analytical execution, knowledge retrieval or response gate. Blocks are a safety feature; do not bypass gates to lower the metric |
| 5xx ratio | HTTP 5xx ratio panel, `.error.code="internal_error"` | Correlate by `request_id` in JSON logs; check pod logs/restarts; harness errors are sanitized and should be rare (model loading/provisioning) |
| Memory growth | `finops_harness_sessions`, pod memory | Sessions are in-memory; close abandoned sessions (`DELETE /v1/sessions/{id}`), reduce `FINOPS_MAX_SESSIONS`/`FINOPS_HISTORY_LIMIT`, restart pod (loses sessions) |
| Readiness fails | `/health/ready` non-200 | Check harness mode (`live` needs models/provider config), data file present, operations configured; inspect startup logs |
| Metrics missing | `/metrics` 404 or empty | Check `FINOPS_METRICS_ENABLED=true` and `prometheus-client` installed; verify Prometheus target `api:8000` |
| No token/cost data | token/cost panels zero | Provider did not report usage/cost; this is expected and not an estimator bug |

## 8. Validation procedures

### 8.1 Offline suites (validated locally 2026-12-29/30)

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"; $env:PYTHONDONTWRITEBYTECODE = "1"
$py = "..\.venv-finops\Scripts\python.exe"

# CI-targeted suites — 8 suites, 117 tests OK
& $py -m unittest discover -s operator_tests -p "test_unified_app.py"       # 28
& $py -m unittest discover -s operator_tests -p "test_finops_harness.py"    # 16
& $py -m unittest discover -s operator_tests -p "test_api.py"               # 13
& $py -m unittest discover -s operator_tests -p "test_observability.py"     # 8
& $py -m unittest discover -s operator_tests -p "test_deployment.py"        # 11
& $py -m unittest discover -s operator_tests -p "test_powerbi_connector.py" # 10
& $py -m unittest discover -s operator_tests -p "test_finops_operator.py"   # 13
& $py -m unittest discover -s operator_tests -p "test_runtime_contract.py"  # 18

# Guided web suites — 4 suites, 58 tests OK
& $py -m unittest discover -s operator_tests -p "test_finops_web.py"            # 8
& $py -m unittest discover -s operator_tests -p "test_finops_web_completion.py" # 2
& $py -m unittest discover -s operator_tests -p "test_finops_web_live_sync.py"  # 19
& $py -m unittest discover -s operator_tests -p "test_finops_web_guided.py"     # 29
```

Total executed in this pass: **175 tests OK**. Prior voice suites
(`test_finops_voice_v2.py` 14, `test_finops_voice.py` 18,
`test_finops_spoken.py` 8) were recorded in the earlier 2026-12-29 run and
were not rerun for this deployment validation.

### 8.2 Compose validation (validated locally 2026-12-29/30, Compose v2.40.3)

```powershell
docker compose config > $null                          # exit 0
docker compose --profile observability config > $null  # exit 0
```

### 8.3 Container smoke test (validated locally 2026-12-29/30)

`.github/workflows/finops-platform.yml` job `docker`: `docker build`, check
`docker run --rm finops-api:ci id -u` equals `10001`, run detached with
`FINOPS_HARNESS_MODE=disabled`, wait for `/health/live`, curl `/health/live`
and `/metrics` (grep `finops_http_requests_total`), dump logs, remove container.

Locally reproduced with `finops-api:local` (`sha256:dc839abda9dc...`, rebuilt
from cache after changing default CMD to `finops_web.server:app`; old image
preserved as `finops-api:pre-ui-fix`):

- `docker run --rm finops-api:local id -u` → `10001`.
- Default container with `--init --read-only --user 10001:10001
  --security-opt no-new-privileges:true --cap-drop ALL --tmpfs
  /tmp:size=64m,mode=1777`, host `models`/`data` bind-mounted read-only,
  `FINOPS_LIVE_SYNC=0`, `FINOPS_HARNESS_MODE=disabled`,
  `FINOPS_AUTH_MODE=none`, `FINOPS_METRICS_ENABLED=true`,
  `FINOPS_OTEL_ENABLED=false`: healthy; `/health/live` 200;
  `/health/ready` 503 (`harness_configured=false`, `harness_open=false`,
  `operations_configured=true`, `data_present=true`); `/metrics` 200;
  `/` 307→`/ui/`; `/ui/` 200 with "Ask the CFO"; `/ui/app.js` 88,904 B,
  `/ui/style.css` 19,750 B, `/ui/vad.js` 4,768 B, `/ui/vad-capture.js`
  1,502 B, `/ui/recorder.js` 280 B all 200; `/ui-api/config` 200;
  same-origin `/ui-api/selection/validate` 200; `/ui-api/analysis` 200
  (`simulation=true`, `external_sync=false`, `source.kind=local_csv_preview`,
  charts product/service/trend, 5 narration segments); untrusted `Origin`
  403; `/v1/reporting/preview` 200; `/v1/sessions` 503 harness disabled;
  Host `api:8000`/`finops-api:8000` 200; Host `untrusted.example` 400.
- Runtime: UID/GID 10001; `/app`, `/app/data`, `/app/models` non-writable;
  `/tmp` writable; `/app/.env` absent; `operator_tests` absent; `piper_tts`
  not importable (no TTS in API image); JSON request logs with allowlisted
  fields only plus plain Uvicorn startup lines.
- **Not tested**: `FINOPS_HARNESS_MODE=live` inside the container (no live
  model/LLM/paid calls in this validation pass); CI job itself not triggered on
  GitHub.

### 8.4 Helm and local Kubernetes validation (executed locally 2026-12-29/30)

Workflow job `helm`: `helm lint deploy/helm/finops-api`, `helm template`
default and with `autoscaling.enabled=true`, `autoscaling.maxReplicas=4`,
`service.sessionAffinity=ClientIP`, then PyYAML parse asserting Deployment,
Service, ConfigMap and HorizontalPodAutoscaler are present.

Executed locally with isolated Helm 3.16.4 (`v3.16.4+g7877b45`; zip SHA-256
`9bb114c12e530a7129fd3d78fc1784e813dd7a6e29e5f9b5af8bc83fd1066d36` matched
official `get.helm.sh` checksum):

- `helm lint deploy/helm/finops-api` → 1 chart linted, 0 failed.
- `helm template` default + HPA variant → exit 0 (247 lines each); PyYAML
  parsed `ServiceAccount`, `ConfigMap`, `Deployment`, `Service`,
  `HorizontalPodAutoscaler`.
- Rendered ConfigMap `FINOPS_ALLOWED_HOSTS: "127.0.0.1,localhost,finops-finops-api,*.svc.cluster.local"`;
  startup/liveness/readiness probes include `Host: localhost`.
- **Local Kubernetes runtime smoke (2026-12-30 UTC):** on Docker Desktop
  (`docker-desktop`, Kubernetes `v1.34.1`), the existing chart and image
  `finops-api:local` (`image.pullPolicy=Never`, digest `sha256:dc839...`) ran as
  release `finops-validate` in namespace `finops-k8s-validation` with a
  pre-populated 2 GiB HF cache PVC and a test-only non-credential Secret.
  Pod `1/1 Running`, Ready, 0 restarts. With `FINOPS_HARNESS_MODE=live`,
  `FINOPS_AUTH_MODE=none`, `FINOPS_LIVE_SYNC=0`, `FINOPS_OTEL_ENABLED=false`,
  `FINOPS_METRICS_ENABLED=true`, `OPENAI_BASE_URL=http://127.0.0.1:9/v1`,
  a `127.0.0.1:18000 -> 8000` port-forward returned 200 on `/health/live`,
  `/health/ready` (all readiness flags true), `/metrics` (74 lines),
  `/ui/`, JS/CSS and `/ui-api/config` (live sync/Groq/voices false).
  No LLM/AWS/Power BI call was issued. HPA CPU metrics were unavailable
  because `metrics-server` is absent; the single replica was kept. Test
  namespace/release/PVC/Secret were removed and no port-forward remained.
  See [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md). Production or
  staging Kubernetes and HPA scaling remain **NOT TESTED**.

### 8.5 Pre-deployment checklist for a real environment

1. Build and push the image to your registry (not done by CI; CI has no push
   permission).
2. Provide a pre-populated model cache PVC if running offline; otherwise
   ensure model downloads are allowed and sized.
3. Create the Kubernetes Secret (`FINOPS_API_TOKEN`, `OPENAI_API_KEY`, and
   optional Power BI keys); never put secrets in values/ConfigMap.
4. Set `FINOPS_AUTH_MODE=bearer` and a strong `FINOPS_API_TOKEN`; terminate
   TLS at ingress; restrict `/metrics` with NetworkPolicy.
5. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to your collector; scrape `/metrics` with
   Prometheus; import `finops-overview.json` or adapt provisioning.
6. Keep `autoscaling.maxReplicas=1` until a shared session store exists, or
   accept per-pod session loss and sticky routing caveats explicitly.
7. Validate `/health/live`, `/health/ready`, session create/ask/close, cancel,
   timeout and backpressure paths, and Grafana panels with real traffic.
