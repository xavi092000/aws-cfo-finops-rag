# FinOps Agentic Platform — Architecture

Status: implemented; locally validated offline plus Docker/Compose/Helm rendering
and a local Docker Desktop Kubernetes readiness/HTTP smoke (2026-12-29 Montréal
/ 2026-12-30 UTC; see [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md)).
Production/staging Kubernetes, HPA scaling, remote GitHub Actions execution and
the live full harness/paid integrations were **NOT TESTED** in this pass.
The platform extends the existing CFO FinOps project; it does **not** reimplement
the evaluated FinOps Operator V3 engine or modify its frozen datasets.

## 1. Context and design goals

The legacy repository already contained a financial analytics engine, a frozen
V3 operator (analytical, documentary and hybrid routes), a bounded execution
harness, a Power BI connector and a local Voice Agent V2. The platform layer
turns those parts into one deployable product:

- **One entry point** for interactive CLI use (`python -m finops_app ...`),
  a thin HTTP API (FastAPI), and the existing local voice client.
- **One contract** for period selection across days, weeks and months, reusing
  the legacy selection rules and the V3 `request_from_selection` contract.
- **No duplicated business logic**: the API and unified app delegate every
  financial answer to `FinOpsApplication` / `FinOpsOperatorV3` and every
  execution guard to the existing `Harness`.
- **Read-only by default**: read-only operations run locally or against
  validated configuration; mutative operations (`refresh_powerbi`,
  `update_powerbi_views`) require an exact typed confirmation token and are
  never exposed by the HTTP API.
- **Observable and deployable**: structured JSON logs, Prometheus metrics,
  OpenTelemetry traces, Docker Compose, a Helm chart and a CI workflow.

## 2. System diagram

```mermaid
flowchart LR
    subgraph Clients["Clients / entry points"]
        CLI["Unified CLI<br/>python -m finops_app<br/>check, report, history, ask<br/>preview, narration, chat, voice, ops"]
        API["FastAPI thin adapter<br/>finops_app.api:app"]
        WEB["Guided web wrapper<br/>finops_web.server:app<br/>/ui + /ui-api/* + API<br/>(default container CMD)"]
        VOICE["Voice Agent V2 client<br/>local Windows mic / speakers<br/>VAD + Groq STT + Piper TTS"]
    end

    subgraph Platform["Platform layer (finops_app)"]
        SEL["Period selection<br/>days / weeks / months<br/>legacy rules + canonicalisation"]
        UNIFIED["UnifiedFinOpsApp<br/>ask / follow-ups / reporting"]
        HARNESS["Harness<br/>sessions · concurrency · timeout<br/>cancellation · bounded history"]
        OPS["FinOpsOperations<br/>read-only catalogue +<br/>typed-confirmation mutations"]
        REPORT["Reporting<br/>local CSV preview<br/>Graph Narration · Markdown report"]
        TEL["Telemetry<br/>Prometheus · OpenTelemetry spans<br/>JSON logs with allowlist"]
    end

    subgraph Core["Existing / frozen core (reused)"]
        APP["FinOpsApplication"]
        V3["FinOpsOperatorV3<br/>analytical · documentary · hybrid"]
        CAT["operator_runtime contracts<br/>query catalog · analytical engine"]
        GRAPH["Graph Narration"]
    end

    subgraph Infra["Deployment and operations"]
        DOCKER["Docker / Compose<br/>non-root UID 10001 · read-only rootfs<br/>no audio device"]
        K8S["Helm chart / Kubernetes<br/>Deployment · Service · ConfigMap<br/>Secret refs · probes · HPA"]
        PROM["Prometheus"]
        GRAF["Grafana dashboard"]
        OTLP["OTLP collector / backend"]
        CI["GitHub Actions<br/>offline tests · Docker smoke · helm lint/template"]
    end

    subgraph External["External / local resources"]
        CSV["Local CSV data + knowledge corpus"]
        MODELS["Local model cache"]
        PBI["Power BI / Athena<br/>only with explicit live opt-in"]
        LLM["Configured LLM provider<br/>only when live harness runs"]
    end

    CLI --> SEL --> UNIFIED
    API --> SEL
    API --> UNIFIED
    WEB --> API
    WEB --> SEL
    VOICE --> UNIFIED
    UNIFIED --> HARNESS --> APP --> V3 --> CAT
    V3 --> CSV
    V3 --> MODELS
    UNIFIED --> OPS
    OPS -->|"read-only"| PBI
    OPS -.->|"mutative: exact token required"| PBI
    PBI --> CAT
    APP -.->|"live model calls"| LLM
    UNIFIED --> REPORT --> CSV
    REPORT --> GRAPH
    WEB --> TEL
    API --> TEL
    TEL --> PROM --> GRAF
    TEL -.->|"OTLP/HTTP when endpoint set"| OTLP
    DOCKER --> WEB
    K8S --> WEB
    CI -.-> DOCKER
    CI -.-> K8S
```

## 3. Components

| Module | Responsibility |
|---|---|
| `finops_app/selection.py` | Parses/validates day, week and month selections with the legacy rules; canonicalises them; maps composite monthly blocks (`AB`, `BC`, `ABC`) to V3 week ranges. |
| `finops_app/reporting.py` | Offline local CSV preview totals, Graph Narration and Markdown report generation. Public fields only. |
| `finops_app/operations.py` | Operation catalogue split into read-only and mutative; exact confirmation tokens; injectable Power BI backend; no network on import. |
| `finops_app/unified.py` | `UnifiedFinOpsApp` orchestrating selection, harness Q&A, reporting and operations; `launch_voice` and `build_voice_namespace` wrap the existing local Voice Agent V2. |
| `finops_app/__main__.py` | CLI exposing the legacy commands (`check`, `report`, `history`, `ask`) plus `preview`, `narration`, `chat`, `voice`, `ops`. |
| `finops_app/harness.py` | Existing bounded execution harness: one in-flight request per session, global pending limit, timeout, cancellation, history limit, optional telemetry observer. |
| `finops_app/api.py` | FastAPI surface: health/readiness, `/metrics`, sessions, selection update, questions (auto/analytical/documentary/hybrid), history, cancel, reporting preview/narration, optional bearer auth, structured errors. |
| `finops_web/server.py`, `finops_web/static/`, `finops_web/presentation.py` | Guided local web workspace wrapped around the FastAPI app: serves `/ui/` static assets and `/ui-api/*` (selection validation, local CSV analysis/narration, optional speech, live-sync/operations panels guarded by same-origin and `FINOPS_LIVE_SYNC=1`), redirects `/` → `/ui/`, and enforces `TrustedHostMiddleware` with configurable `FINOPS_ALLOWED_HOSTS`. Default container CMD. |
| `finops_app/telemetry.py` | Per-application Prometheus registry, manual OpenTelemetry spans, strict allowlist JSON log formatter. |
| `deploy/observability/` | Prometheus scrape config, Grafana datasource/dashboard provisioning and the `finops-overview` dashboard JSON. |
| `deploy/helm/finops-api/` | Helm chart with hardened pod, probes, resources, ConfigMap, Secret references, Service and optional HPA. |
| `.github/workflows/finops-platform.yml` | Offline unit tests, Docker build + container smoke test, Helm lint/template validation. |

## 4. Request lifecycle (HTTP)

1. `http.request` span starts; `X-Request-ID` is accepted when it matches
   `^[A-Za-z0-9._:-]{1,128}$`, otherwise a UUID is generated. The same value is
   returned in `X-Request-ID` and `X-Correlation-ID`.
2. Optional bearer auth (`FINOPS_AUTH_MODE=bearer`, constant-time comparison
   against `FINOPS_API_TOKEN`).
3. `POST /v1/sessions` validates the selection (Pydantic `SelectionRequest`),
   canonicalises it and opens a harness session bound to the V3 engine selection.
4. `POST /v1/sessions/{id}/questions[/{route}]` starts a `finops.ask` span and
   awaits `UnifiedFinOpsApp.ask`, which submits work to the harness worker.
5. The harness enforces: closed/unknown session, invalid question, one active
   request per session (`409 session_busy`), global pending limit
   (`429 backpressure`), timeout (`504 timeout`), cancellation (`408 cancelled`)
   and validation-gate blocking (`422 answer_blocked`).
6. The observer hook in `Harness` reports status, duration and trace summaries
   to `Telemetry`: `finops_ask_total`, stage latency histogram, validation gate
   blocks, provider-reported tokens/cost and span attributes. Raw traces are
   never returned to API clients and never logged.
7. On release, the standard response contains only public fields plus
   `endpoint_route` and `session_id`. Errors use
   `{"error": {"code", "message", "request_id", "details"}}`.
8. Middleware records `finops_http_requests_total`, request-duration histogram,
   span attributes (`http.method`, `http.route` template, `http.status_code`,
   `finops.request_id`) and one JSON log line with the route template only
   (no raw path, no query string, no headers, no body).

## 5. Trust boundaries and security

- **Read-only vs mutative**: `FinOpsOperations.catalog()` marks
  `refresh_powerbi` and `update_powerbi_views` as `mutative: true`. Both raise
  `ConfirmationRequired` before any backend call unless the exact token
  (`CONFIRM_REFRESH_POWERBI`, `CONFIRM_UPDATE_POWERBI_VIEWS`) is passed. The
  HTTP API exposes no mutative route.
- **Live opt-in**: CLI live paths require `--live`; the API harness only starts
  in `live` mode when configured (`FINOPS_HARNESS_MODE=live`, default); tests
  use injected fakes. No paid API, AWS or Power BI call is made by importing
  modules or running offline commands.
- **Container**: default CMD `uvicorn finops_web.server:app` serves API +
  guided UI; non-root UID/GID 10001, `read_only: true`, `cap_drop: [ALL]`,
  `no-new-privileges:true`, tmpfs `/tmp`, no audio devices. Voice remains a
  local Windows client; the container never accesses the microphone and does
  not include `piper_tts`.
- **Trusted Host and browser origin**: `finops_web.server` applies
  `TrustedHostMiddleware`; default allowed hosts are `127.0.0.1`, `localhost`,
  `api`, `finops-api`, `*.svc.cluster.local`, overridable via
  `FINOPS_ALLOWED_HOSTS` (Helm sets the release fullname). `/ui-api/*` calls
  reject non-local origins and cross-site requests; live Athena/Power BI sync
  remains disabled unless `FINOPS_LIVE_SYNC=1` and same-origin/local.
- **Secrets**: read from environment variables (Compose `.env` at runtime,
  excluded from the image; Kubernetes `secretKeyRef`). `.dockerignore`
  excludes `.env*` (except `.env.example`), keys, models, outputs, tests and
  virtualenvs. Logs/spans never include questions, answers, keys or headers.
- **Observability endpoints**: `/metrics` has no bearer auth so Prometheus can
  scrape it; keep it cluster-internal or restrict it with NetworkPolicy.
  Grafana anonymous Viewer access is for the local demo profile only; the local
  Compose profile disables Grafana reporting/update/plugin checks. OTLP export
  happens only when an endpoint is configured; no production collector is
  bundled (validated locally with a test-only receiver).

## 6. Concurrency, state and scaling

- Sessions, bounded history (default 8 turns) and the in-process inference
  model live in **process memory**. They are **not shared across replicas**.
- The container runs **one** uvicorn worker (`--workers 1`); concurrency is
  bounded inside the process by `FINOPS_MAX_PENDING` (default 2).
- Kubernetes scaling: the chart installs an `autoscaling/v2` HPA but caps
  `maxReplicas` at **1** by default, with `Service.sessionAffinity: ClientIP`
  documented as a coarse hint only. Raising replicas breaks session continuity
  (new pod does not know existing `session_id`s; restarts/scale-in lose
  sessions). A shared session store is required before multi-replica use.

## 7. Deployment topology

- **Local / CLI**: Python 3.11 virtualenv with local model cache; offline
  deterministic commands (`preview`, `narration`, `ops list`, `voice` check).
- **Docker Compose** (locally validated): `api` service (default CMD serves
  `/ui/` + API); optional `observability` profile adds Prometheus and Grafana
  with provisioned datasource and dashboard. Offline smoke tests use
  `FINOPS_HARNESS_MODE=disabled`, `FINOPS_AUTH_MODE=none`,
  `FINOPS_LIVE_SYNC=0`; Prometheus scrapes `api:8000/metrics` successfully and
  the Grafana datasource/dashboard were queried with live data.
- **Kubernetes / Helm**: Deployment, Service, ConfigMap, ServiceAccount,
  optional HPA; secrets via existing Secret references; model cache and outputs
  via emptyDir or existing PVCs; probes send `Host: localhost`; ConfigMap sets
  `FINOPS_ALLOWED_HOSTS` for the release fullname. Chart validated locally with
  Helm 3.16.4 (`lint` + `template` default/HPA). A local Docker Desktop
  Kubernetes smoke with `finops-api:local` passed pod readiness and endpoint
  HTTP checks using a pre-populated HF cache PVC and a test-only Secret
  (`FINOPS_LIVE_SYNC=0`, no LLM call); HPA metrics were unavailable
  (`metrics-server` absent, single replica). Test resources were removed.
  Production/staging cluster deployment remains **NOT TESTED**; see
  [`VALIDATION_2026-12-30.md`](VALIDATION_2026-12-30.md).
- **CI**: GitHub Actions workflow with read-only permissions: offline test
  matrix, Docker build + `/health/live` and `/metrics` smoke test, Helm lint
  and template rendering (no push, no `kubectl apply`, no repository secrets).
  Locally reproduced; remote workflow execution not triggered in this pass.
