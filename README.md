# CFO FinOps — Interactive AWS Financial Intelligence Assistant

**An AI-guided workflow that turns cloud cost and budget data into executive financial insights.**

CFO FinOps is an interactive financial analysis application I built to help a CFO or finance stakeholder explore AWS spending without having to navigate technical billing data directly. The assistant guides the user through choosing a reporting period, preparing a Power BI review, interpreting cost and budget results, and asking a final strategic FinOps question.

The experience brings together **Python, AWS Athena, Amazon S3, Power BI, and retrieval-augmented generation (RAG)**. Financial figures come from the analytics layer; AI helps guide the interaction and explain the results.

## Watch the working demonstration

[![CFO FinOps — video demonstration](https://img.youtube.com/vi/ng4qtWeyZ2M/hqdefault.jpg)](https://www.youtube.com/watch?v=ng4qtWeyZ2M)

**[▶ Watch the CFO FinOps assistant in action (YouTube)](https://www.youtube.com/watch?v=ng4qtWeyZ2M)**

The demonstration walks through period selection, a guided **manual Power BI refresh**, a narrated financial dashboard review, and a strategic CFO question.

![CFO FinOps dashboard](screenshots/cfo_dashboard.png)

## Agentic AI platform (Phases 1–6)

The original assistant is now extended into an integrated, observable and deployable **Agentic AI platform** without rewriting the evaluated FinOps Operator V3 engine or its frozen datasets.

```mermaid
flowchart LR
    CLI["Unified CLI<br/>python -m finops_app"] --> SEL["Period selection<br/>days / weeks / months"]
    API["FastAPI thin adapter"] --> SEL
    VOICE["Voice Agent V2<br/>local Windows mic / speakers"] --> UNIFIED["UnifiedFinOpsApp"]
    SEL --> UNIFIED --> HARNESS["Harness<br/>sessions · concurrency · timeout · cancel"] --> V3["Frozen FinOps Operator V3<br/>analytical · documentary · hybrid"]
    UNIFIED --> OPS["Operations<br/>read-only + confirmation-gated mutations"] --> PBI["Power BI / Athena"]
    UNIFIED --> REPORT["Local preview · Graph Narration · Markdown report"]
    API --> TEL["Prometheus metrics · OTel spans · JSON logs"] --> OBS["Prometheus + Grafana"]
    DOCKER["Docker Compose<br/>non-root · read-only rootfs"] --> API
    HELM["Helm chart / Kubernetes<br/>probes · HPA · Secret refs"] --> API
    CI["GitHub Actions<br/>offline tests · Docker smoke · helm lint/template"] -.-> DOCKER
    CI -.-> HELM
```

**What was added**

- **Unified entry point (Phase 1)** — `python -m finops_app` keeps `check`, `report`, `history`, `ask` and adds `preview`, `narration`, `chat` (interactive, bounded memory), `voice` (existing VAD + Groq STT + Piper TTS) and `ops`. Period selection covers days, weeks and months with composite monthly blocks.
- **Thin FastAPI service (Phase 2)** — `finops_app/api.py` exposes health/readiness, sessions, period updates, questions (auto/analytical/documentary/hybrid), history, cancellation, reporting preview/narration, structured errors, optional bearer auth, concurrency limits, timeouts, backpressure and cancellation. All reasoning still flows through the existing `Harness` and V3 operator.
- **Containerization (Phase 3)** — non-root `Dockerfile` (UID/GID 10001), CPU-only wheels, health check, hardened `docker-compose.yml` (read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`, no audio devices), optional `.env` at runtime, model-cache/output volumes and strengthened `.dockerignore`. Voice remains a local Windows client.
- **Observability (Phase 4)** — Prometheus metrics (`/metrics`), OpenTelemetry manual spans (`http.request`, `finops.ask`), strict-allowlist JSON logs with request/correlation IDs, per-stage latency, validation-gate blocks, harness saturation and provider-reported tokens/cost, plus a provisioned Grafana dashboard (`deploy/observability/`). No question, answer, raw trace, key or header is logged or exported.
- **CI/CD and Kubernetes (Phase 5)** — `.github/workflows/finops-platform.yml` runs offline tests, builds and smoke-tests the Docker image and validates the Helm chart; `deploy/helm/finops-api/` provides Deployment, Service, ConfigMap, Secret references, probes, resources, non-root/read-only security context and an `autoscaling/v2` HPA (default `maxReplicas: 1` because sessions are in-process memory and **not shared across replicas**).
- **Safety by design** — read-only operations are separated from mutative ones; `refresh_powerbi` and `update_powerbi_views` require `--live` and the exact token (`CONFIRM_REFRESH_POWERBI`, `CONFIRM_UPDATE_POWERBI_VIEWS`) and are never exposed over HTTP. They were tested only with mocks.

**Quickstart (PowerShell)**

```powershell
$py = "..\.venv-finops\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"

# Offline deterministic commands (no paid API / no network)
& $py -m finops_app preview --mode weeks --weeks 3 4
& $py -m finops_app narration --mode weeks --weeks 3 4
& $py -m finops_app ops list
& $py -m finops_app voice

# Local API (live harness loads models/provider when answering)
& $py -m uvicorn finops_app.api:app --host 127.0.0.1 --port 8000 --no-access-log

# Containers (default CMD serves API + guided UI at /ui/) and observability profile
docker compose config
docker compose up -d --build api
docker compose --profile observability up -d

# Kubernetes chart validation (requires Helm; isolated Helm 3.16.4 was used locally)
helm lint deploy/helm/finops-api
helm template finops deploy/helm/finops-api
```

For a safe offline container smoke test, use `FINOPS_HARNESS_MODE=disabled`
and `FINOPS_LIVE_SYNC=0` as documented in
[`docs/PLATFORM_INSTALLATION.md`](docs/PLATFORM_INSTALLATION.md).

**Platform documentation**

| Document | Content |
|---|---|
| [`docs/PLATFORM_ARCHITECTURE.md`](docs/PLATFORM_ARCHITECTURE.md) | Full architecture diagram, components, request lifecycle, trust boundaries, scaling and deployment topology |
| [`docs/PLATFORM_INSTALLATION.md`](docs/PLATFORM_INSTALLATION.md) | Local setup, environment variables, CLI/API/Compose/Helm launch commands, validation commands |
| [`docs/PLATFORM_DEMO.md`](docs/PLATFORM_DEMO.md) | 5–8 minute portfolio walkthrough (offline steps, API flow, observability, CI evidence) |
| [`docs/PLATFORM_OPERATIONS.md`](docs/PLATFORM_OPERATIONS.md) | Metrics, logs, spans, Grafana panels, error contract, runbook and validation procedures |
| [`docs/PLATFORM_LIMITATIONS.md`](docs/PLATFORM_LIMITATIONS.md) | Built-vs-tested status, local blockers, security/scaling limits and pre-deployment checklist |

Compatibility aliases are also available at `docs/INSTALLATION.md`,
`docs/DEMO.md`, `docs/OPERATIONS.md` and `docs/LIMITATIONS.md`; they point to
the canonical `PLATFORM_*` guides above.

**Verification status (2026-12-29 Montreal / 2026-12-30 UTC)**

- **Locally executed and verified**:
  - **175/175 offline tests OK**: 8 CI-targeted suites (117 tests) + 4 guided web suites (58 tests). Commands and per-suite counts are recorded in [`docs/PLATFORM_OPERATIONS.md`](docs/PLATFORM_OPERATIONS.md) and [`PROJECT_STATE.md`](PROJECT_STATE.md); they were not rerun for publication.
  - **Docker image + real container**: `finops-api:local` rebuilt with cached pip layers after fixing the default entrypoint; old image preserved as `finops-api:pre-ui-fix`. Default container runs as UID/GID `10001:10001`, read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`, and serves `/health/live` (`200`), `/metrics` (`200`), `/ui/` (`200`), JS/CSS assets (`200`), `/ui-api/config` (`200`) and local CSV analysis (`200`). `FINOPS_HARNESS_MODE=disabled` returns `/health/ready` `503` and `/v1/sessions` `503`; the live model harness was not started in that container smoke test.
  - **Compose observability profile**: Prometheus scraped `api:8000/metrics` (`health=up`, no error) and returned `finops_http_requests_total` series; Grafana `finops-overview` (9 panels) was provisioned, its Prometheus datasource health was `OK`, and panel-style queries returned data. Grafana external reporting/update/plugin checks were disabled for the local demo.
  - **OpenTelemetry**: a local OTLP/HTTP protobuf receiver (test-only, in an isolated Docker network) received `http.request` spans with service `finops-api`, request IDs, routes and status codes from the container.
  - **Helm v3.16.4** (isolated download, SHA-256 verified): `helm lint` passed; `helm template` rendered the default and HPA variants, with Deployment/Service/ConfigMap/HPA YAML validated by PyYAML.
  - **Local Kubernetes runtime (Docker Desktop)**: existing `finops-api:local` (`sha256:dc839abda9dc...`) deployed from the existing Helm chart on `docker-desktop` (Kubernetes `v1.34.1`) as release `finops-validate` in namespace `finops-k8s-validation`: pod `1/1 Running`, `Ready=True`, `restarts=0`, `image.pullPolicy=Never`. Startup required a pre-populated 2 GiB Hugging Face cache PVC and a test-only non-credential Secret; `FINOPS_LIVE_SYNC=0`, OTel was disabled and the provider base URL pointed to a closed local port. A loopback port-forward returned `200` for `/health/live`, `/health/ready`, `/metrics`, `/ui/`, JS/CSS and `/ui-api/config`. Test resources were removed afterward. Full commands, scope and cleanup are in [`docs/VALIDATION_2026-12-30.md`](docs/VALIDATION_2026-12-30.md).
- **Not tested / evidence limits**:
  - **Production Kubernetes / HPA scaling**: only the local Docker Desktop test above was run. The HPA could not fetch CPU metrics because `metrics-server` is not installed; the single replica was kept. No real LLM answer or end-to-end AI turn was executed from Kubernetes, so readiness and HTTP `200` are not presented as proof of one. Production ingress/TLS/auth hardening and a staging deployment remain untested.
  - **Remote GitHub Actions CI**: not triggered by a push to `finops-ai-operator` (the workflow runs on `main`/`master` pushes, pull requests or manual dispatch); its offline steps were reproduced locally. The workflow uses `contents: read` and has no LLM/AWS/Power BI/benchmark/deployment or registry-push step.
  - **Live full harness / paid services**: no paid LLM, AWS/Athena, Power BI refresh, live voice session or held-out benchmark was executed for this publication.
- **Held-out figures are descriptive only**: 39/40 released answers, 32/32 routes correct, 67/67 financial values correct, 45/54 documentary passages covered, 0 dangerous answers. These historical frozen-engine counts are recorded in [`docs/PLATFORM_LIMITATIONS.md`](docs/PLATFORM_LIMITATIONS.md), `PROJECT_STATE.md` and `EXPERIMENT_LOG.md`; they were not rerun or newly verified for publication. Independent semantic evaluation is pending and they are **not** an overall semantic success rate.

## Portfolio captures (2026-12-30 UTC)

The 14 Playwright captures are stored in [`docs/screenshots/2026-12-30-portfolio/`](docs/screenshots/2026-12-30-portfolio/), with the per-file environment/data/limitation table in its [README](docs/screenshots/2026-12-30-portfolio/README.md).

| Guided dashboard | Dashboard charts | Local observability |
|---|---|---|
| [![Guided dashboard top](docs/screenshots/2026-12-30-portfolio/07-dashboard-top.png)](docs/screenshots/2026-12-30-portfolio/06-dashboard-overview.png) | [![Dashboard charts](docs/screenshots/2026-12-30-portfolio/09-charts-panel.png)](docs/screenshots/2026-12-30-portfolio/08-dashboard-charts.png) | [![Grafana dashboard](docs/screenshots/2026-12-30-portfolio/14-grafana-dashboard.png)](docs/screenshots/2026-12-30-portfolio/14-grafana-dashboard.png) |

**Context:** captures 01-13 come from the existing **local Windows application** (`127.0.0.1:8001`), not from Kubernetes, and show the guided UI with **local simulated CSV** previews. Capture 14 comes from a temporary local Prometheus + Grafana stack fed by real HTTP `/metrics` traffic; five panels without matching traffic display `No data`. None of these captures proves a live AWS/Athena, Power BI or paid-LLM execution. No DOM was modified to fabricate a metric or success, and no secret or cloud identifier is visible.

- Guided workflow: [01-welcome-guided.png](docs/screenshots/2026-12-30-portfolio/01-welcome-guided.png), [02-period-days.png](docs/screenshots/2026-12-30-portfolio/02-period-days.png), [03-period-weeks.png](docs/screenshots/2026-12-30-portfolio/03-period-weeks.png), [04-period-months.png](docs/screenshots/2026-12-30-portfolio/04-period-months.png), [05-preview-apply.png](docs/screenshots/2026-12-30-portfolio/05-preview-apply.png)
- Simulated dashboard and charts: [06-dashboard-overview.png](docs/screenshots/2026-12-30-portfolio/06-dashboard-overview.png), [07-dashboard-top.png](docs/screenshots/2026-12-30-portfolio/07-dashboard-top.png), [08-dashboard-charts.png](docs/screenshots/2026-12-30-portfolio/08-dashboard-charts.png), [09-charts-panel.png](docs/screenshots/2026-12-30-portfolio/09-charts-panel.png)
- CFO narration, sync panel and voice interface: [10-narration-cfo.png](docs/screenshots/2026-12-30-portfolio/10-narration-cfo.png), [11-narration-fulltext.png](docs/screenshots/2026-12-30-portfolio/11-narration-fulltext.png), [12-sync-athena-powerbi.png](docs/screenshots/2026-12-30-portfolio/12-sync-athena-powerbi.png), [13-voice-conversation.png](docs/screenshots/2026-12-30-portfolio/13-voice-conversation.png)
- Observability: [14-grafana-dashboard.png](docs/screenshots/2026-12-30-portfolio/14-grafana-dashboard.png)

The sync panel reports `No live synchronization started.`, the voice view is interface-only (`Microphone off`), and local narration text was generated without an external LLM call; live voice/audio was not validated.

## 1. The business problem

Finance leaders need to understand more than the total AWS bill. They need to see **which products and business units drive costs, where actual spending diverges from budgets, and which issues deserve attention first**.

The difficulty is connecting technical cloud usage and financial data to an executive workflow that is easy to navigate and explain. CFO FinOps addresses that problem by connecting structured calculations, visual reporting, and an AI-guided conversation.

## 2. How the assistant works

The video demonstrates this sequence:

1. **Guided onboarding:** The assistant welcomes the user and explains the financial analysis process.
2. **Reporting-period selection:** The user can work by **days, weeks, or months**. Selection rules enforce valid periods, including consecutive weeks and a special first-week shutdown window.
3. **Dashboard preparation:** The assistant offers a refresh workflow. In the demonstration, the user selects **manual refresh** and is guided through Power BI before continuing.
4. **Financial walkthrough:** For the selected period, the assistant discusses cost variance by product, cost by AWS service, actual cost versus budget, and spending trends.
5. **Executive priorities:** The walkthrough draws attention to the main financial and technical cost drivers that warrant investigation.
6. **Strategic Q&A:** The user asks a final CFO-level question and receives a structured FinOps explanation focused on governance, visibility, budgeting, accountability, and business value.

### Example from the demonstration

The video selects **weeks 9 and 10** and reviews a Power BI dashboard. The narration highlights **Innovation Lab Projects** as a major product-level variance and **Amazon Bedrock** as a major service-level cost driver. It also discusses an **8.61% reported budget overrun** and identifies priorities for investigation. These are example figures from the demonstrated dataset, not a claim of savings achieved for an external customer.

### Main capabilities and their implementation

| Capability | What it does | Where to look |
|---|---|---|
| Guided analysis workflow | Walks the user through reporting periods and dashboard review | [`agent_entree_finopsrag.py`](agent_entree_finopsrag.py) |
| Financial analytics | Calculates spending, budgets, variances, and product/division comparisons | [`resolve_finops_analytics.py`](resolve_finops_analytics.py), [`finops_agent_athena.py`](finops_agent_athena.py) |
| AWS data access | Queries Athena and publishes reporting-oriented daily marts to S3 | [`build_athena_daily_marts.py`](build_athena_daily_marts.py), [`agent_entree_finopsrag.py`](agent_entree_finopsrag.py) |
| AI financial explanations | Routes financial questions and retrieves FinOps context with lexical/semantic search and reranking | [`cfo_final_router.py`](cfo_final_router.py), [`src/semantic_rag_general.py`](src/semantic_rag_general.py) |
| Executive reporting | Produces CFO summaries and supports Power BI dataset refresh workflows | [`generate_cfo_summary.py`](generate_cfo_summary.py), [`powerbi_refresh.py`](powerbi_refresh.py) |
| Testing and evaluation | Includes analytics and RAG evaluation harnesses | [`analytics_test_harness.py`](analytics_test_harness.py), [`rag_test_harness.py`](rag_test_harness.py), [`cfo_evaluation_suite.py`](cfo_evaluation_suite.py) |
| Unified agentic platform | Interactive CLI, bounded harness, period contract, reporting, voice switch and confirmation-gated operations | [`finops_app/`](finops_app/), [`__main__.py`](finops_app/__main__.py) |
| API, deployment and observability | FastAPI adapter, Docker/Compose, Prometheus/Grafana, OpenTelemetry, Helm chart and GitHub Actions | [`finops_app/api.py`](finops_app/api.py), [`finops_app/telemetry.py`](finops_app/telemetry.py), [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`deploy/`](deploy/), [`.github/workflows/finops-platform.yml`](.github/workflows/finops-platform.yml) |

## 3. System architecture

```mermaid
flowchart LR
    A[Usage, pricing and budget inputs] --> B[Python financial transformations]
    B --> C[Amazon S3 / Athena analytical layer]
    C --> D[Period and scope selection]
    D --> E[Budget variance and CFO analytics]
    E --> F[Executive summaries / Power BI]
    D --> G[AI assistant / RAG routing]
    H[FinOps reference documents] --> I[Lexical + semantic retrieval / reranking]
    I --> G
    E --> G
    G --> J[Grounded financial explanations]
```

### Engineering design

- **Separate analytics from explanation.** Financial calculations and budget comparisons remain inspectable rather than being delegated to a language model.
- **Use retrieval to ground advice.** The RAG code includes lexical retrieval, embeddings, reranking, and prompts that explicitly restrict unsupported claims.
- **Support multiple reporting scopes.** The implementation contains product-level and division-level views and daily, weekly, or monthly selection logic.
- **Make cloud destinations configurable.** Athena query-output and daily-mart S3 locations are provided through environment variables and checked before use.
- **Keep the executive interface accessible.** Power BI and generated summaries translate analytical findings into finance-facing outputs.

## 4. Technology stack

| Layer | Technologies |
|---|---|
| Cloud and queries | AWS, Amazon S3, Amazon Athena, Boto3 |
| Data engineering | Python, Pandas, SQL |
| AI / retrieval | Retrieval-augmented generation (RAG), lexical search (BM25), sentence embeddings, reranking, language-model API |
| Reporting | Microsoft Power BI |
| Platform API | FastAPI, Uvicorn, Pydantic v2, HTTPX |
| Observability | OpenTelemetry, Prometheus, Grafana, structured JSON logs |
| Deployment / CI | Docker, Docker Compose, Kubernetes, Helm, GitHub Actions |
| Infrastructure | Terraform |

## 5. Running the project

The repository supports three distinct levels, which should not be conflated:

- **Local demonstration (offline/deterministic):** local CSV data, guided web UI, CLI preview/narration and offline tests; no cloud or paid API call.
- **Original live cloud integration:** Athena/S3 analytics, model provider and Power BI workflows when the required AWS, data and Power BI configuration is supplied.
- **Container/Kubernetes validation:** local Docker/Compose and local Docker Desktop Kubernetes smoke tests (readiness/HTTP checks with `FINOPS_LIVE_SYNC=0` and offline caches); these are not a production deployment or proof of a complete live AI turn.

The live cloud workflow runs in a configured environment with AWS resources, financial data, model access and Power BI credentials where needed.

**Prerequisites:** Python 3.11, a configured AWS environment with authorized Athena/S3 resources, required input data and tables, and any model or Power BI configuration used by the selected workflow.

```bash
python -m venv .venv
# Activate the virtual environment for your shell.
python -m pip install -r requirements.txt
```

Copy the non-secret variable names from [`.env.example`](.env.example) into your local environment. Do not commit credentials.

| Environment variable | Use |
|---|---|
| `AWS_PROFILE` | AWS credentials profile, where applicable |
| `AWS_REGION` | AWS region |
| `ATHENA_DATABASE` | Athena database |
| `ATHENA_WORKGROUP` | Athena workgroup |
| `ATHENA_RESULTS_S3` | S3 destination for Athena query results |
| `DAILY_MARTS_S3_BASE` | S3 destination for published daily marts |

Power BI operations also require tenant, client, workspace and dataset settings, plus appropriate permissions. Some auxiliary scripts contain environment-specific defaults; review them before running in another account. AWS queries, model requests, downloads, and Power BI refreshes may use external services and incur costs.

With the required environment and datasets configured, the principal application entry point is:

```bash
python agent_entree_finopsrag.py
```

See [`aws_config_validation.py`](aws_config_validation.py) for early validation of required S3 destination formats. The repository's Dockerfile packages Python dependencies but does not automatically provision AWS or Power BI services.

### Agentic platform launch options

| Target | Command / entry point | Notes |
|---|---|---|
| Unified CLI | `python -m finops_app preview --mode weeks --weeks 3 4` | Offline deterministic reporting; no paid API |
| Unified chat | `python -m finops_app chat --live --mode weeks --weeks 3 4` | Explicit `--live`; loads the existing V3 harness |
| Local voice | `python -m finops_app voice` (check) / `voice --live ...` | Local Windows microphone/speakers; never runs in the API container |
| HTTP API only | `python -m uvicorn finops_app.api:app --host 127.0.0.1 --port 8000 --no-access-log` | Reads `FINOPS_*` from process/container environment; `/docs` for OpenAPI |
| Guided UI + API | `python -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log` | Serves `/ui/`, `/ui-api/*`, and the API; this is the container default CMD |
| Docker Compose | `docker compose up -d --build api` | Non-root UID 10001, read-only rootfs, runtime `.env`, named model-cache/output volumes; UI at `http://127.0.0.1:8000/ui/` |
| Observability | `docker compose --profile observability up -d` | Prometheus `:9090`, Grafana `:3000` (anonymous Viewer, demo only); validated locally against live container metrics |
| Kubernetes | `helm upgrade --install finops-api deploy/helm/finops-api --namespace finops ...` | Existing chart; local Docker Desktop runtime smoke passed (pod Ready, HTTP `200`) with a pre-populated model-cache PVC and test-only Secret. HPA metrics were not validated (`metrics-server` absent), and no real LLM call was made from Kubernetes; see [`docs/VALIDATION_2026-12-30.md`](docs/VALIDATION_2026-12-30.md) and [`deploy/helm/finops-api/README.md`](deploy/helm/finops-api/README.md) |
| Tests | `python -m unittest discover -s operator_tests -p "test_<name>.py"` | Offline; 175 tests passed in the 2026-12-29/30 validation pass (not rerun for publication); see [`docs/PLATFORM_OPERATIONS.md`](docs/PLATFORM_OPERATIONS.md) |

Platform variables (`FINOPS_AUTH_MODE`, `FINOPS_API_TOKEN`, `FINOPS_HARNESS_MODE`, `FINOPS_MAX_PENDING`, `FINOPS_TIMEOUT_SECONDS`, `FINOPS_MAX_SESSIONS`, `FINOPS_HISTORY_LIMIT`, `FINOPS_METRICS_ENABLED`, `FINOPS_OTEL_ENABLED`, `FINOPS_ALLOWED_HOSTS`, `FINOPS_LIVE_SYNC`, `OTEL_*`) are listed in [`.env.example`](.env.example) and documented in [`docs/PLATFORM_INSTALLATION.md`](docs/PLATFORM_INSTALLATION.md). Never commit a real `.env`; `.dockerignore` excludes it from images. Trusted hosts default to `127.0.0.1, localhost, api, finops-api, *.svc.cluster.local` and can be overridden with `FINOPS_ALLOWED_HOSTS`.

## 6. Code and evaluation

**Key project components:**

- Python implementation of analytics, Athena querying, retrieval, summaries and reporting integration.
- Evaluation harnesses: [`analytics_test_harness.py`](analytics_test_harness.py), [`rag_test_harness.py`](rag_test_harness.py), [`cfo_evaluation_suite.py`](cfo_evaluation_suite.py).
- Terraform definitions and a documented AWS configuration contract.
- Unified platform layer `finops_app/` (selection, unified app, harness, operations, reporting, voice, FastAPI API, telemetry) with offline tests in `operator_tests/test_unified_app.py`, `test_api.py`, `test_observability.py`, `test_deployment.py`.
- Deployment assets: `Dockerfile`, `docker-compose.yml`, `deploy/observability/` (Prometheus + Grafana provisioning/dashboard), `deploy/helm/finops-api/` (Kubernetes chart) and `.github/workflows/finops-platform.yml`.
- Original dashboard screenshot `screenshots/cfo_dashboard.png` plus 14 portfolio captures in [`docs/screenshots/2026-12-30-portfolio/`](docs/screenshots/2026-12-30-portfolio/) (context and limits above).

## 7. Environment requirements

- Cloud tables, local datasets, paths and access rights must match the intended environment.
- AI explanations are bounded by the quality and coverage of the retrieved documents; they are not an independent audit of financial accuracy.
- Some auxiliary modules still contain environment-specific configuration defaults and require review before reuse.
- Terraform provides infrastructure definitions; deployment requires the relevant AWS account and permissions.
- The application requires configured AWS, data, and reporting services to reproduce the demonstrated workflow in another environment.
- Platform sessions and conversation history are in-process memory and are not shared across replicas; the Helm chart caps replicas at one by default. `/metrics` is unauthenticated for scraping and must stay on a trusted network.
- Local validation covered 175 offline tests, a rebuilt `finops-api:local` image (default CMD API + guided UI), hardened container smoke checks, Compose Prometheus/Grafana data flow, a local OTLP/HTTP trace receiver test, Helm 3.16.4 lint/template rendering, and a local Docker Desktop Kubernetes deployment (pod Ready, HTTP 200). Production Kubernetes, HPA scaling, remote GitHub Actions, and the live full harness/paid integrations were NOT TESTED; see [`docs/VALIDATION_2026-12-30.md`](docs/VALIDATION_2026-12-30.md) and [`docs/PLATFORM_LIMITATIONS.md`](docs/PLATFORM_LIMITATIONS.md) for the evidence boundary.
- Kubernetes offline startup needs a pre-populated model-cache PVC (the image excludes model weights) and, for `FINOPS_HARNESS_MODE=live`, a non-empty client-init value for `OPENAI_API_KEY` even when the provider base URL points to a closed local port. The local test did not prove an LLM call or a complete AI turn inside Kubernetes.

## Project takeaway

**CFO FinOps combines an interactive AI assistant with AWS financial analytics and Power BI.** Its defining feature is the complete executive workflow: guide the user, select the analysis scope, review the financial evidence, explain the key findings, and support the next decision.

*Personal portfolio project by Felix Brillant.*
