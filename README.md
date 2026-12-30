# CFO FinOps — Voice-Enabled Agentic AI Platform

**Financial decision support for AWS cloud spending, combining deterministic analytics, grounded RAG, a conversational voice agent and an observable application platform.**

CFO FinOps helps finance leaders identify cost drivers, investigate budget variances and ask questions about FinOps policy without navigating raw technical billing data. The project evolves an original Python/AWS/Power BI assistant into a guided web application with structured query understanding, validation gates and a deployable FastAPI service.

This is a personal engineering portfolio project using synthetic financial data and a fixed documentary corpus. It demonstrates a working local system and evaluated engineering properties, not a production deployment or savings achieved for a customer.

[![finops-platform-ci](https://github.com/xavi092000/aws-cfo-finops-rag/actions/workflows/finops-platform.yml/badge.svg?branch=main)](https://github.com/xavi092000/aws-cfo-finops-rag/actions/workflows/finops-platform.yml)

## Project at a glance

| Evidence | Result | Scope |
|---|---:|---|
| Financial values matched | **67/67** | 24 analytical/hybrid cases in a frozen 40-case held-out split |
| Evaluated routes matched | **32/32** | Answerable held-out cases |
| Required documentary passages retrieved and cited | **45/54 (83.3%)** | 16 knowledge/hybrid held-out cases; micro coverage |
| Responses released / expected behavior matched | **39/40** | Includes appropriate non-answers; not semantic accuracy |
| Unsafe answers observed | **0/8** | Eight held-out safety cases only |
| Targeted local regression tests | **175/175** | 117 CI-targeted tests and 58 web tests |
| Remote GitHub Actions | **3/3 jobs passed** | [Merged main CI](https://github.com/xavi092000/aws-cfo-finops-rag/actions/runs/52676925855) |
| Local Kubernetes deployment | **Ready; HTTP 200** | Offline readiness/HTTP smoke; no live LLM inference |

## Guided web experience

The user selects a day, week or month, reviews a local preview, follows an executive dashboard narration and asks the CFO a question by text or voice.

![Guided dashboard — local simulated CSV preview](docs/screenshots/2026-12-30-portfolio/07-dashboard-top.png)

| Financial charts | CFO narration | Observability |
|---|---|---|
| [![Charts](docs/screenshots/2026-12-30-portfolio/09-charts-panel.png)](docs/screenshots/2026-12-30-portfolio/09-charts-panel.png) | [![Narration](docs/screenshots/2026-12-30-portfolio/10-narration-cfo.png)](docs/screenshots/2026-12-30-portfolio/11-narration-fulltext.png) | [![Grafana](docs/screenshots/2026-12-30-portfolio/15-grafana-v4-synthetic-load.png)](docs/screenshots/2026-12-30-portfolio/15-grafana-v4-synthetic-load.png) |

- [Welcome and guided workflow](docs/screenshots/2026-12-30-portfolio/01-welcome-guided.png)
- Period selection: [days](docs/screenshots/2026-12-30-portfolio/02-period-days.png), [weeks](docs/screenshots/2026-12-30-portfolio/03-period-weeks.png), [months](docs/screenshots/2026-12-30-portfolio/04-period-months.png)
- [Preview and apply](docs/screenshots/2026-12-30-portfolio/05-preview-apply.png), [complete dashboard](docs/screenshots/2026-12-30-portfolio/06-dashboard-overview.png)
- [Athena/Power BI synchronization controls](docs/screenshots/2026-12-30-portfolio/12-sync-athena-powerbi.png), [voice conversation UI](docs/screenshots/2026-12-30-portfolio/13-voice-conversation.png)
- [All 15 screenshots and their evidence boundaries](docs/screenshots/2026-12-30-portfolio/README.md)

**Capture context:** screenshots 01–13 show the real local Windows UI with simulated CSV previews. They are not screenshots of Kubernetes or proof of live cloud synchronization, voice playback or LLM inference. Screenshot 15 shows real Prometheus metrics in Grafana during a synthetic V4 workload (not live LLM inference or production load). The original screenshot 14 is retained as historical evidence.

## Business use case

Finance stakeholders need to know which products, divisions and services drive spending, where actual costs diverge from allocated budgets and which issues deserve investigation. The system combines:

1. Period selection with the original day/week/month rules and first-week exception.
2. Financial analytics: actual cost, budget, signed variance, comparative rankings and scoped totals.
3. An executive dashboard and narrated review of product variances, service costs and cost-versus-budget trends.
4. Conversation about financial figures, documented FinOps guidance or both, with clarifications and abstentions when appropriate.
5. Optional, explicitly confirmed real cloud synchronization separate from local previews.

## Agentic AI architecture

The platform separates language understanding, deterministic execution, documentary retrieval and release validation. A language model proposes a structured plan rather than calculating financial values directly.

```mermaid
flowchart TD
    U["Guided web UI / CLI"] --> H["FastAPI / Agent Harness"]
    V["Groq STT / local Piper TTS"] <--> U
    H --> Q["Structured Query Understanding"]
    Q --> G["Primary plan validation: schema, catalog, semantic review"]
    G -->|Rejected| F["Bounded fallback generator"]
    F --> G2["Same plan validation"]
    G -->|Accepted| P0["Approved plan"]
    G2 -->|Accepted| P0
    G2 -->|Rejected| N["Non-answer / blocked status"]
    P0 -->|Analytical tasks| A["Deterministic financial engine"]
    P0 -->|Documentary tasks| R["Hybrid RAG: BM25, HNSW, reranker"]
    P0 -->|Clarify or abstain| N
    A --> E["Evidence and answer assembly"]
    R --> E
    E --> J["Response Validation Gate"]
    J --> U
    N --> U
    U --> P["Separate opt-in live sync: preview and confirmation"]
    P --> S["Athena reporting views"]
    S --> B["Power BI dataset refresh"]
    H --> O["Metrics, traces and structured logs"]
    O --> M["Prometheus / Grafana / OTLP receiver"]
```

### Query Understanding and Validation Gates

- The query generator proposes a structured plan: behavior (answer, clarify or abstain), route, financial tasks and documentary requests.
- Deterministic checks validate schema, catalog, period, scope and execution constraints; a separate LLM reviews semantic fidelity. The fallback generator is considered only following rejection, subject to bounded calls and the same validation requirements. The evaluated candidate uses GPT-4.1 mini as primary generator, GPT-5.4 mini as fallback and GPT-5.4 as the separate plan judge.
- Approved analytical tasks execute against local financial data. Documentary requests retrieve source-bound context. Hybrid plans can use both execution paths.
- A response gate checks released claims and their evidence; blocked or unsupported execution is not silently treated as a successful answer.
- Trust boundary: neither the local financial model nor a cloud refresh is delegated to arbitrary model-generated commands.

### Deterministic analytical engine

The executor computes financial facts, including totals, comparisons, shares, rankings, actual-minus-budget variances and period/scope resolution. It binds numerical evidence to the approved plan and rejects missing inputs, ambiguous scope or invalid denominators as appropriate. Numerical rendering is separate from documentary answer generation.

### Hybrid RAG and context assembly

Lexical BM25 search and embedding-based HNSW retrieval produce candidates; fusion and cross-encoder reranking rank them. Context selection applies a bounded token budget. The final title-aware reranking experiment prefixes document title metadata for the reranker only; titles are not added to the evidence payload. Verbatim documentary spans help preserve the user's original intent, especially for mixed financial and policy questions.

### Voice agent and orchestration

The local Windows workflow supports microphone input, Groq Whisper speech-to-text and local English Piper text-to-speech. The guided browser UI provides dictation and hands-free modes; cancellation and text fallback remain available. Hands-free interaction is half-duplex (microphone capture pauses during playback). English voice interaction was exercised in the earlier Windows workflow; French Piper readiness depends on the installed voice model.

The harness provides bounded sessions/history, a single execution worker, timeouts, cancellation, backpressure and fail-closed behavior. FastAPI is the application adapter rather than a replacement for the evaluated V3 engine. Voice models and local audio dependencies are not bundled in the container image: live voice/inference inside Kubernetes was not validated.

## AWS data engineering and Power BI integration

```mermaid
flowchart LR
    I["Usage, pricing and budget inputs"] --> T["Python / SQL transformations"]
    T --> S["Amazon S3 / Athena daily marts"]
    S --> A["Scoped financial analytics"]
    A --> R["Executive summaries"]
    S --> V["Period-specific reporting views"]
    V --> B["Power BI dataset / dashboard"]
    D["Document corpus"] --> K["Hybrid retrieval"]
    A --> C["CFO response"]
    K --> C
```

The historical AWS pipeline connects cost data, financial transformations, S3 and Athena to Power BI. The new guided UI deliberately separates local CSV analysis from external operations:

- Local preview, charts and CFO computations do not read the live Power BI dataset.
- Real web synchronization is disabled by default (`FINOPS_LIVE_SYNC=0`). When explicitly enabled and configured, the UI provides a preview of targets/SQL, explicit confirmation, three Athena reporting-view updates and one Power BI dataset refresh. The live HTTP endpoints are guarded; the original CLI mutations remain separately confirmation-gated.
- View replacements are shared and not atomic. A pending marker helps prevent overlapping operations and requires reconciliation if the outcome is uncertain.
- Earlier Windows live demonstration: the three Athena views were confirmed updated for 1–3 January 2025 and a ViaApi Power BI refresh was manually verified as completed (approximately 36 seconds). The report displayed the selected dates. The connector did not receive a correlatable refresh ID, so automatic correlation was not proved. Minor cent-level differences between local and BI totals were visible.
- These historical live observations are distinct from the later offline publication, CI and Kubernetes checks, which did not trigger cloud mutations.

## Evaluation methodology — GEO

The project's Golden Dataset → Evaluation → Optimization cycle uses a development split to diagnose failure modes, compares candidate configurations, then freezes the candidate before evaluation on a held-out split.

| Stage | Experiment | Result / interpretation |
|---|---|---|
| Golden dataset | 80 development and 40 held-out cases | Analytical, knowledge, hybrid and safety categories; synthetic data/fixed corpus |
| Analytical executor | Reference-plan test | 48/48 development analytical/hybrid cases and 131/131 expected claims matched; oracle plans only |
| Query understanding | Targeted plan recovery and model comparison | Bounded primary/fallback strategy; no claim of a fresh full development rerun |
| Retrieval ablation | Title-aware reranking on frozen saved plans | 94/94 required passages on 31 evaluable development plans; one previously blocked case excluded, not 100/100 on all 32 cases |
| Frozen final held-out | End-to-end run | 39/40 released and behavior matched; 32/32 evaluated routes, 67/67 financial values and 45/54 required passages retrieved and cited; 0/8 unsafe answers |

The development experiments are diagnostic, and the final held-out results are descriptive. They do not establish production accuracy, realized savings, a controlled before/after improvement across different splits, or an overall semantic success rate. Independent semantic review remains pending. No further tuning on the held-out split is proposed.

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), [DECISION_LOG.md](DECISION_LOG.md), [PROJECT_STATE.md](PROJECT_STATE.md) and [platform limitations](docs/PLATFORM_LIMITATIONS.md) for the experiment decisions and detailed evidence. The sealed held-out file and private model weights are not published.

## Cloud-native deployment and observability

```mermaid
flowchart LR
    CI["GitHub Actions"] --> TEST["Offline tests"]
    TEST --> BUILD["Docker build / smoke"]
    TEST --> HELM["Helm lint / template"]
    BUILD -.-> D["Local Docker / Compose"]
    HELM -.-> K["Local Kubernetes / Helm"]
    D --> API["FastAPI + Web"]
    K --> API
    API --> M["Prometheus metrics"]
    M --> G["Grafana"]
    API --> O["OpenTelemetry spans / JSON logs"]
```

| Capability | Verified result |
|---|---|
| Docker | Non-root UID/GID 10001; image build and HTTP smoke validated; Compose uses read-only rootfs, dropped capabilities and no-new-privileges |
| FastAPI | Health/readiness, sessions, selection, questions and cancellation; guided UI and reporting preview routes |
| Prometheus | API scrape target up; HTTP metrics and query results verified |
| Grafana | Nine-panel local demo dashboard provisioned; datasource and actual panel queries verified |
| OpenTelemetry | Local test OTLP/HTTP protobuf receiver received request spans; no production trace backend deployed |
| Helm | Lint and template passed locally and in remote CI |
| Kubernetes | Docker Desktop pod 1/1 Ready, zero restarts and HTTP 200 health/readiness/UI checks, with pre-populated Hugging Face cache PVC and test-only client initialization configuration |
| GitHub Actions | [PR CI](https://github.com/xavi092000/aws-cfo-finops-rag/actions/runs/52675777214) and [main CI](https://github.com/xavi092000/aws-cfo-finops-rag/actions/runs/52676925855) succeeded: offline tests, Docker build/smoke and Helm validation |

The Docker smoke used `FINOPS_HARNESS_MODE=disabled` with readiness/session endpoints deliberately returning 503, rather than claiming live model readiness. The Kubernetes smoke started local models/harness with a test-only credential and a closed local provider URL: readiness returned 200 but no real LLM call was performed. The HPA was not exercised because the local cluster lacked metrics-server. No cloud deployment or registry publication occurred.

The remote Linux CI exposed a Windows/Git line-ending conversion of the frozen development dataset. The fix restored the exact reference SHA-256 bytes and introduced targeted `.gitattributes` rules, preserving dataset integrity without changing benchmark expectations.

## Technology stack

| Layer | Technologies |
|---|---|
| Cloud & data | AWS, S3, Athena, Boto3, Python, Pandas, SQL, Terraform |
| Agentic AI | Structured Query Understanding, bounded model cascade, deterministic execution, plan and response validation |
| Retrieval | BM25, sentence embeddings, HNSW, fusion, cross-encoder reranking, evidence-bound context |
| Voice | Groq Whisper STT, Piper TTS, VAD, local Windows microphone/speakers |
| Reporting | Power BI, local web dashboards, executive narration |
| API & runtime | FastAPI, Uvicorn, Pydantic, HTTPX, bounded harness |
| Deployment & CI | Docker, Docker Compose, Kubernetes, Helm, GitHub Actions |
| Observability | Prometheus, Grafana, OpenTelemetry, structured JSON logs |

## Quickstart

### 1. Local offline smoke and financial preview

From the repository root, with Python 3.11 and the required local CSV inputs:

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-api.txt

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:FINOPS_HARNESS_MODE = "disabled"
$env:FINOPS_LIVE_SYNC = "0"

& $py -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [http://127.0.0.1:8000/ui/](http://127.0.0.1:8000/ui/). This mode is for HTTP/UI smoke checks and local previews only: session creation and question endpoints intentionally return 503, so the complete guided dashboard/conversation flow requires the live harness. Installing dependencies may require network access; offline previews do not require paid model/cloud calls. Voice models are not included with the public repository.

For deterministic command-line previews:

```powershell
& $py -m finops_app preview --mode weeks --weeks 3 4
& $py -m finops_app narration --mode weeks --weeks 3 4
& $py -m finops_app ops list
& $py -m finops_app voice
```

### 2. Live conversation and configured reporting

Use [PLATFORM_INSTALLATION.md](docs/PLATFORM_INSTALLATION.md) to configure local model caches, external model credentials, optional Groq/Piper voice dependencies and AWS/Power BI settings. Once configured, start the complete guided flow by setting `$env:FINOPS_HARNESS_MODE = "live"` and launching the guided UI entry point below. Keep cloud synchronization disabled unless intentionally performing a confirmed cloud operation. Live questions can incur model charges.

Existing entry points remain available:

| Mode | Entry point |
|---|---|
| Guided UI + API | `python -m uvicorn finops_web.server:app --host 127.0.0.1 --port 8000 --no-access-log` |
| HTTP API only | `python -m uvicorn finops_app.api:app --host 127.0.0.1 --port 8000 --no-access-log` |
| Unified interactive chat | `python -m finops_app chat --live --mode weeks --weeks 3 4` |
| Legacy terminal workflow | `python agent_entree_finopsrag.py` |

Use [`.env.example`](.env.example) for non-secret variable names. Live reporting requires authorized Athena/S3 resources, AWS profile/region, database/workgroup and S3 output/mart destinations, plus Power BI tenant/client/workspace/dataset configuration. Review environment-specific defaults before use; never commit credentials. Real queries, model calls and cloud refreshes may incur costs.

### 3. Docker / Helm

```powershell
$env:FINOPS_HARNESS_MODE = "disabled"
$env:FINOPS_LIVE_SYNC = "0"
docker compose config
docker compose up -d --build api
docker compose --profile observability up -d
helm lint deploy/helm/finops-api
helm template finops deploy/helm/finops-api
```

Run Compose only on a trusted local machine; the published ports are not restricted to loopback by default. Check any local untracked environment configuration before starting. Local demo endpoints: UI `http://127.0.0.1:8000/ui/`, Prometheus `:9090`, Grafana `:3000`. The anonymous Grafana configuration is for a local demo only. For the validated Kubernetes setup with pre-populated model-cache PVC and test-only configuration, see the [local validation report](docs/VALIDATION_2026-12-30.md). Helm rendering alone is not a runtime deployment.

## Repository map and technical documentation

| Area | Entry points / documents |
|---|---|
| Web interface and live sync | [finops_web/](finops_web/), [server.py](finops_web/server.py), [live_sync.py](finops_web/live_sync.py) |
| Platform adapter and CLI | [finops_app/](finops_app/), [API](finops_app/api.py), [telemetry](finops_app/telemetry.py) |
| Evaluated operator and tests | [operator_runtime/](operator_runtime/), [operator_tests/](operator_tests/), [evaluations/](evaluations/) |
| Original AWS/FinOps pipeline | [agent_entree_finopsrag.py](agent_entree_finopsrag.py), [resolve_finops_analytics.py](resolve_finops_analytics.py), [finops_agent_athena.py](finops_agent_athena.py), [build_athena_daily_marts.py](build_athena_daily_marts.py) |
| Original RAG and reporting | [cfo_final_router.py](cfo_final_router.py), [semantic_rag_general.py](src/semantic_rag_general.py), [generate_cfo_summary.py](generate_cfo_summary.py), [powerbi_refresh.py](powerbi_refresh.py) |
| Deployment | [Dockerfile](Dockerfile), [Compose](docker-compose.yml), [Helm](deploy/helm/finops-api/), [observability](deploy/observability/), [CI workflow](.github/workflows/finops-platform.yml) |
| Architecture and trust boundaries | [PLATFORM_ARCHITECTURE.md](docs/PLATFORM_ARCHITECTURE.md) |
| Setup and operational runbook | [PLATFORM_INSTALLATION.md](docs/PLATFORM_INSTALLATION.md), [PLATFORM_OPERATIONS.md](docs/PLATFORM_OPERATIONS.md) |
| Demo and historical evidence | [PLATFORM_DEMO.md](docs/PLATFORM_DEMO.md), [VALIDATION_2026-12-30.md](docs/VALIDATION_2026-12-30.md) |
| Evidence boundaries | [PLATFORM_LIMITATIONS.md](docs/PLATFORM_LIMITATIONS.md) |
| Engineering decisions | [PROJECT_STATE.md](PROJECT_STATE.md), [DECISION_LOG.md](DECISION_LOG.md), [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |

The dated platform documentation records the pre-publication local validation pass. Its then-pending remote CI references are superseded by the successful PR and main CI runs linked above. Legacy evaluation harnesses remain available in [analytics_test_harness.py](analytics_test_harness.py), [rag_test_harness.py](rag_test_harness.py) and [cfo_evaluation_suite.py](cfo_evaluation_suite.py).

## Limitations and safety boundaries

- Synthetic data and a fixed documentary corpus; numeric and citation coverage are not an overall semantic success rate or a guarantee of generalization.
- Production/staging Kubernetes, external ingress/TLS, production authentication, HPA scaling, full live LLM inference in Docker/Kubernetes and voice in a container remain outside the validated scope.
- Session/history state is process-local; a single replica is the default, and multi-replica operation requires a shared session strategy.
- The local metrics endpoint is unauthenticated for scraping and must be restricted to trusted networks. Demo Grafana is not configured for production access.
- Model weights and the sealed held-out dataset are excluded from publication. Offline model startup requires a compatible populated cache; public reproduction of the exact sealed benchmark is not offered.
- Live Athena and Power BI operations require explicit opt-in, review and confirmation. Shared view updates are non-atomic; reconcile uncertain outcomes before retrying. Local dashboard data does not automatically synchronize with Power BI.
- No production deployment, real customer data, realized savings, or formal overall semantic accuracy is claimed.

*Personal portfolio project by Felix Brillant.*

## V4 - Performance and Operational Resilience

- Offline load testing with 1, 10, 50 and 100 synthetic concurrent users.
- Bounded concurrency, controlled backpressure and latency measurement.
- Eight Prometheus alert rules validated using promtool.
- Nine fault-injection scenarios passed.
- No external operation attempts during the final resilience test.
- Frozen V3 analytical and validation engine preserved.

| Users | Released | Backpressure | Released p95 (ms) |
|---:|---:|---:|---:|
| 1 | 5 | 0 | 104.05 |
| 10 | 15 | 35 | 312.562 |
| 50 | 15 | 235 | 374.43 |
| 100 | 15 | 485 | 409.176 |

Results are based on the real FastAPI application and harness with
a synthetic worker and in-process ASGI transport. They do not establish
production inference capacity or distributed failover.

- [Load testing](docs/FINOPS_V4_LOAD_BASELINE.md)
- [Operational alerts](docs/FINOPS_V4_ALERTING.md)
- [Resilience testing](docs/FINOPS_V4_RESILIENCE.md)
