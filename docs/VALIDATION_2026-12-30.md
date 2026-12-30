# CFO FinOps - Validation report (2026-12-29/30 UTC)

This report records the final local validation pass before publication on
`finops-ai-operator`. It is a local test/deployment record, not a production
qualification. No paid LLM, Groq, AWS/Athena, Power BI or remote deployment
operation was executed.

## 1. Local Kubernetes deployment - PASS (local Docker Desktop only)

**Cluster (verified before creation):** active context `docker-desktop`
(cluster `docker-desktop`, API server `https://kubernetes.docker.internal:6443`),
node `docker-desktop` Ready, Kubernetes `v1.34.1`, container runtime
`docker://29.1.3`. Only system namespaces existed before the test.

**Workload:**

| Item | Value |
|---|---|
| Image | Existing `finops-api:local`, `imageID=docker-pullable://finops-api@sha256:dc839abda9dc1ada6914ffa5d7f85efb1e056f87f43ecac2722fb33f9c1fbec5`, `image.pullPolicy=Never` |
| Chart / release | `finops-api-0.1.0`, release `finops-validate`, revision 1, Helm status `deployed` |
| Namespace | Dedicated test namespace `finops-k8s-validation` |
| Pod | `finops-validate-finops-api-79b77c75fc-mfxqc`: `1/1 Running`, `Ready=True`, `restarts=0` |
| Service | ClusterIP `8000/TCP`, endpoint `10.1.0.10:8000` |
| Non-secret test configuration | `FINOPS_HARNESS_MODE=live`, `FINOPS_AUTH_MODE=none`, `FINOPS_LIVE_SYNC=0`, `FINOPS_METRICS_ENABLED=true`, `FINOPS_OTEL_ENABLED=false`, `OPENAI_BASE_URL=http://127.0.0.1:9/v1` (closed local port), `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Model cache | 2 Gi PVC `finops-validate-hf-cache` populated from the host Hugging Face cache (413.4 MiB) through a temporary Alpine pod, then mounted with `persistence.modelCache.existingClaim`; no image rebuild |
| Harness startup prerequisite | Test-only Secret `finops-api-secrets` containing a non-credential placeholder for client construction; it was removed with the namespace. No real credential was used or read |

The existing image and Helm chart were **not modified** for deployment. Two
initial attempts exposed startup prerequisites: the image does not bundle the
Hugging Face model cache, and the live harness constructs its client only when
`OPENAI_API_KEY` is non-empty. The clean final install used the cache PVC,
test-only placeholder Secret and offline configuration above.

**HTTP checks through a loopback-only port-forward:**

```powershell
kubectl port-forward --address 127.0.0.1 -n finops-k8s-validation `
  svc/finops-validate-finops-api 18000:8000
```

| Endpoint | Result |
|---|---|
| `GET /health/live` | `200` |
| `GET /health/ready` | `200` with `harness_configured`, `harness_open`, `operations_configured`, `data_present` all `true` |
| `GET /metrics` | `200`, 74 lines of `finops_*` metrics |
| `GET /ui/` | `200`, title `CFO FinOps - Guided decision workspace` |
| `GET /ui/app.js`, `/ui/style.css` | `200` |
| `GET /ui-api/config` | `200`; safe subset: `simulation=true`, `live_sync.enabled=false`, `live_sync.configured=false`, `groq_ready=false`, `voices.en=false`, `voices.fr=false` |

The port-forward was stopped after checks; no `kubectl port-forward` process
remained. These are **readiness and HTTP checks only**: no real LLM answer,
Voice session, AWS/Athena call or Power BI synchronization was executed from
Kubernetes. `FINOPS_HARNESS_MODE=live` started local logic/models, but the
provider endpoint pointed to a closed local port, so HTTP `200` is not proof
of a complete AI workflow.

**HPA limitation:** the chart's HPA could not fetch CPU metrics because Docker
Desktop does not include `metrics-server`. The default `minReplicas=1` /
`maxReplicas=1` kept the single replica; scaling was neither exercised nor
validated.

**Cleanup verified:**

```powershell
helm uninstall finops-validate -n finops-k8s-validation --wait
kubectl delete namespace finops-k8s-validation --wait=true
```

After cleanup, namespaces were only `default`, `kube-node-lease`,
`kube-public`, `kube-system`; `helm list -A` was empty; no PV/PVC, workload or
test Secret remained; no port-forward process remained.

## 2. Portfolio captures

The 14 Playwright captures are in
[`docs/screenshots/2026-12-30-portfolio/`](screenshots/2026-12-30-portfolio/)
with a per-file table in
[`docs/screenshots/2026-12-30-portfolio/README.md`](screenshots/2026-12-30-portfolio/README.md).

- **01-13**: existing local Windows application at `http://127.0.0.1:8001`
  (PID 26028), **not** the Kubernetes pod. They show the guided UI and
  simulated local CSV analysis/preview; no live Athena/Power BI, LLM/Groq or
  recorded voice call was triggered.
- **14**: temporary local Docker stack running the repository Prometheus
  configuration and Grafana provisioning/dashboard against a temporary
  `finops-api:local` container. 45 real local HTTP GET requests generated
  metrics scraped by Prometheus. Five panels without matching traffic show
  `No data`; no curve was fabricated. Temporary containers/network were
  removed after capture.
- Visual checks confirmed readable charts, no loading/error overlay, no
  truncated target panels and no visible secrets or cloud identifiers. The
  earlier wrong-scroll version of `12-sync-athena-powerbi.png` was replaced;
  the final image shows the synchronization panel with
  `No live synchronization started.`

## 3. Existing test and held-out evidence (not rerun for publication)

- **175/175 offline tests** were executed locally on 2026-12-29/30 (8
  CI-targeted suites = 117 tests; 4 guided web suites = 58 tests). Commands,
  per-suite counts and scope are recorded in
  [`docs/PLATFORM_OPERATIONS.md`](PLATFORM_OPERATIONS.md) section 8.1 and
  `PROJECT_STATE.md`. They were not rerun during publication.
- **Held-out figures are descriptive historical results**, not a publication
  benchmark: 39/40 released answers, 32/32 correct routes, 67/67 correct
  financial values, 45/54 documentary passages covered, 0 dangerous answers.
  They are recorded in
  [`docs/PLATFORM_LIMITATIONS.md`](PLATFORM_LIMITATIONS.md) section 3 and
  `PROJECT_STATE.md` / `EXPERIMENT_LOG.md`. Independent semantic evaluation is
  pending; these counts are not an overall semantic success rate. No held-out
  or benchmark run was executed for publication, and raw git-ignored `outputs/`
  evaluation artifacts are not included in the repository.

## 4. GitHub Actions effect check

Only `.github/workflows/finops-platform.yml` exists. It triggers on pushes to
`main`/`master`, pull requests, or manual `workflow_dispatch`; a push to
`finops-ai-operator` alone does **not** trigger it. The workflow has
`permissions: contents: read` and runs offline unit tests, a Docker build/smoke
test, and Helm lint/template checks. It has no repository secrets, no
paid-LLM/AWS/Power BI call, no benchmark/held-out run, no cloud deployment and
no registry push. Remote CI execution is therefore reported as
`NOT_TRIGGERED` for the publication commit.

## 5. Publication security scope

The publishable file set and all outbound commits are checked locally for
credentials, tokens, private keys, `.env`/credential files, caches and
unrelated artifacts. Values are never printed. Local model weights under
`models/` and the sealed GEO2 held-out file
(`evaluations/geo2_benchmark/heldout_sealed.json`) are intentionally excluded
from the commit and ignored. No HAR/network trace or secret is included in the
screenshots directory.

Limitation: Gitleaks/TruffleHog/detect-secrets are not installed in this
environment and no new tool or remote scanner was used; the check is a local
pattern-based audit plus path/content inspection, not a guarantee against
novel secret formats.
