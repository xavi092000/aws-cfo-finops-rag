# finops-api Helm chart

Deploys the FinOps Agentic Platform FastAPI service with a non-root,
read-only-root-filesystem pod, ConfigMap-driven configuration, Secret
references, probes, resource requests/limits and an optional HPA.

## Install

```powershell
kubectl create namespace finops
kubectl -n finops create secret generic finops-api-secrets `
  --from-literal=FINOPS_API_TOKEN='<token>' `
  --from-literal=OPENAI_API_KEY='<key>'
helm upgrade --install finops-api deploy/helm/finops-api `
  --namespace finops --set image.repository=<registry>/finops-api --set image.tag=<tag>
```

The Secret may also carry optional Power BI keys (`TENANT_ID`, `CLIENT_ID`,
`CLIENT_SECRET`, `WORKSPACE_ID`, `DATASET_ID`). No credential is stored in
`values.yaml` or the ConfigMap.

## Session and HPA caveat

- Sessions and conversation history are stored **in process memory** by
  `finops_app.harness.Harness`; they are **not shared across replicas**.
- The chart configures `Service.spec.sessionAffinity: ClientIP` and an
  `autoscaling/v2` HPA because CPU pressure can scale request handling.
  ClientIP affinity is only a coarse routing hint: it does not share memory,
  session IDs created on pod A are unknown on pod B, and pod restarts or
  scale-in lose in-memory sessions. Behind a shared proxy, all traffic can
  collapse to one client IP.
- For strict session continuity, set `autoscaling.maxReplicas=1` (or
  `autoscaling.enabled=false`) until a shared session store is implemented.
  Do not describe this deployment as multi-replica session-safe.
- `/metrics` has no bearer auth so Prometheus can scrape it inside the
  cluster. Keep the Service internal or restrict it with a NetworkPolicy.

## Model cache and offline mode

The image excludes `models/` and `outputs/`. Configure
`persistence.modelCache.existingClaim` with a pre-populated Hugging Face cache
PVC when running offline; otherwise the pod uses an `emptyDir` and needs model
access according to its deployment environment.
