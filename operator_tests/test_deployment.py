"""Phase 3-5 static contract tests for Docker, observability stack, Helm and CI.

These tests validate repository artifacts without Docker/Helm/Kubernetes
execution; those commands are run by the CI workflow when available.
"""
import json
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def load_yaml(rel):
    return yaml.safe_load(read(rel))


class DockerArtifactsTests(unittest.TestCase):
    def test_dockerfile_hardening_and_runtime_contract(self):
        text = read("Dockerfile")
        self.assertIn("FROM python:3.11-slim", text)
        users = re.findall(r"(?mi)^USER\s+(\S+)\s*$", text)
        self.assertTrue(users, "Dockerfile must declare a non-root USER")
        self.assertNotIn(users[-1].lower(), {"root", "0", "0:0"})
        uid = users[-1].split(":")[0]
        self.assertEqual(uid, "10001")
        self.assertIn("HEALTHCHECK", text)
        self.assertIn("/health/live", text)
        self.assertIn("EXPOSE 8000", text)
        cmd = re.search(r"(?ms)^CMD\s+(\[.*?\])\s*$", text)
        self.assertIsNotNone(cmd)
        argv = json.loads(cmd.group(1))
        self.assertIn("uvicorn", argv)
        self.assertIn("finops_web.server:app", argv)
        self.assertIn("--workers", argv)
        self.assertEqual(argv[argv.index("--workers") + 1], "1")
        self.assertIn("--no-access-log", argv)
        self.assertIn("requirements-api.txt", text)
        self.assertIn("download.pytorch.org/whl/cpu", text)
        self.assertIn("--chown=", text)
        self.assertIn("HF_HOME=/cache/huggingface", text)
        self.assertNotIn("agent_entree_finopsrag.py", text)
        self.assertNotIn("--privileged", text)
        self.assertNotRegex(text, r"(?mi)^\s*(COPY|ADD)\s+[^\n]*\.env\b")
        self.assertNotIn("requirements.txt", text.replace("requirements-api.txt", ""))

    def test_dockerignore_excludes_secrets_state_and_models(self):
        lines = [line.strip() for line in read(".dockerignore").splitlines()
                 if line.strip() and not line.strip().startswith("#")]
        for required in (".env", ".env.*", ".git", ".venv*", "models", "outputs",
                         "**/__pycache__", "**/*.pyc", "screenshots",
                         "files_for_chatgpt"):
            self.assertIn(required, lines)
        negations = [line for line in lines if line.startswith("!")]
        self.assertEqual(negations, ["!.env.example"])
        self.assertIn("*.pem", lines)
        self.assertIn("*.key", lines)

    def test_compose_single_container_hardening_and_volumes(self):
        compose = load_yaml("docker-compose.yml")
        api = compose["services"]["api"]
        self.assertEqual(api["build"]["context"], ".")
        self.assertEqual(api["user"], "10001:10001")
        self.assertTrue(api["read_only"])
        self.assertIn("ALL", api["cap_drop"])
        self.assertIn("no-new-privileges:true", api["security_opt"])
        self.assertNotIn("privileged", api)
        self.assertNotIn("devices", api)
        self.assertNotIn("/dev/snd", json.dumps(compose))
        self.assertNotIn("audio", json.dumps(compose).lower())
        env_files = api["env_file"]
        env_file = env_files[0] if isinstance(env_files, list) else env_files
        self.assertEqual(env_file["path"], ".env")
        self.assertIs(env_file["required"], False)
        health = " ".join(api["healthcheck"]["test"])
        self.assertIn("/health/live", health)
        volumes = " ".join(api["volumes"])
        self.assertIn("finops-hf-cache:/cache/huggingface", volumes)
        self.assertIn("finops-outputs:/app/outputs", volumes)
        self.assertIn("./models:/app/models:ro", volumes)
        self.assertIn("./data:/app/data:ro", volumes)
        env = api["environment"]
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(env["FINOPS_ROOT"], "/app")
        self.assertEqual(env["FINOPS_HARNESS_MODE"], "${FINOPS_HARNESS_MODE:-live}")
        self.assertEqual(api["stop_grace_period"], "20s")
        self.assertIn("api", compose["services"]["prometheus"]["depends_on"])
        self.assertIn("prometheus", compose["services"]["grafana"]["depends_on"])

    def test_compose_observability_profile(self):
        compose = load_yaml("docker-compose.yml")
        services = compose["services"]
        for name in ("prometheus", "grafana"):
            self.assertIn(name, services)
            self.assertIn("observability", services[name]["profiles"])
        prom = services["prometheus"]
        self.assertTrue(any("/etc/prometheus/prometheus.yml" in v and v.endswith(":ro")
                            for v in prom["volumes"]))
        grafana = services["grafana"]
        self.assertTrue(any("/etc/grafana/provisioning" in v for v in grafana["volumes"]))
        self.assertTrue(any("/var/lib/grafana/dashboards" in v for v in grafana["volumes"]))
        self.assertEqual(grafana["environment"]["GF_AUTH_ANONYMOUS_ENABLED"], "true")
        self.assertNotIn("GF_SECURITY_ADMIN_PASSWORD", grafana["environment"])

    def test_requirements_split_and_env_example(self):
        api = read("requirements-api.txt")
        api_lines = [line.strip().lower() for line in api.splitlines()
                     if line.strip() and not line.strip().startswith("#")]
        api_requirements = "\n".join(api_lines)
        for token in ("fastapi", "uvicorn", "prometheus-client", "opentelemetry-sdk",
                      "opentelemetry-exporter-otlp-proto-http", "sentence-transformers",
                      "pandas", "openai", "pydantic"):
            self.assertIn(token, api_requirements)
        for local_only in ("piper-tts", "sounddevice"):
            self.assertNotIn(local_only, api_requirements)
        ci = read("requirements-ci.txt")
        ci_lines = [line.strip() for line in ci.splitlines()
                    if line.strip() and not line.strip().startswith("#")]
        ci_requirements = "\n".join(ci_lines)
        self.assertNotIn("torch", ci_requirements.lower())
        self.assertNotIn("sentence-transformers", ci_requirements.lower())
        for token in ("fastapi", "httpx", "pandas", "PyYAML", "prometheus-client",
                      "opentelemetry-sdk"):
            self.assertIn(token, ci_requirements)
        env_example = read(".env.example")
        for name in ("FINOPS_AUTH_MODE", "FINOPS_API_TOKEN", "FINOPS_HARNESS_MODE",
                     "FINOPS_MAX_PENDING", "FINOPS_TIMEOUT_SECONDS", "FINOPS_MAX_SESSIONS",
                     "FINOPS_METRICS_ENABLED", "FINOPS_OTEL_ENABLED",
                     "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_SERVICE_NAME"):
            self.assertIn(name, env_example)


class ObservabilityStackTests(unittest.TestCase):
    def test_prometheus_scrapes_api_metrics_endpoint(self):
        config = load_yaml("deploy/observability/prometheus.yml")
        jobs = config["scrape_configs"]
        api = [job for job in jobs if job["job_name"] == "finops-api"][0]
        self.assertEqual(api["metrics_path"], "/metrics")
        self.assertEqual(api["static_configs"][0]["targets"], ["api:8000"])

    def test_grafana_provisioning_and_dashboard(self):
        datasource = load_yaml(
            "deploy/observability/grafana/provisioning/datasources/prometheus.yml")
        ds = datasource["datasources"][0]
        self.assertEqual(ds["uid"], "finops-prometheus")
        self.assertEqual(ds["url"], "http://prometheus:9090")
        self.assertTrue(ds["isDefault"])
        provider = load_yaml(
            "deploy/observability/grafana/provisioning/dashboards/dashboards.yml")
        options = provider["providers"][0]["options"]
        self.assertEqual(options["path"], "/var/lib/grafana/dashboards")
        dashboard = json.loads(read(
            "deploy/observability/grafana/dashboards/finops-overview.json"))
        self.assertEqual(dashboard["uid"], "finops-overview")
        self.assertGreaterEqual(len(dashboard["panels"]), 8)
        expressions = []
        for panel in dashboard["panels"]:
            self.assertIn(panel["datasource"]["uid"], {"finops-prometheus", "-- Mixed --"})
            self.assertTrue(panel.get("title"))
            for target in panel.get("targets", []):
                self.assertTrue(target.get("expr"))
                expressions.append(target["expr"])
        joined = "\n".join(expressions)
        for metric in ("finops_http_requests_total",
                       "finops_http_request_duration_seconds_bucket",
                       "finops_ask_total", "finops_validation_gate_blocked_total",
                       "finops_stage_latency_seconds_bucket",
                       "finops_harness_saturation_ratio",
                       "finops_harness_occupied_slots", "finops_harness_sessions",
                       "finops_llm_tokens_total", "finops_llm_cost_usd_total"):
            self.assertIn(metric, joined)
        description = json.dumps(dashboard).lower()
        self.assertIn("reported by the provider", description)
        self.assertNotIn("api_key", description)
        self.assertNotIn("password", description)


class HelmChartTests(unittest.TestCase):
    def setUp(self):
        self.chart = ROOT / "deploy" / "helm" / "finops-api"
        self.values = load_yaml("deploy/helm/finops-api/values.yaml")
        templates = {path.name: path.read_text(encoding="utf-8")
                     for path in (self.chart / "templates").glob("*")}
        self.templates = templates
        self.all_templates = "\n".join(templates.values())

    def test_chart_metadata_and_templates_present(self):
        chart = load_yaml("deploy/helm/finops-api/Chart.yaml")
        self.assertEqual(chart["apiVersion"], "v2")
        self.assertEqual(chart["name"], "finops-api")
        for required in ("deployment.yaml", "service.yaml", "configmap.yaml",
                         "hpa.yaml", "_helpers.tpl", "NOTES.txt"):
            self.assertIn(required, self.templates)
        for text in self.templates.values():
            self.assertEqual(text.count("{{"), text.count("}}"), "unbalanced template braces")

    def test_deployment_security_probes_resources_and_secrets(self):
        deployment = self.templates["deployment.yaml"]
        for snippet in ("runAsNonRoot: true", "runAsUser: 10001", "runAsGroup: 10001",
                        "allowPrivilegeEscalation: false", "readOnlyRootFilesystem: true",
                        "seccompProfile", "capabilities", "drop:", "ALL",
                        "livenessProbe", "/health/live", "readinessProbe", "/health/ready",
                        "startupProbe", "resources:", "terminationGracePeriodSeconds",
                        "maxUnavailable: 0", "configMapRef", "secretKeyRef",
                        "existingSecret.name", "existingSecret.tokenKey",
                        "optional: true", "FINOPS_API_TOKEN", "OPENAI_API_KEY",
                        "CLIENT_SECRET", "TENANT_ID", "emptyDir", "/cache/huggingface",
                        "/app/outputs", "existingClaim"):
            self.assertIn(snippet, deployment)
        self.assertIn("replicas: {{ .Values.replicaCount }}", deployment)
        resources = self.values["resources"]
        self.assertIn("cpu", resources["requests"])
        self.assertIn("memory", resources["requests"])
        self.assertIn("cpu", resources["limits"])
        self.assertIn("memory", resources["limits"])
        self.assertEqual(self.values["image"]["pullPolicy"], "IfNotPresent")
        self.assertEqual(self.values["existingSecret"]["name"], "finops-api-secrets")

    def test_configmap_service_hpa_and_session_caveat(self):
        self.assertIn("kind: ConfigMap", self.templates["configmap.yaml"])
        self.assertIn("FINOPS_AUTH_MODE", self.values["config"])
        self.assertEqual(self.values["service"]["sessionAffinity"], "ClientIP")
        self.assertIn("sessionAffinity: {{ .Values.service.sessionAffinity }}",
                      self.templates["service.yaml"])
        self.assertIn("ClientIP", self.templates["service.yaml"])
        self.assertIn("kind: Service", self.templates["service.yaml"])
        hpa = self.templates["hpa.yaml"]
        self.assertIn("apiVersion: autoscaling/v2", hpa)
        self.assertIn("kind: HorizontalPodAutoscaler", hpa)
        self.assertIn("autoscaling.minReplicas", hpa)
        self.assertIn("autoscaling.maxReplicas", hpa)
        self.assertIn("averageUtilization", hpa)
        self.assertTrue(self.values["autoscaling"]["enabled"])
        self.assertGreaterEqual(self.values["autoscaling"]["maxReplicas"], 1)
        note = (self.templates["NOTES.txt"] + "\n" +
                (self.chart / "README.md").read_text(encoding="utf-8")).lower()
        self.assertIn("in-memory", note)
        self.assertIn("not shared", note)
        self.assertIn("session", note)
        self.assertIn("maxreplicas", note)


class CIWorkflowTests(unittest.TestCase):
    def test_workflow_jobs_offline_build_and_helm_validation(self):
        workflow = load_yaml(".github/workflows/finops-platform.yml")
        self.assertIn("jobs", workflow)
        jobs = workflow["jobs"]
        self.assertTrue({"offline-tests", "docker", "helm"} <= set(jobs))
        triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
        self.assertIn("push", triggers)
        self.assertIn("pull_request", triggers)
        self.assertIn("workflow_dispatch", triggers)
        self.assertEqual(workflow.get("permissions"), {"contents": "read"})
        test_text = yaml.safe_dump(jobs["offline-tests"])
        for pattern in ("test_unified_app.py", "test_finops_harness.py", "test_api.py",
                        "test_observability.py", "test_deployment.py",
                        "test_powerbi_connector.py", "test_finops_operator.py",
                        "test_runtime_contract.py"):
            self.assertIn(pattern, test_text)
        docker_text = yaml.safe_dump(jobs["docker"])
        for snippet in ("docker build", "docker compose config", "id -u",
                        "health/live", "finops_http_requests_total", "docker rm -f"):
            self.assertIn(snippet, docker_text)
        helm_text = yaml.safe_dump(jobs["helm"])
        for snippet in ("helm lint", "helm template", "safe_load_all"):
            self.assertIn(snippet, helm_text)
        all_text = yaml.safe_dump(workflow)
        self.assertNotIn("docker push", all_text)
        self.assertNotIn("kubectl apply", all_text)
        self.assertNotIn("secrets.", all_text)


if __name__ == "__main__":
    unittest.main()
