"""Phase 4 observability contract tests: metrics, structured logs, tracing, privacy."""
import asyncio
import json
import logging
import threading
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from finops_app.api import APISettings, create_app
from finops_app.application import FinOpsApplication
from finops_app.harness import Harness
from finops_app.powerbi import PowerBIConfig, PowerBIConnector
from finops_app.telemetry import JsonFormatter, Telemetry

ROOT = Path(__file__).resolve().parents[1]
ID = "00000000-0000-0000-0000-000000000001"
URL = "https://app.powerbi.com/groups/me/reports/example"
CONFIG = PowerBIConfig(URL, ID, ID, "private-secret", ID, ID)
WEEKS = {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2}


def released(answer="Verified answer", behavior="answer"):
    return {"result": {"status": "released", "behavior": behavior, "answer": answer},
            "trace": {"secret": "not for output"}}


class TracedOperator:
    def __init__(self, result=None, trace=None):
        self.calls = []
        self.result = result or {
            "status": "released", "behavior": "answer",
            "answer": "Actual cost: 198.00 USD",
        }
        self.trace = trace if trace is not None else {
            "stage_latency_ms": {"query_understanding": 12.5, "response_gate": 30.0},
            "model_calls": {
                "qu_primary_generator": [
                    {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18,
                     "cost_usd": 0.0012},
                ],
                "qu_primary_judge": [
                    {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                ],
            },
            "secret": "trace-secret-should-not-leak",
        }

    def run(self, question, selection):
        self.calls.append((question, selection))
        return {**dict(self.trace), "result": dict(self.result)}


class BlockingApp:
    def __init__(self):
        self.start = threading.Event()
        self.release = threading.Event()

    def ask(self, question, selection, include_report=False):
        self.start.set()
        self.release.wait(5)
        return released("late answer")


@asynccontextmanager
async def api_client(app):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def build_api(operator=None, app_obj=None, *, auth_mode="none", token="",
              harness_limits=None, span_exporter=None, metrics_enabled=True,
              otel_enabled=True):
    connector = PowerBIConnector(CONFIG)
    limits = harness_limits or {}
    application = app_obj or FinOpsApplication(operator or TracedOperator(), connector)
    harness = Harness(application, **limits)
    settings = APISettings(
        root=ROOT, harness_mode="disabled", auth_mode=auth_mode, api_token=token,
        metrics_enabled=metrics_enabled, otel_enabled=otel_enabled)
    app = create_app(settings, harness=harness, connector=connector,
                     span_exporter=span_exporter)
    return app, harness


class MetricsTests(unittest.IsolatedAsyncioTestCase):
    async def test_metrics_endpoint_exposes_http_and_harness_metrics(self):
        app, _ = build_api()
        async with api_client(app) as client:
            self.assertEqual((await client.get("/health/live")).status_code, 200)
            created = await client.post("/v1/sessions", json=WEEKS)
            self.assertEqual(created.status_code, 201)
            metrics = await client.get("/metrics")
            self.assertEqual(metrics.status_code, 200)
            self.assertIn("text/plain", metrics.headers["content-type"])
            text = metrics.text
            self.assertIn("finops_http_requests_total", text)
            self.assertIn("finops_http_request_duration_seconds", text)
            self.assertIn("finops_ask_total", text)
            self.assertIn("finops_harness_capacity", text)
            self.assertIn("finops_harness_sessions", text)
            self.assertIn('finops_http_requests_total{method="GET",route="/health/live",status="200"} 1.0', text)
            self.assertIn('finops_http_requests_total{method="POST",route="/v1/sessions",status="201"} 1.0', text)
            self.assertIn('finops_harness_sessions 1.0', text)
            self.assertIn('finops_harness_capacity 3.0', text)

    async def test_ask_outcomes_stage_latency_tokens_and_gate_blocks(self):
        operator = TracedOperator()
        app, _ = build_api(operator=operator)
        async with api_client(app) as client:
            sid = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
            ok = await client.post(f"/v1/sessions/{sid}/questions",
                                   json={"question": "What is actual cost?"})
            self.assertEqual(ok.status_code, 200)
            operator.result = {"status": "blocked", "answer": "raw blocked detail",
                               "behavior": None, "block_stage": "response_gate"}
            operator.trace = {
                "stage_latency_ms": {"query_understanding": 9.0, "response_gate": 4.0},
                "model_calls": {},
                "result": {"status": "blocked", "block_stage": "response_gate"},
            }
            blocked = await client.post(f"/v1/sessions/{sid}/questions",
                                        json={"question": "Another question"})
            self.assertEqual(blocked.status_code, 422)
            metrics = (await client.get("/metrics")).text
        self.assertIn('finops_ask_total{status="released"} 1.0', metrics)
        self.assertIn('finops_ask_total{status="blocked"} 1.0', metrics)
        self.assertIn('finops_ask_duration_seconds_count{status="released"} 1.0', metrics)
        self.assertIn('finops_stage_latency_seconds_count{stage="query_understanding"} 2.0', metrics)
        self.assertIn('finops_stage_latency_seconds_count{stage="response_gate"} 2.0', metrics)
        self.assertIn('finops_llm_tokens_total{kind="prompt"} 16.0', metrics)
        self.assertIn('finops_llm_tokens_total{kind="completion"} 10.0', metrics)
        self.assertIn('finops_llm_tokens_total{kind="total"} 26.0', metrics)
        self.assertIn("finops_llm_cost_usd_total 0.0012", metrics)
        self.assertIn('finops_validation_gate_blocked_total{stage="response_gate"} 1.0', metrics)
        self.assertNotIn("trace-secret-should-not-leak", metrics)
        self.assertNotIn("raw blocked detail", metrics)

    async def test_timeout_is_counted(self):
        blocking = BlockingApp()
        app, harness = build_api(app_obj=blocking,
                                 harness_limits={"timeout": 0.05})
        try:
            async with api_client(app) as client:
                sid = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
                response = await client.post(f"/v1/sessions/{sid}/questions",
                                             json={"question": "slow"})
                self.assertEqual(response.status_code, 504)
                metrics = (await client.get("/metrics")).text
                self.assertIn('finops_ask_total{status="timeout"} 1.0', metrics)
                blocking.release.set()
                await asyncio.sleep(0.05)
        finally:
            blocking.release.set()

    async def test_metrics_endpoint_can_be_disabled(self):
        app, _ = build_api(metrics_enabled=False)
        async with api_client(app) as client:
            response = await client.get("/metrics")
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json()["error"]["code"], "not_found")

    async def test_blocked_request_metrics_sanitized_with_correlation(self):
        app, _ = build_api(operator=TracedOperator())
        async with api_client(app) as client:
            response = await client.get("/health/live",
                                        headers={"X-Request-ID": "corr-abc-123"})
            self.assertEqual(response.headers["x-correlation-id"], "corr-abc-123")
            text = (await client.get("/metrics")).text
        self.assertIn('finops_http_requests_total{method="GET",route="/health/live",status="200"} 1.0', text)


class TelemetryPrivacyTests(unittest.IsolatedAsyncioTestCase):
    async def test_logs_are_structured_and_exclude_secrets_and_questions(self):
        app, _ = build_api(auth_mode="bearer", token="super-secret-token")
        question = "confidential payroll question for Jane Doe"
        with self.assertLogs("finops", level=logging.INFO) as captured:
            async with api_client(app) as client:
                sid = (await client.post(
                    "/v1/sessions", json=WEEKS,
                    headers={"Authorization": "Bearer super-secret-token"})).json()["session_id"]
                response = await client.post(
                    f"/v1/sessions/{sid}/questions", json={"question": question},
                    headers={"Authorization": "Bearer super-secret-token",
                             "X-Request-ID": "trace-log-001"})
                self.assertEqual(response.status_code, 200)
                text = (await client.get("/metrics")).text
        blob = "\n".join(record.getMessage() for record in captured.records)
        for secret in ("super-secret-token", question, "Actual cost: 198.00 USD",
                       "private-secret", "trace-secret-should-not-leak"):
            self.assertNotIn(secret, blob)
            self.assertNotIn(secret, text)
        events = [record for record in captured.records
                  if getattr(record, "event", None) == "http_request"]
        self.assertTrue(events)
        asked = [record for record in events if getattr(record, "route", "") ==
                 "/v1/sessions/{session_id}/questions"]
        self.assertEqual(len(asked), 1)
        self.assertEqual(asked[0].request_id, "trace-log-001")
        self.assertEqual(asked[0].status_code, 200)
        self.assertEqual(asked[0].method, "POST")
        self.assertIsInstance(asked[0].elapsed_ms, float)
        payload = json.loads(JsonFormatter().format(asked[0]))
        self.assertEqual(payload["event"], "http_request")
        self.assertEqual(payload["request_id"], "trace-log-001")
        self.assertIn("timestamp", payload)

    async def test_otel_spans_track_http_and_ask_without_sensitive_data(self):
        try:
            from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        except Exception:
            self.skipTest("opentelemetry sdk not installed")
        exporter = InMemorySpanExporter()
        operator = TracedOperator()
        app, _ = build_api(operator=operator, span_exporter=exporter)
        question = "confidential acquisitions question"
        async with api_client(app) as client:
            sid = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
            response = await client.post(f"/v1/sessions/{sid}/questions",
                                         json={"question": question},
                                         headers={"X-Request-ID": "span-req-007"})
            self.assertEqual(response.status_code, 200)
            app.state.telemetry.force_flush()
            spans = exporter.get_finished_spans()
            names = {span.name for span in spans}
            self.assertIn("http.request", names)
            self.assertIn("finops.ask", names)
            ask_span = [span for span in spans if span.name == "finops.ask"][0]
            attrs = dict(ask_span.attributes)
            self.assertEqual(attrs.get("finops.harness_status"), "released")
            self.assertEqual(attrs.get("finops.behavior"), "answer")
            self.assertEqual(attrs.get("finops.block_stage"), None)
            self.assertGreater(attrs.get("finops.tokens.prompt", 0), 0)
            self.assertEqual(attrs.get("finops.tokens.completion"), 10)
            http_span = [span for span in spans if span.name == "http.request" and
                         span.attributes.get("http.route") ==
                         "/v1/sessions/{session_id}/questions"][0]
            self.assertEqual(http_span.attributes.get("finops.request_id"), "span-req-007")
            self.assertEqual(http_span.attributes.get("http.status_code"), 200)
            flatten = []
            for span in spans:
                flatten.extend([span.name, str(dict(span.attributes)),
                                str(span.events), str(span.status)])
            joined = "\n".join(flatten)
            for secret in (question, "Actual cost: 198.00 USD",
                           "trace-secret-should-not-leak", "private-secret"):
                self.assertNotIn(secret, joined)
            operator.result = {"status": "blocked", "answer": "raw", "behavior": None,
                               "block_stage": "query_understanding"}
            operator.trace = {
                "stage_latency_ms": {"query_understanding": 3.0},
                "model_calls": {},
            }
            exporter.clear()
            response = await client.post(f"/v1/sessions/{sid}/questions",
                                         json={"question": "blocked"})
            self.assertEqual(response.status_code, 422)
            app.state.telemetry.force_flush()
            blocked = exporter.get_finished_spans()
            ask_span = [span for span in blocked if span.name == "finops.ask"][0]
            self.assertEqual(ask_span.attributes.get("finops.harness_status"), "blocked")
            self.assertEqual(ask_span.attributes.get("finops.block_stage"),
                             "query_understanding")

    def test_token_extraction_deduplicates_audit_lists_and_ignores_garbage(self):
        tel = Telemetry(enable_metrics=True, enable_otel=False)
        shared = [{"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6,
                   "cost_usd": 0.5}]
        trace = {
            "stage_latency_ms": {"query_understanding": 5, "evil\"label": 3, "bad": "x"},
            "model_calls": {"a": shared, "b": shared, "c": [{"prompt_tokens": True}],
                            "d": "not-a-list"},
            "result": {"status": "blocked", "block_stage": "unknown_stage\n\"inject"},
        }
        tel.observe_harness_turn("blocked", 0.1, trace)
        text = tel.render_metrics()[0].decode("utf-8")
        self.assertIn('finops_llm_tokens_total{kind="prompt"} 4.0', text)
        self.assertIn('finops_llm_tokens_total{kind="completion"} 2.0', text)
        self.assertIn("finops_llm_cost_usd_total 0.5", text)
        self.assertIn('finops_stage_latency_seconds_count{stage="other"} 1.0', text)
        self.assertIn('finops_validation_gate_blocked_total{stage="other"} 1.0', text)
        self.assertNotIn("inject", text)


if __name__ == "__main__":
    unittest.main()
