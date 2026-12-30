"""Offline API contract tests for the FinOps FastAPI surface (Phase 2)."""
import asyncio
import threading
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import httpx

from finops_app.api import APISettings, create_app
from finops_app.application import FinOpsApplication
from finops_app.harness import Harness
from finops_app.powerbi import PowerBIConfig, PowerBIConnector

ROOT = Path(__file__).resolve().parents[1]
ID = "00000000-0000-0000-0000-000000000001"
URL = "https://app.powerbi.com/groups/me/reports/example"
CONFIG = PowerBIConfig(URL, ID, ID, "private-secret", ID, ID)
MARKER = "Previous confirmed question (context only):"
WEEKS = {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2}


def released(answer="Verified answer", behavior="answer"):
    return {"result": {"status": "released", "behavior": behavior, "answer": answer},
            "trace": {"secret": "not for output"}}


class FakeOperator:
    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result or {"status": "released", "behavior": "answer",
                                 "answer": "- Actual cost | products | Weeks 3, 4 | all entities: 198.00 USD"}
        self.error = error

    def run(self, question, selection):
        self.calls.append((question, selection))
        if self.error is not None:
            raise self.error
        return {"result": dict(self.result), "trace": {"hidden": "trace"}}

    def set_dynamic(self, fn):
        original = self.run
        self._run = original
        self.run = fn


class BlockingApp:
    def __init__(self):
        self.start = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def ask(self, question, selection, include_report=False):
        self.calls += 1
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
              harness_limits=None, with_harness=True):
    connector = PowerBIConnector(CONFIG)
    limits = harness_limits or {}
    harness = None
    if with_harness:
        application = app_obj or FinOpsApplication(operator or FakeOperator(), connector)
        harness = Harness(application, **limits)
    settings = APISettings(root=ROOT, harness_mode="disabled", auth_mode=auth_mode,
                           api_token=token)
    app = create_app(settings, harness=harness, connector=connector)
    return app, harness, connector


class HealthAndAuthTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_live_and_ready(self):
        app, harness, _ = build_api()
        async with api_client(app) as client:
            live = await client.get("/health/live")
            self.assertEqual(live.status_code, 200)
            self.assertEqual(live.json()["status"], "ok")
            self.assertIn("x-request-id", live.headers)
            ready = await client.get("/health/ready")
            self.assertEqual(ready.status_code, 200)
            body = ready.json()
            self.assertEqual(body["status"], "ready")
            self.assertTrue(body["checks"]["harness_open"])

    async def test_readiness_not_ready_without_harness(self):
        app, _, _ = build_api(with_harness=False)
        async with api_client(app) as client:
            ready = await client.get("/health/ready")
            self.assertEqual(ready.status_code, 503)
            self.assertEqual(ready.json()["status"], "not_ready")
            self.assertFalse(ready.json()["checks"]["harness_configured"])
            response = await client.post("/v1/sessions", json={"mode": "weeks", "weeks": [3]})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"]["code"], "service_unavailable")

    async def test_bearer_auth_protects_application_routes_only(self):
        app, _, _ = build_api(auth_mode="bearer", token="test-token-value")
        async with api_client(app) as client:
            self.assertEqual((await client.get("/health/live")).status_code, 200)
            self.assertEqual((await client.get("/health/ready")).status_code, 200)
            missing = await client.post("/v1/sessions", json={"mode": "weeks", "weeks": [3]})
            self.assertEqual(missing.status_code, 401)
            error = missing.json()["error"]
            self.assertEqual(error["code"], "unauthorized")
            self.assertIn("request_id", error)
            self.assertEqual(missing.headers.get("www-authenticate"), "Bearer")
            self.assertNotIn("test-token-value", str(missing.json()))
            wrong = await client.post(
                "/v1/sessions", json={"mode": "weeks", "weeks": [3]},
                headers={"Authorization": "Bearer wrong"})
            self.assertEqual(wrong.status_code, 401)
            good = await client.post(
                "/v1/sessions", json={"mode": "weeks", "weeks": [3]},
                headers={"Authorization": "Bearer test-token-value"})
            self.assertEqual(good.status_code, 201)
            self.assertNotIn("test-token-value", str(good.headers))

    async def test_bearer_mode_requires_configured_token(self):
        with self.assertRaises(ValueError):
            APISettings(root=ROOT, harness_mode="disabled", auth_mode="bearer",
                        api_token="")

    async def test_request_id_propagation_and_sanitization(self):
        app, _, _ = build_api()
        async with api_client(app) as client:
            explicit = await client.get("/health/live",
                                        headers={"X-Request-ID": "client-trace-123"})
            self.assertEqual(explicit.headers["x-request-id"], "client-trace-123")
            self.assertEqual(explicit.headers["x-correlation-id"], "client-trace-123")
            invalid = await client.get("/health/live",
                                       headers={"X-Request-ID": "bad id!!"})
            self.assertNotEqual(invalid.headers["x-request-id"], "bad id!!")
            self.assertGreaterEqual(len(invalid.headers["x-request-id"]), 32)
            bad = await client.post("/v1/sessions", json={},
                                    headers={"X-Request-ID": "client-trace-456"})
            self.assertEqual(bad.status_code, 422)
            self.assertEqual(bad.headers["x-request-id"], "client-trace-456")
            self.assertEqual(bad.json()["error"]["request_id"], "client-trace-456")
            self.assertEqual(bad.json()["error"]["code"], "validation_error")


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_lifecycle_followup_and_reporting(self):
        operator = FakeOperator()
        app, _, _ = build_api(operator=operator)
        async with api_client(app) as client:
            created = await client.post("/v1/sessions", json=WEEKS)
            self.assertEqual(created.status_code, 201)
            body = created.json()
            sid = body["session_id"]
            self.assertEqual(body["selection"], WEEKS)
            self.assertEqual(body["engine_selection"], WEEKS)

            info = await client.get(f"/v1/sessions/{sid}")
            self.assertEqual(info.status_code, 200)
            self.assertEqual(info.json()["selection"], WEEKS)
            self.assertEqual(info.json()["history"], [])

            first = await client.post(
                f"/v1/sessions/{sid}/questions",
                json={"question": "What is product actual cost?",
                      "include_report": True, "include_narration": True})
            self.assertEqual(first.status_code, 200)
            result = first.json()
            self.assertEqual(result["status"], "released")
            self.assertEqual(result["behavior"], "answer")
            self.assertIn("198.00 USD", result["answer"])
            self.assertEqual(result["endpoint_route"], "auto")
            self.assertEqual(result["powerbi"]["url"], URL)
            self.assertIn("Top Cost Variance by Product", result["narration"])
            self.assertNotIn("trace", result)
            self.assertNotIn("private-secret", str(result))
            self.assertEqual(operator.calls[0], ("What is product actual cost?", WEEKS))

            follow = await client.post(
                f"/v1/sessions/{sid}/questions",
                json={"question": "What about week 4?"})
            self.assertEqual(follow.status_code, 200)
            self.assertTrue(follow.json()["context_used"])
            self.assertTrue(operator.calls[1][0].startswith(MARKER))

            history = await client.get(f"/v1/sessions/{sid}/history")
            self.assertEqual(history.status_code, 200)
            self.assertEqual(len(history.json()["history"]), 2)

            patched = await client.patch(
                f"/v1/sessions/{sid}/selection",
                json={"mode": "days", "week": 1, "day_labels": ["Wednesday", "Thursday"]})
            self.assertEqual(patched.status_code, 200)
            self.assertEqual(patched.json()["selection"],
                             {"mode": "days", "week": 1,
                              "day_labels": ["Wednesday", "Thursday"]})
            third = await client.post(
                f"/v1/sessions/{sid}/questions", json={"question": "Cost?"})
            self.assertEqual(third.status_code, 200)
            self.assertEqual(operator.calls[2][1],
                             {"mode": "days", "week": 1,
                              "day_labels": ["Wednesday", "Thursday"]})

            deleted = await client.delete(f"/v1/sessions/{sid}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(deleted.json()["status"], "closed")
            missing = await client.get(f"/v1/sessions/{sid}")
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(missing.json()["error"]["code"], "session_not_found")

    async def test_selection_validation_and_structured_errors(self):
        app, _, _ = build_api()
        async with api_client(app) as client:
            invalid = await client.post("/v1/sessions",
                                        json={"mode": "weeks", "weeks": [13]})
            self.assertEqual(invalid.status_code, 422)
            self.assertEqual(invalid.json()["error"]["code"], "validation_error")
            extra = await client.post("/v1/sessions",
                                      json={"mode": "weeks", "weeks": [3], "x": 1})
            self.assertEqual(extra.status_code, 422)
            bad_day = await client.post(
                "/v1/sessions",
                json={"mode": "days", "week": 1, "day_labels": ["Monday"]})
            self.assertEqual(bad_day.status_code, 422)
            unknown = await client.get("/v1/sessions/does-not-exist")
            self.assertEqual(unknown.status_code, 404)
            self.assertEqual(unknown.json()["error"]["code"], "session_not_found")
            not_found = await client.get("/v1/does-not-exist")
            self.assertEqual(not_found.status_code, 404)
            self.assertEqual(not_found.json()["error"]["code"], "not_found")

    async def test_composite_month_selection_is_translated_for_frozen_v3(self):
        operator = FakeOperator()
        app, _, _ = build_api(operator=operator)
        async with api_client(app) as client:
            created = await client.post("/v1/sessions",
                                        json={"mode": "months", "monthly_block": "AB"})
            self.assertEqual(created.status_code, 201)
            body = created.json()
            self.assertEqual(body["selection"], {"mode": "months", "monthly_block": "AB"})
            self.assertEqual(body["engine_selection"],
                             {"mode": "weeks", "weeks": list(range(1, 9)),
                              "number_of_weeks": 8})
            sid = body["session_id"]
            asked = await client.post(f"/v1/sessions/{sid}/questions",
                                      json={"question": "Total cost?"})
            self.assertEqual(asked.status_code, 200)
            self.assertEqual(operator.calls[0][1], body["engine_selection"])
            self.assertEqual(asked.json()["selection"],
                             {"mode": "months", "monthly_block": "AB"})

    async def test_question_validation_and_routes(self):
        operator = FakeOperator()
        app, _, _ = build_api(operator=operator)
        async with api_client(app) as client:
            created = await client.post("/v1/sessions", json=WEEKS)
            sid = created.json()["session_id"]
            for payload in ({"question": ""}, {"question": "x" * 4001},
                            {"question": "ok", "extra": True}, {}):
                response = await client.post(
                    f"/v1/sessions/{sid}/questions", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"]["code"], "validation_error")
            for route in ("analytical", "documentary", "hybrid"):
                response = await client.post(
                    f"/v1/sessions/{sid}/questions/{route}",
                    json={"question": "What is the policy?"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["endpoint_route"], route)
                self.assertEqual(response.json()["status"], "released")
            self.assertEqual(len(operator.calls), 3)

    async def test_blocked_and_internal_errors_are_sanitized(self):
        operator = FakeOperator({"status": "blocked", "answer": "raw blocked detail"})
        app, _, _ = build_api(operator=operator)
        async with api_client(app) as client:
            sid = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
            blocked = await client.post(
                f"/v1/sessions/{sid}/questions", json={"question": "Q"})
            self.assertEqual(blocked.status_code, 422)
            self.assertEqual(blocked.json()["error"]["code"], "answer_blocked")
            self.assertNotIn("raw blocked detail", str(blocked.json()))
            operator.result = {"status": "released", "behavior": "answer", "answer": "ok"}
            operator.error = RuntimeError("private-secret-detail")
            crashed = await client.post(
                f"/v1/sessions/{sid}/questions", json={"question": "Q"})
            self.assertEqual(crashed.status_code, 500)
            self.assertEqual(crashed.json()["error"]["code"], "internal_error")
            self.assertNotIn("private-secret-detail", str(crashed.json()))

    async def test_read_only_preview_and_narration_endpoints(self):
        app, _, _ = build_api()
        async with api_client(app) as client:
            preview = await client.post("/v1/reporting/preview", json=WEEKS)
            self.assertEqual(preview.status_code, 200)
            self.assertEqual(preview.json()["preview"]["label"], "Weeks 3, 4")
            narration = await client.post("/v1/reporting/narration", json=WEEKS)
            self.assertEqual(narration.status_code, 200)
            self.assertIn("Top Cost Variance by Product",
                          narration.json()["narration"])


class ConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_backpressure_busy_cancel_and_capacity(self):
        blocking = BlockingApp()
        app, harness, _ = build_api(app_obj=blocking,
                                    harness_limits={"max_pending": 0, "max_sessions": 2,
                                                    "timeout": 2.0})
        async with api_client(app) as client:
            first = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
            second = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
            capacity = await client.post("/v1/sessions", json=WEEKS)
            self.assertEqual(capacity.status_code, 503)
            self.assertEqual(capacity.json()["error"]["code"], "session_capacity")

            task = asyncio.create_task(client.post(
                f"/v1/sessions/{first}/questions", json={"question": "slow"}))
            for _ in range(200):
                if blocking.start.is_set():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(blocking.start.is_set())

            busy = await client.post(
                f"/v1/sessions/{first}/questions", json={"question": "again"})
            self.assertEqual(busy.status_code, 409)
            self.assertEqual(busy.json()["error"]["code"], "session_busy")
            overloaded = await client.post(
                f"/v1/sessions/{second}/questions", json={"question": "other"})
            self.assertEqual(overloaded.status_code, 429)
            self.assertEqual(overloaded.json()["error"]["code"], "backpressure")
            patch_busy = await client.patch(
                f"/v1/sessions/{first}/selection", json=WEEKS)
            self.assertEqual(patch_busy.status_code, 409)
            delete_busy = await client.delete(f"/v1/sessions/{first}")
            self.assertEqual(delete_busy.status_code, 409)

            cancelled = await client.post(f"/v1/sessions/{first}/cancel")
            self.assertEqual(cancelled.status_code, 200)
            self.assertTrue(cancelled.json()["cancelled"])
            response = await task
            self.assertEqual(response.status_code, 408)
            self.assertEqual(response.json()["error"]["code"], "cancelled")
            blocking.release.set()
            await asyncio.sleep(0.05)
            history = await client.get(f"/v1/sessions/{first}/history")
            self.assertEqual(history.json()["history"], [])
            idle_cancel = await client.post(f"/v1/sessions/{first}/cancel")
            self.assertEqual(idle_cancel.status_code, 200)
            self.assertFalse(idle_cancel.json()["cancelled"])
            unknown_cancel = await client.post("/v1/sessions/unknown/cancel")
            self.assertEqual(unknown_cancel.status_code, 404)

    async def test_timeout_returns_structured_error_and_suppresses_delivery(self):
        blocking = BlockingApp()
        app, harness, _ = build_api(app_obj=blocking,
                                    harness_limits={"max_pending": 0, "timeout": 0.05})
        async with api_client(app) as client:
            sid = (await client.post("/v1/sessions", json=WEEKS)).json()["session_id"]
            try:
                response = await client.post(
                    f"/v1/sessions/{sid}/questions", json={"question": "slow"})
                self.assertEqual(response.status_code, 504)
                self.assertEqual(response.json()["error"]["code"], "timeout")
                self.assertIn("request_id", response.json()["error"])
                history = await client.get(f"/v1/sessions/{sid}/history")
                self.assertEqual(history.json()["history"], [])
            finally:
                blocking.release.set()
                await asyncio.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
