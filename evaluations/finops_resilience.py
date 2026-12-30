"""Offline fault-injection acceptance tests against real FastAPI and Harness.

Only deterministic synthetic worker responses are injected. No live V3 model,
voice, AWS, Power BI or HTTP socket. Run in a dedicated Python process.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/finops_resilience/v4-fault-injection.json"
SELECTION = {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2}
OK = "SYNTHETIC_RECOVERY_ANSWER"
PRIVATE = "SYNTHETIC_PRIVATE_FAILURE_MARKER"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class FaultWorker:
    """One deterministic fault per synthetic question; no network or retry."""
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []

    def ask(self, question, selection, include_report=False):
        self.calls.append(question)
        if question == "fault":
            raise ConnectionError(PRIVATE)
        if question == "malformed":
            return {"result": {"status": "released", "behavior": "answer",
                               "answer": None}, "trace": PRIVATE}
        if question == "blocked":
            return {"result": {"status": "blocked", "answer": PRIVATE}, "trace": PRIVATE}
        if question == "hold":
            self.entered.set()
            if not self.release.wait(10):
                raise RuntimeError("Synthetic worker watchdog expired")
        return {"result": {"status": "released", "behavior": "answer",
                           "answer": OK}, "trace": {"marker": PRIVATE}}


def offline_guard():
    attempts = []
    def guard(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                     "socket.gethostbyaddr", "socket.sendto", "socket.sendmsg",
                     "subprocess.Popen", "os.system", "os.posix_spawn",
                     "os.exec", "os.spawn"}:
            attempts.append(event)
            import traceback
            print("BLOCKED_EVENT:", event, flush=True)
            for frame in traceback.extract_stack(limit=12):
                print(Path(frame.filename).name, frame.name, frame.lineno, flush=True)
            raise RuntimeError("External operation forbidden")
    sys.addaudithook(guard)
    return attempts


async def eventually(predicate, message, seconds=5):
    deadline = monotonic() + seconds
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError(message)
        await asyncio.sleep(.005)


@asynccontextmanager
async def fixture(*, pending=0, timeout=4, available=True, observer=None):
    import httpx
    from finops_app.api import APISettings, create_app
    from finops_app.harness import Harness
    from finops_app.powerbi import PowerBIConfig, PowerBIConnector
    worker = FaultWorker()
    harness = Harness(worker, max_pending=pending, timeout=timeout,
                      max_sessions=4, history_limit=4, observer=observer) if available else None
    settings = APISettings(root=ROOT, harness_mode="disabled", auth_mode="none",
                           metrics_enabled=False, otel_enabled=False,
                           max_pending=pending, timeout=timeout,
                           max_sessions=4, history_limit=4)
    app = create_app(settings, harness=harness,
                     connector=PowerBIConnector(PowerBIConfig()))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://asgi.test", trust_env=False) as client:
            tasks = []
            try:
                yield client, harness, worker, tasks
            finally:
                worker.release.set()
                if tasks:
                    done, remaining = await asyncio.wait(tasks, timeout=5)
                    for task in remaining:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    require(not remaining, "HTTP tasks failed to drain")


def path(sid, suffix):
    return f"/v1/sessions/{sid}/{suffix}"


async def session(client):
    r = await client.post("/v1/sessions", json=SELECTION)
    require(r.status_code == 201, "session creation failed")
    return r.json()["session_id"]


async def ask(client, sid, question):
    return await client.post(path(sid, "questions"),
                             json={"question": question, "followup": False})


async def history(client, sid):
    r = await client.get(path(sid, "history"))
    require(r.status_code == 200, "history unavailable")
    return r.json()["history"]


def expect_error(r, status, code):
    require(r.status_code == status, f"expected HTTP {status}, got {r.status_code}")
    data = r.json()
    require(data.get("error", {}).get("code") == code, "wrong structured error")
    require("answer" not in data and PRIVATE not in r.text, "unreleased content leaked")
    require(bool(data["error"].get("request_id")), "missing correlation ID")


async def drained(harness):
    await eventually(lambda: harness.telemetry()["occupied_slots"] == 0,
                     "worker slot leaked")


async def recover(client, harness, worker, sid, expected_calls, prior=0):
    await drained(harness)
    require(len(await history(client, sid)) == prior, "failed turn polluted history")
    r = await ask(client, sid, "recover")
    require(r.status_code == 200 and r.json().get("status") == "released"
            and r.json().get("answer") == OK, "recovery failed")
    require(PRIVATE not in r.text, "trace leaked on recovery")
    require(len(await history(client, sid)) == prior + 1, "recovery history missing")
    require(worker.calls == expected_calls, "unexpected worker execution or retry")
    await drained(harness)
    return {"recovery_http": 200, "worker_calls": len(worker.calls), "slots_after": 0}


async def fault_case(kind, status, code):
    async with fixture() as (c, h, w, _):
        sid = await session(c)
        first = await ask(c, sid, "recover")
        require(first.status_code == 200, "initial released turn failed")
        r = await ask(c, sid, kind)
        expect_error(r, status, code)
        result = await recover(c, h, w, sid, ["recover", kind, "recover"], prior=1)
        return {"fault_http": status, "error_code": code, "history_preserved": True, **result}


async def running_timeout():
    async with fixture(timeout=1.0) as (c, h, w, tasks):
        sid, other = await session(c), await session(c)
        t = asyncio.create_task(ask(c, sid, "hold")); tasks.append(t)
        await eventually(w.entered.is_set, "worker never entered")
        expect_error(await t, 504, "timeout")
        require(h.telemetry()["occupied_slots"] == 1, "timeout freed physical slot")
        expect_error(await ask(c, other, "not_admitted"), 429, "backpressure")
        require(await history(c, sid) == [], "timeout history not empty")
        w.release.set()
        result = await recover(c, h, w, sid, ["hold", "recover"])
        return {"fault_http": 504, "busy_http": 429, "late_answer_discarded": True, **result}


async def running_cancel():
    async with fixture() as (c, h, w, tasks):
        sid, other = await session(c), await session(c)
        t = asyncio.create_task(ask(c, sid, "hold")); tasks.append(t)
        await eventually(w.entered.is_set, "worker never entered")
        r = await c.post(path(sid, "cancel"))
        require(r.status_code == 200 and r.json().get("cancelled") is True, "cancel failed")
        expect_error(await t, 408, "cancelled")
        require(h.telemetry()["occupied_slots"] == 1, "cancel freed physical slot")
        expect_error(await ask(c, other, "not_admitted"), 429, "backpressure")
        w.release.set()
        result = await recover(c, h, w, sid, ["hold", "recover"])
        return {"fault_http": 408, "busy_http": 429, "late_answer_discarded": True, **result}


async def queued_cancel():
    async with fixture(pending=1) as (c, h, w, tasks):
        sid, queued = await session(c), await session(c)
        running = asyncio.create_task(ask(c, sid, "hold")); tasks.append(running)
        await eventually(w.entered.is_set, "worker never entered")
        q = asyncio.create_task(ask(c, queued, "never_execute")); tasks.append(q)
        await eventually(lambda: queued in h.jobs, "queued job was not admitted")
        require(w.calls == ["hold"], "queued job already ran")
        r = await c.post(path(queued, "cancel"))
        require(r.status_code == 200 and r.json().get("cancelled") is True, "queue cancel failed")
        expect_error(await q, 408, "cancelled")
        await eventually(lambda: queued not in h.jobs, "cancelled queued slot leaked")
        require(h.telemetry()["occupied_slots"] == 1, "running slot unexpectedly released")
        w.release.set()
        require((await running).status_code == 200, "unrelated running turn failed")
        result = await recover(c, h, w, queued, ["hold", "recover"])
        return {"fault_http": 408, "cancelled_job_never_executed": True, **result}


async def observer_failure():
    observations = []
    def broken(*args):
        observations.append(args[0])
        raise RuntimeError(PRIVATE)
    async with fixture(observer=broken) as (c, h, w, _):
        sid = await session(c)
        result = await recover(c, h, w, sid, ["recover"])
        require(observations == ["released"], "observer fault not exercised")
        return {"telemetry_fault_isolated": True, **result}


async def unavailable():
    async with fixture(available=False) as (c, h, w, _):
        require((await c.get("/health/live")).status_code == 200, "liveness failure")
        r = await c.get("/health/ready")
        require(r.status_code == 503 and r.json().get("status") == "not_ready", "false readiness")
        expect_error(await c.post("/v1/sessions", json=SELECTION), 503, "service_unavailable")
        require(not w.calls, "disabled worker executed")
        result = {"liveness_http": 200, "readiness_http": 503, "session_http": 503}
    # A fresh configured app is an explicit restart, not automatic failover.
    async with fixture() as (c, h, w, _):
        require((await c.get("/health/ready")).status_code == 200, "restart not ready")
        sid = await session(c)
        result.update(await recover(c, h, w, sid, ["recover"]))
    return result


async def shutdown():
    async with fixture() as (c, h, w, tasks):
        sid = await session(c)
        t = asyncio.create_task(ask(c, sid, "hold")); tasks.append(t)
        await eventually(w.entered.is_set, "worker never entered")
        require(await h.aclose(grace=0) is False, "shutdown incorrectly reported drained")
        expect_error(await t, 408, "cancelled")
        require(h.telemetry()["occupied_slots"] == 1, "shutdown freed physical slot")
        require((await c.get("/health/ready")).status_code == 503, "closed harness still ready")
        expect_error(await c.post("/v1/sessions", json=SELECTION), 503, "service_unavailable")
        w.release.set()
        await drained(h)
        require(h.history(sid) == [], "shutdown late answer retained")
        require(w.calls == ["hold"], "unexpected shutdown worker run")
        return {"fault_http": 408, "readiness_http": 503, "drained": True,
                "late_answer_discarded": True, "worker_calls": 1}


async def run():
    attempts = offline_guard()
    os.environ.update(FINOPS_HARNESS_MODE="disabled", FINOPS_AUTH_MODE="none",
                      FINOPS_API_TOKEN="", FINOPS_OTEL_ENABLED="false",
                      FINOPS_METRICS_ENABLED="false", FINOPS_LIVE_SYNC="0",
                      FINOPS_LOG_LEVEL="WARNING", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OTEL_EXPORTER_OTLP_ENDPOINT="")
    # Windows metadata compatibility during Prometheus import.
    # The offline guard remains active throughout.
    if sys.platform == "win32":
        from unittest.mock import patch
        from importlib.util import find_spec

        if find_spec("prometheus_client") is not None:
            with patch("platform.system", return_value="Windows"):
                import prometheus_client

    cases = [
        ("worker_exception", lambda: fault_case("fault", 500, "internal_error")),
        ("malformed_release", lambda: fault_case("malformed", 500, "internal_error")),
        ("gate_block", lambda: fault_case("blocked", 422, "answer_blocked")),
        ("running_timeout", running_timeout),
        ("running_cancel", running_cancel),
        ("queued_cancel", queued_cancel),
        ("telemetry_observer_failure", observer_failure),
        ("harness_unavailable_restart", unavailable),
        ("shutdown_with_running_worker", shutdown),
    ]
    results = []
    for name, fn in cases:
        try:
            details = await fn()
            row = {"case": name, "pass": True, **details}
        except AssertionError as exc:
            row = {"case": name, "pass": False, "failure": str(exc)}
        except Exception as exc:
            row = {"case": name, "pass": False, "exception_type": type(exc).__name__}
        results.append(row)
        print(json.dumps(row), flush=True)
    return {"mode": "offline_asgi_synthetic_fault_injection",
            "utc": datetime.now(timezone.utc).isoformat(), "platform": sys.platform,
            "scenarios": results, "passed": sum(r["pass"] for r in results),
            "total": len(results), "external_operation_attempts": len(attempts),
            "pass": all(r["pass"] for r in results) and not attempts,
            "limitations": "Real API and harness, simulated worker only; no live provider, network, Kubernetes kill/restart, actual billing, distributed failover, or guaranteed cancellation of an external request."}


def main():
    report = asyncio.run(run())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("FINOPS_RESILIENCE_PASS" if report["pass"] else "FINOPS_RESILIENCE_FAIL")
    print(OUTPUT.relative_to(ROOT))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
