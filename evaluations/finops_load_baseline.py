"""Offline FinOps V4 baseline: actual FastAPI/Harness, simulated synchronous worker.

ASGI transport (no HTTP socket), not a live LLM/production load test.
Run as a standalone module. No cloud actions, secrets, or remote requests.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
WEEKS = {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2}
QUESTION = {"question": "Synthetic load test request", "followup": False}
ANSWER = "SIMULATED_LOAD_TEST_ANSWER"


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[max(0, math.ceil(q * len(values)) - 1)], 3)


def summarize(rows, elapsed):
    counts = Counter(row["outcome"] for row in rows)
    latencies = {}
    for category in ("all", "released", "backpressure"):
        sample = [r["ms"] for r in rows if category == "all" or r["outcome"] == category]
        latencies[category] = {"samples": len(sample), **{
            name: percentile(sample, q) for name, q in
            (("p50_ms", .50), ("p95_ms", .95), ("p99_ms", .99))}}
    return {"requests": len(rows), "outcomes": dict(counts),
            "duration_s": round(elapsed, 6), "offered_requests_per_s": round(len(rows)/elapsed, 3),
            "released_per_s": round(counts["released"]/elapsed, 3),
            "backpressure_rate": round(counts["backpressure"]/len(rows), 6),
            "unexpected_errors": sum(n for key, n in counts.items() if key not in ("released", "backpressure")),
            "latency": latencies}


class SyntheticApplication:
    def __init__(self, service_ms):
        self.service_ms = service_ms
        self.calls = self.active = self.max_active = 0
        self.lock = threading.Lock()

    def ask(self, question, selection, include_report=False):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.service_ms / 1000)
            return {"result": {"status": "released", "behavior": "answer", "answer": ANSWER}}
        finally:
            with self.lock:
                self.active -= 1


def offline_guard():
    # Installed after asyncio initializes its local event loop; ASGI requires no network.
    # Block outbound sockets, DNS and process launches for the remainder of this process.
    def check(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                     "socket.gethostbyaddr", "subprocess.Popen", "os.system",
                     "os.posix_spawn", "os.exec", "os.spawn"}:
            raise RuntimeError("External operation blocked by offline load test")
    sys.addaudithook(check)


def build_app(*, max_sessions, max_pending, service_ms, metrics):
    from finops_app.api import APISettings, create_app
    from finops_app.harness import Harness
    from finops_app.powerbi import PowerBIConfig, PowerBIConnector
    simulated = SyntheticApplication(service_ms)
    harness = Harness(simulated, max_pending=max_pending, max_sessions=max_sessions,
                      timeout=45.0, history_limit=1)
    config = APISettings(root=ROOT, harness_mode="disabled", auth_mode="none",
                         max_sessions=max_sessions, max_pending=max_pending,
                         history_limit=1, metrics_enabled=metrics, otel_enabled=False)
    # No Power BI configuration/environment is passed into the test connector.
    app = create_app(config, harness=harness, connector=PowerBIConnector(PowerBIConfig()))
    return app, harness, simulated


async def open_users(client, n):
    results = await asyncio.gather(*(client.post("/v1/sessions", json=WEEKS) for _ in range(n)))
    ids, outcomes = [], Counter()
    for result in results:
        if result.status_code == 201:
            ids.append(result.json()["session_id"])
            outcomes["accepted"] += 1
        elif result.status_code == 503 and result.json()["error"]["code"] == "session_capacity":
            outcomes["session_capacity"] += 1
        else:
            outcomes["unexpected"] += 1
    return ids, dict(outcomes)


async def question(client, sid, start):
    await start.wait()
    t = time.perf_counter()
    response = await client.post(f"/v1/sessions/{sid}/questions", json=QUESTION)
    ms = (time.perf_counter() - t) * 1000
    payload = response.json()
    if response.status_code == 200 and payload.get("status") == "released" and payload.get("answer") == ANSWER:
        outcome = "released"
    elif response.status_code == 429 and payload.get("error", {}).get("code") == "backpressure":
        outcome = "backpressure"
    else:
        outcome = f"unexpected_http_{response.status_code}"
    return {"outcome": outcome, "ms": ms}


async def session_probe(metrics):
    import httpx
    app, harness, sim = build_app(max_sessions=32, max_pending=2, service_ms=100, metrics=metrics)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://asgi.test", trust_env=False) as client:
            ids, counts = await open_users(client, 100)
            actual = harness.telemetry()["sessions"]
            # cleanup is outside the question timings.
            for sid in ids:
                r = await client.delete(f"/v1/sessions/{sid}")
                if r.status_code not in (200, 204):
                    raise RuntimeError("session cleanup failed")
            return {"requested": 100, "configured_cap": 32, "outcomes": counts,
                    "peak_sessions_observed": actual,
                    "cleaned_sessions": harness.telemetry()["sessions"] == 0,
                    "synthetic_worker_calls": sim.calls,
                    "pass": counts == {"accepted": 32, "session_capacity": 68} and actual == 32}


async def run_case(users, waves, service_ms, max_pending, metrics):
    import httpx
    # Deliberately raise only the session cap to isolate question concurrency.
    app, harness, sim = build_app(max_sessions=max(128, users), max_pending=max_pending,
                                  service_ms=service_ms, metrics=metrics)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://asgi.test", trust_env=False) as client:
            ids, opened = await open_users(client, users)
            if len(ids) != users or opened != {"accepted": users}:
                raise RuntimeError("could not create all synthetic sessions")
            warmup = asyncio.Event()
            warmup.set()
            if (await question(client, ids[0], warmup))["outcome"] != "released":
                raise RuntimeError("warmup failed")
            calls0 = sim.calls
            rows, elapsed, peak = [], 0.0, 0
            wave_counts = []
            for _ in range(waves):
                gate = asyncio.Event()
                tasks = [asyncio.create_task(question(client, sid, gate)) for sid in ids]
                await asyncio.sleep(0)
                async def sample():
                    nonlocal peak
                    while not all(t.done() for t in tasks):
                        peak = max(peak, len(harness.jobs))
                        await asyncio.sleep(.002)
                sampler = asyncio.create_task(sample())
                t = time.perf_counter()
                gate.set()
                try:
                    batch = await asyncio.gather(*tasks)
                finally:
                    sampler.cancel()
                    await asyncio.gather(sampler, return_exceptions=True)
                elapsed += time.perf_counter() - t
                rows.extend(batch)
                wave_counts.append(dict(Counter(x["outcome"] for x in batch)))
                # All requests must be drained at the end of each wave.
                for _ in range(100):
                    if not harness.telemetry()["occupied_slots"]:
                        break
                    await asyncio.sleep(.005)
                else:
                    raise RuntimeError("worker slots failed to drain")
            result = summarize(rows, elapsed)
            result.update(users=users, waves=waves, peak_occupied_slots_sampled=peak,
                          capacity=1 + max_pending, max_worker_concurrency=sim.max_active,
                          worker_calls=sim.calls-calls0, wave_outcomes=wave_counts)
            result["pass"] = (result["unexpected_errors"] == 0 and
                result["worker_calls"] == result["outcomes"].get("released", 0) and
                result["max_worker_concurrency"] == 1 and peak <= 1 + max_pending and
                result["outcomes"].get("released", 0) > 0 and
                (users <= 1 + max_pending or result["outcomes"].get("backpressure", 0) > 0))
            for sid in ids:
                r = await client.delete(f"/v1/sessions/{sid}")
                if r.status_code not in (200, 204):
                    raise RuntimeError("session cleanup failed")
            result["cleaned_sessions"] = harness.telemetry()["sessions"] == 0
            return result


async def benchmark(args):
    offline_guard()
    # Prevent the module-level default FastAPI object from configuring cloud exporters.
    for key, value in {"FINOPS_HARNESS_MODE": "disabled", "FINOPS_AUTH_MODE": "none",
                       "FINOPS_OTEL_ENABLED": "false", "FINOPS_METRICS_ENABLED": "false",
                       "FINOPS_LIVE_SYNC": "0", "FINOPS_LOG_LEVEL": "WARNING",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "OTEL_EXPORTER_OTLP_ENDPOINT": ""}.items():
        os.environ[key] = value
    from finops_app.telemetry import PROMETHEUS_AVAILABLE
    metrics = bool(args.metrics and PROMETHEUS_AVAILABLE)
    if args.metrics and not metrics:
        raise RuntimeError("metrics requested but prometheus_client is unavailable")
    cap = await session_probe(metrics)
    cases = []
    for users in args.users:
        case = await run_case(users,args.waves,args.service_ms,args.max_pending,metrics)
        cases.append(case)
        print(json.dumps({"users":users,"outcomes":case["outcomes"],"released_per_s":case["released_per_s"],
                          "p95_released_ms":case["latency"]["released"]["p95_ms"],"pass":case["pass"]}),flush=True)
    return {"mode":"offline_simulated_worker_asgi_burst", "utc":datetime.now(timezone.utc).isoformat(),
            "python":platform.python_version(),"platform":sys.platform,
            "config":{"synthetic_service_ms":args.service_ms,"max_pending":args.max_pending,"waves":args.waves,
                      "question_session_cap":max(128,max(args.users)),"metrics_enabled":metrics,"otel_enabled":False},
            "session_capacity_probe":cap,"cases":cases,
            "pass":cap["pass"] and cap["cleaned_sessions"] and all(c["pass"] and c["cleaned_sessions"] for c in cases),
            "limitations":"ASGI in-process, synchronized bursts, fake fixed-latency worker; no live model, TCP, Docker, Kubernetes, cloud, sustained workload or production capacity claim."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--users",nargs="+",type=int,default=[1,10,50,100])
    p.add_argument("--waves",type=int,default=5)
    p.add_argument("--service-ms",type=int,default=100)
    p.add_argument("--max-pending",type=int,default=2)
    p.add_argument("--metrics",action="store_true")
    p.add_argument("--output",type=Path,default=Path("outputs/finops_load_baseline/v4-asgi.json"))
    a=p.parse_args()
    if not all(1<=v<=200 for v in a.users) or not 1<=a.waves<=20 or not 10<=a.service_ms<=500 or not 0<=a.max_pending<=8:
        p.error("bounded audit arguments out of range")
    report=asyncio.run(benchmark(a))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("FINOPS_LOAD_BASELINE_PASS" if report["pass"] else "FINOPS_LOAD_BASELINE_FAIL")
    print(a.output)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
