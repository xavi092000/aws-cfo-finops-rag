"""Async, single-process FinOps application harness; no provider calls on import."""
from __future__ import annotations

import asyncio
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from time import monotonic
from uuid import uuid4

from operator_runtime.query_catalog import normalize_selection


@dataclass
class Session:
    selection: dict
    history: deque


@dataclass
class Job:
    request_id: str
    session_id: str
    started: float
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    reason: str | None = None
    finalized: bool = False
    raw: object = None
    future: object = None


class Harness:
    """Single event loop; one worker by default for shared local inference models.

    Timeout/cancel suppresses delivery, not a running Python thread or LLM request.
    A slot remains occupied until the underlying synchronous job actually stops.
    """
    def __init__(self, application, *, max_pending=2, timeout=45.0,
                 max_sessions=32, history_limit=8, event_limit=500,
                 observer=None):
        if (type(max_pending) is not int or max_pending < 0 or
            any(type(n) is not int or n < 1 for n in
                (max_sessions, history_limit, event_limit)) or
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or
            not isfinite(timeout) or timeout <= 0):
            raise ValueError("invalid harness limits")
        self.app = application
        self.observer = observer
        self.timeout = timeout
        self.capacity = 1 + max_pending
        self.max_sessions = max_sessions
        self.history_limit = history_limit
        self.sessions = {}
        self.jobs = {}
        self.events = deque(maxlen=event_limit)
        self.counts = Counter()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finops")
        self.loop = None
        self.closed = False

    def _bind(self):
        loop = asyncio.get_running_loop()
        if self.loop is None:
            self.loop = loop
        elif self.loop is not loop:
            raise RuntimeError("harness belongs to a different event loop")
        return loop

    @staticmethod
    def _selection(selection):
        # Validate using the same period contract as V3; preserve original fields.
        normalize_selection(selection)
        return deepcopy(dict(selection))

    def open_session(self, selection):
        self._bind()
        if self.closed or len(self.sessions) >= self.max_sessions:
            raise RuntimeError("session capacity unavailable")
        sid = str(uuid4())
        self.sessions[sid] = Session(self._selection(selection),
                                     deque(maxlen=self.history_limit))
        return sid

    def set_selection(self, sid, selection):
        self._bind()
        if self.closed or sid in self.jobs:
            raise RuntimeError("selection cannot change while session is busy or closed")
        self.sessions[sid].selection = self._selection(selection)

    def history(self, sid):
        self._bind()
        return deepcopy(list(self.sessions[sid].history))

    def close_session(self, sid):
        self._bind()
        if sid in self.jobs:
            raise RuntimeError("session still busy")
        del self.sessions[sid]

    def _event(self, status, sid=None, request_id=None, started=None):
        self.counts[status] += 1
        event = {"status": status, "session_id": sid, "request_id": request_id}
        if started is not None:
            event["elapsed_ms"] = round((monotonic() - started) * 1000, 3)
        self.events.append(event)

    def _notify(self, status, started, trace=None):
        # Observers are best-effort: telemetry must never alter request outcomes.
        observer = getattr(self, "observer", None)
        if observer is None:
            return
        try:
            observer(status, max(0.0, monotonic() - started), trace)
        except Exception:
            pass

    def telemetry(self):
        self._bind()
        return {"counts": dict(self.counts), "occupied_slots": len(self.jobs),
                "capacity": self.capacity, "sessions": len(self.sessions),
                "events": deepcopy(list(self.events))}

    def _release(self, job):
        if (job.finalized and job.raw.done()
                and self.jobs.get(job.session_id) is job):
            del self.jobs[job.session_id]
            self._event("worker_finished", job.session_id, job.request_id, job.started)

    def _worker_done(self, job, future):
        # Consume exceptions even when the user already cancelled/timed out.
        if not future.cancelled():
            future.exception()
        self._release(job)

    def _abort(self, job, reason):
        if job.reason is None and not job.finalized:
            job.reason = reason
            job.stop.set()
            job.raw.cancel()  # only succeeds before the worker starts
            return True
        return False

    def cancel(self, sid):
        """Explicit interruption; never publishes late results."""
        self._bind()
        job = self.jobs.get(sid)
        return bool(job and self._abort(job, "cancelled"))

    async def ask(self, sid, question, *, include_report=False):
        loop = self._bind()
        request_id = str(uuid4())
        started = monotonic()

        def reply(status, _trace=None, **data):
            self._event(status, sid, request_id, started)
            self._notify(status, started, _trace)
            return {"status": status, "request_id": request_id, **data}

        if self.closed:
            return reply("closed")
        if sid not in self.sessions:
            return reply("unknown_session")
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            return reply("invalid_question")
        if type(include_report) is not bool:
            return reply("invalid_request")
        if sid in self.jobs:
            return reply("session_busy")
        if len(self.jobs) >= self.capacity:
            return reply("overloaded")
        session = self.sessions[sid]
        selection = deepcopy(session.selection)
        job = Job(request_id, sid, started)
        # Submit only after admission, no unbounded executor queue.
        try:
            job.raw = self.pool.submit(self.app.ask, question, deepcopy(selection),
                                       include_report=include_report)
        except Exception:
            return reply("error")
        self.jobs[sid] = job
        job.future = asyncio.wrap_future(job.raw, loop=loop)
        job.future.add_done_callback(lambda f: self._worker_done(job, f))
        waiter = asyncio.create_task(job.stop.wait())
        self._event("accepted", sid, request_id, started)
        try:
            elapsed = monotonic() - started
            done, _ = await asyncio.wait((job.future, waiter),
                    timeout=max(0, self.timeout - elapsed),
                    return_when=asyncio.FIRST_COMPLETED)
            if job.reason:
                return reply(job.reason)
            if job.future not in done or monotonic() - started >= self.timeout:
                self._abort(job, "timeout")
                return reply("timeout")
            out = job.future.result()
            result = out["result"]
            if result.get("status") == "blocked":
                # Do not forward the raw blocked answer or provider traces.
                return reply("blocked", _trace=out.get("trace"))
            if (result.get("status") != "released" or
                result.get("behavior") not in ("answer", "clarify", "abstain") or
                not isinstance(result.get("answer"), str) or not result["answer"].strip()):
                return reply("error")
            public = {"behavior": result["behavior"], "answer": result["answer"],
                      "selection": deepcopy(selection)}
            if include_report and result["behavior"] == "answer" and "powerbi" in out:
                public["powerbi"] = deepcopy(out["powerbi"])
            session.history.append({"question": question, **deepcopy(public)})
            return reply("released", _trace=out.get("trace"), **public)
        except asyncio.CancelledError:
            self._abort(job, "cancelled")
            self._event("cancelled", sid, request_id, started)
            self._notify("cancelled", started)
            raise
        except Exception:
            return reply("error")
        finally:
            waiter.cancel()
            job.finalized = True
            self._release(job)

    async def aclose(self, grace=5.0):
        """Stop accepting work; discard results; report whether threads drained."""
        self._bind()
        if (isinstance(grace, bool) or not isinstance(grace, (int, float))
                or not isfinite(grace) or grace < 0):
            raise ValueError("invalid shutdown grace")
        self.closed = True
        jobs = list(self.jobs.values())
        for job in jobs:
            self._abort(job, "cancelled")
        self.pool.shutdown(wait=False, cancel_futures=True)
        if jobs:
            await asyncio.wait([j.future for j in jobs], timeout=grace)
        return all(j.raw.done() for j in jobs)


def build_live_harness(root, **limits):
    """Compose the verified V3 and Power BI facade; call explicitly at app startup."""
    from pathlib import Path
    from dotenv import load_dotenv
    from .application import FinOpsApplication, live_operator
    from .powerbi import PowerBIConfig, PowerBIConnector
    root = Path(root)
    # The user's existing configuration is one directory above the repository.
    load_dotenv(root / ".env", override=False)
    load_dotenv(root.parent / ".env", override=False)
    observer = limits.pop("observer", None)
    app = FinOpsApplication(live_operator(root),
                           PowerBIConnector(PowerBIConfig.from_env()))
    return Harness(app, observer=observer, **limits)
