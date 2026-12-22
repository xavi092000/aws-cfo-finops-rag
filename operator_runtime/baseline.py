"""Typed, synchronous boundary around the existing CFO pipeline.

Importing this module does not initialize external services or download models.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from typing import Any, Callable, Literal, Mapping
from uuid import uuid4

Route = Literal["general", "analytical", "hybrid", "error"]
Status = Literal["answered", "abstained", "failed"]
Pipeline = Callable[..., Mapping[str, Any]]
SAFE_ERROR = "The FinOps engine could not complete the request."


@dataclass(frozen=True)
class WeeklyRequest:
    question: str
    weeks: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("Question must not be empty")
        if len(self.question) > 4000:
            raise ValueError("Question exceeds 4000 characters")
        if not isinstance(self.weeks, tuple) or not self.weeks:
            raise ValueError("Select at least one week")
        if any(type(w) is not int or not 1 <= w <= 12 for w in self.weeks):
            raise ValueError("Weeks must be integers from 1 to 12")
        if tuple(range(self.weeks[0], self.weeks[-1] + 1)) != self.weeks:
            raise ValueError("Weeks must be consecutive and unique, in ascending order")
        if 1 in self.weeks and len(self.weeks) > 1:
            raise ValueError("Week 1 is a standalone reporting period")

    def legacy_selection(self) -> dict[str, Any]:
        return {"mode": "weeks", "weeks": list(self.weeks),
                "number_of_weeks": len(self.weeks)}


@dataclass(frozen=True)
class BaselineResult:
    run_id: str
    status: Status
    route: Route
    answer: str
    latency_ms: float

    def safe_metrics(self) -> dict[str, Any]:
        """No user question, answer or exception messages in runtime metrics."""
        return {"run_id": self.run_id, "status": self.status,
                "route": self.route, "latency_ms": self.latency_ms}


def run_baseline(request: WeeklyRequest, *, pipeline: Pipeline | None = None) -> BaselineResult:
    """Call the existing single-agent pipeline, without TTS or UI.

    An injected pipeline allows contract tests without AWS or model calls.
    The real legacy pipeline may use paid services and local data.
    """
    run_id = str(uuid4())
    started = perf_counter()

    def result(status: Status, route: Route, answer: str) -> BaselineResult:
        return BaselineResult(run_id, status, route, answer,
                              round((perf_counter() - started) * 1000, 3))

    try:
        engine = pipeline if pipeline is not None else import_module(
            "cfo_finops_athena_rag_final"
        ).run_finops_cfo_pipeline
        raw = engine(request.legacy_selection(), request.question.strip(),
                     enable_audio=False, auto_open_audio=False)
        route = raw.get("route")
        if route not in ("general", "analytical", "hybrid"):
            return result("failed", "error", SAFE_ERROR)
        answer = raw.get("answer")
        fallback = raw.get("fallback")
        if type(fallback) is not bool or not isinstance(answer, str) or not answer.strip():
            return result("failed", "error", SAFE_ERROR)
        return result("abstained" if fallback else "answered", route, answer)
    except Exception:
        return result("failed", "error", SAFE_ERROR)
