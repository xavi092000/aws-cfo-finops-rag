"""Typed, synchronous boundary around the existing CFO pipeline.

Importing this module does not initialize external services or download models.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from time import perf_counter
from typing import Any, Callable, Literal, Mapping, Union
from uuid import uuid4

Route = Literal["general", "analytical", "hybrid", "error"]
Status = Literal["answered", "abstained", "failed"]
Pipeline = Callable[..., Mapping[str, Any]]
SAFE_ERROR = "The FinOps engine could not complete the request."

DAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
MONTH_BLOCKS = {
    "A": ("Month 1",),
    "B": ("Month 2",),
    "C": ("Month 3",),
    "AB": ("Month 1", "Month 2"),
    "BC": ("Month 2", "Month 3"),
    "ABC": ("Month 1", "Month 2", "Month 3"),
}
DAY_LABELS_BY_COUNT = {
    1: ("Monday",),
    2: ("Monday", "Tuesday"),
    3: ("Monday", "Tuesday", "Wednesday"),
    4: ("Monday", "Tuesday", "Wednesday", "Thursday"),
    5: ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"),
    6: ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"),
}
WEEK_1_DAY_LABELS_BY_COUNT = {
    1: ("Wednesday",),
    2: ("Wednesday", "Thursday"),
    3: ("Wednesday", "Thursday", "Friday"),
    4: ("Wednesday", "Thursday", "Friday", "Saturday"),
}


def _validate_question(question: str) -> None:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty")
    if len(question) > 4000:
        raise ValueError("Question exceeds 4000 characters")


def _validate_week(week: int) -> None:
    if type(week) is not int or not 1 <= week <= 12:
        raise ValueError("Week must be an integer from 1 to 12")


@dataclass(frozen=True)
class WeeklyRequest:
    question: str
    weeks: tuple[int, ...]

    def __post_init__(self) -> None:
        _validate_question(self.question)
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
class DayRequest:
    question: str
    week: int
    day_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_question(self.question)
        _validate_week(self.week)
        if not isinstance(self.day_labels, tuple) or not self.day_labels:
            raise ValueError("Select at least one day")
        if any(not isinstance(day, str) or day not in DAY_NAMES for day in self.day_labels):
            raise ValueError("Day labels must be valid weekday names")
        if len(set(self.day_labels)) != len(self.day_labels):
            raise ValueError("Day labels must be unique")
        if self.week == 1 and any(day in {"Monday", "Tuesday"} for day in self.day_labels):
            raise ValueError("Week 1 is operational from Wednesday")

    def legacy_selection(self) -> dict[str, Any]:
        return {"mode": "days", "week": self.week,
                "day_labels": list(self.day_labels)}


@dataclass(frozen=True)
class MonthRequest:
    question: str
    monthly_block: str

    def __post_init__(self) -> None:
        _validate_question(self.question)
        if not isinstance(self.monthly_block, str) or self.monthly_block not in MONTH_BLOCKS:
            raise ValueError("Monthly block must be one of A, B, C, AB, BC, or ABC")

    def legacy_selection(self) -> dict[str, Any]:
        return {"mode": "months", "monthly_block": self.monthly_block}


Request = Union[DayRequest, WeeklyRequest, MonthRequest]
WeekRequest = WeeklyRequest


def _day_labels_for_count(week: int, count: int) -> tuple[str, ...]:
    _validate_week(week)
    if type(count) is not int:
        raise ValueError("Day count must be an integer")
    mapping = WEEK_1_DAY_LABELS_BY_COUNT if week == 1 else DAY_LABELS_BY_COUNT
    if count not in mapping:
        raise ValueError("Day count is outside the supported range for the selected week")
    return mapping[count]


def request_from_selection(
    question: str,
    selection: Mapping[str, Any],
) -> Request:
    """Build a typed request from the legacy selection dictionaries."""
    if not isinstance(selection, Mapping):
        raise ValueError("Selection must be an object")
    mode = selection.get("mode")
    if mode == "weeks":
        weeks = selection.get("weeks")
        if not isinstance(weeks, (list, tuple)):
            raise ValueError("Week selection requires a list of weeks")
        request = WeeklyRequest(question, tuple(weeks))
        if "number_of_weeks" in selection:
            number_of_weeks = selection["number_of_weeks"]
            if type(number_of_weeks) is not int or number_of_weeks != len(request.weeks):
                raise ValueError("number_of_weeks must match the selected weeks")
        return request
    if mode == "days":
        week = selection.get("week")
        day_labels = selection.get("day_labels")
        if day_labels:
            if not isinstance(day_labels, (list, tuple)):
                raise ValueError("day_labels must be a list or tuple")
            return DayRequest(question, week, tuple(day_labels))
        return DayRequest(question, week, _day_labels_for_count(week, selection.get("days")))
    if mode == "months":
        return MonthRequest(question, selection.get("monthly_block"))
    raise ValueError(f"Unsupported period mode: {mode!r}")


@dataclass(frozen=True)
class EvidenceMetadata:
    """Metadata returned by the legacy pipeline; absent fields stay None."""

    sources: Any = None
    top_results: Any = None
    confidence: Any = None
    timestamp: Any = None


def _extract_evidence(raw: Mapping[str, Any]) -> EvidenceMetadata:
    def copy_if_present(key: str) -> Any:
        if key not in raw:
            return None
        return deepcopy(raw[key])

    return EvidenceMetadata(
        sources=copy_if_present("sources"),
        top_results=copy_if_present("top_results"),
        confidence=copy_if_present("confidence"),
        timestamp=copy_if_present("timestamp"),
    )


@dataclass(frozen=True)
class BaselineResult:
    run_id: str
    status: Status
    route: Route
    answer: str
    latency_ms: float
    evidence: EvidenceMetadata = field(default_factory=EvidenceMetadata)

    @property
    def sources(self) -> Any:
        return self.evidence.sources

    @property
    def top_results(self) -> Any:
        return self.evidence.top_results

    @property
    def confidence(self) -> Any:
        return self.evidence.confidence

    @property
    def timestamp(self) -> Any:
        return self.evidence.timestamp

    def safe_metrics(self) -> dict[str, Any]:
        """No user question, answer or exception messages in runtime metrics."""
        return {"run_id": self.run_id, "status": self.status,
                "route": self.route, "latency_ms": self.latency_ms}


def run_baseline(request: Request, *, pipeline: Pipeline | None = None) -> BaselineResult:
    """Call the existing single-agent pipeline, without TTS or UI.

    An injected pipeline allows contract tests without AWS or model calls.
    The real legacy pipeline may use paid services and local data.
    """
    run_id = str(uuid4())
    started = perf_counter()

    def result(
        status: Status,
        route: Route,
        answer: str,
        evidence: EvidenceMetadata | None = None,
    ) -> BaselineResult:
        return BaselineResult(
            run_id,
            status,
            route,
            answer,
            round((perf_counter() - started) * 1000, 3),
            evidence if evidence is not None else EvidenceMetadata(),
        )

    try:
        engine = pipeline if pipeline is not None else import_module(
            "cfo_finops_athena_rag_final"
        ).run_finops_cfo_pipeline
        raw = engine(request.legacy_selection(), request.question.strip(),
                     enable_audio=False, auto_open_audio=False)
        if not isinstance(raw, Mapping):
            return result("failed", "error", SAFE_ERROR)
        route = raw.get("route")
        if route not in ("general", "analytical", "hybrid"):
            return result("failed", "error", SAFE_ERROR)
        answer = raw.get("answer")
        fallback = raw.get("fallback")
        if type(fallback) is not bool or not isinstance(answer, str) or not answer.strip():
            return result("failed", "error", SAFE_ERROR)
        evidence = _extract_evidence(raw)
        return result("abstained" if fallback else "answered", route, answer, evidence)
    except Exception:
        return result("failed", "error", SAFE_ERROR)
