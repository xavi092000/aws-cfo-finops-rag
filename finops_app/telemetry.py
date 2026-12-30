"""Structured logs, Prometheus metrics and OpenTelemetry traces for FinOps.

Privacy contract: no prompts, answers, user questions, authorization headers or
API keys are ever logged or attached to metrics/spans. Only bounded status,
stage and latency values plus numeric token/cost counters when the provider
actually reports them are recorded.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )
    PROMETHEUS_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    PROMETHEUS_AVAILABLE = False

try:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.trace import Status, StatusCode
    OTEL_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    OTEL_AVAILABLE = False
try:
    from opentelemetry import trace as _otel_trace
except Exception:  # pragma: no cover - optional dependency
    _otel_trace = None
try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
except Exception:  # pragma: no cover - optional dependency
    OTLPSpanExporter = None

ASK_STATUSES = {
    "released", "blocked", "timeout", "cancelled", "session_busy", "overloaded",
    "invalid_question", "invalid_request", "error", "live_required",
    "unknown_session", "closed", "other",
}
KNOWN_STAGES = {
    "query_understanding", "analytical_execution", "knowledge_retrieval",
    "response_gate", "unknown",
}
ALLOWED_EXTRA_FIELDS = (
    "event", "request_id", "correlation_id", "method", "route", "status_code",
    "elapsed_ms", "operation", "error_type", "stage",
)


def configure_logging(level: str | None = None, stream=None) -> logging.Logger:
    """Attach one JSON formatter to the ``finops`` logger (idempotent)."""
    logger = logging.getLogger("finops")
    logger.setLevel(getattr(logging, (level or os.environ.get(
        "FINOPS_LOG_LEVEL", "INFO")).upper(), logging.INFO))
    handler = next((h for h in logger.handlers
                    if getattr(h, "_finops_json_handler", False)), None)
    if handler is None:
        handler = logging.StreamHandler(stream or sys.stdout)
        handler.setFormatter(JsonFormatter())
        handler._finops_json_handler = True
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class JsonFormatter(logging.Formatter):
    """Single-line JSON with a strict allow-list of extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ALLOWED_EXTRA_FIELDS:
            value = getattr(record, key, None)
            if value is not None and not isinstance(value, (dict, list, tuple, set)):
                payload[key] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False)


def _safe_float(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _sanitize_method(method: str) -> str:
    value = str(method or "").upper()
    return value if value in {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"} else "OTHER"


def _sanitize_stage(stage, *, default="other") -> str:
    if isinstance(stage, str) and stage in KNOWN_STAGES:
        return stage
    return default


class Telemetry:
    """Per-application metrics registry, structured logger and tracer."""

    def __init__(self, *, service_name: str = "finops-api", enable_metrics: bool = True,
                 enable_otel: bool = True, span_exporter=None):
        self.service_name = service_name
        self.metrics_enabled = bool(enable_metrics) and PROMETHEUS_AVAILABLE
        self._metrics = {}
        self._registry = None
        self._provider = None
        self._tracer = None
        if self.metrics_enabled:
            registry = CollectorRegistry()
            self._registry = registry
            self._metrics = {
                "http_requests": Counter(
                    "finops_http_requests", "HTTP requests by method, route and status",
                    ("method", "route", "status"), registry=registry),
                "http_duration": Histogram(
                    "finops_http_request_duration_seconds", "HTTP request duration",
                    ("method", "route"), registry=registry,
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)),
                "ask_total": Counter(
                    "finops_ask", "FinOps harness turn outcomes", ("status",),
                    registry=registry),
                "ask_duration": Histogram(
                    "finops_ask_duration_seconds", "FinOps harness turn duration",
                    ("status",), registry=registry,
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)),
                "stage_latency": Histogram(
                    "finops_stage_latency_seconds", "V3 stage latency inside worker",
                    ("stage",), registry=registry,
                    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)),
                "gate_blocked": Counter(
                    "finops_validation_gate_blocked",
                    "Queries blocked by validation gates", ("stage",),
                    registry=registry),
                "tokens": Counter(
                    "finops_llm_tokens", "LLM tokens reported by provider",
                    ("kind",), registry=registry),
                "cost_usd": Counter(
                    "finops_llm_cost_usd",
                    "LLM cost in USD when the provider reports it", registry=registry),
                "occupied_slots": Gauge(
                    "finops_harness_occupied_slots", "Occupied worker slots",
                    registry=registry),
                "capacity": Gauge(
                    "finops_harness_capacity", "Worker concurrency capacity",
                    registry=registry),
                "sessions": Gauge(
                    "finops_harness_sessions", "Active in-memory sessions",
                    registry=registry),
                "saturation": Gauge(
                    "finops_harness_saturation_ratio",
                    "Occupied slots divided by capacity", registry=registry),
            }
        self._configure_tracing(enable_otel, span_exporter)

    def _configure_tracing(self, enable_otel: bool, span_exporter) -> None:
        if not (enable_otel and OTEL_AVAILABLE):
            return
        provider = TracerProvider(resource=Resource.create(
            {"service.name": self.service_name}))
        if span_exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(span_exporter))
        elif (os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
              or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")) and OTLPSpanExporter:
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        self._provider = provider
        self._tracer = provider.get_tracer("finops.api")

    def start_as_current_span(self, name: str, attributes=None):
        if self._tracer is None:
            return nullcontext(_NullSpan())
        cleaned = {str(k): v for k, v in (attributes or {}).items() if v is not None}
        return self._tracer.start_as_current_span(name, attributes=cleaned)

    def current_span(self):
        if _otel_trace is None:
            return _NullSpan()
        span = _otel_trace.get_current_span()
        return span if span is not None else _NullSpan()

    def force_flush(self, timeout_millis: int = 1000) -> bool:
        if self._provider is None:
            return True
        try:
            return bool(self._provider.force_flush(timeout_millis=timeout_millis))
        except Exception:
            return False

    def shutdown(self) -> None:
        if self._provider is not None:
            try:
                self._provider.shutdown()
            except Exception:
                pass
            self._provider = None
            self._tracer = None

    # ------------------------------------------------------------------ metrics
    def record_http_request(self, method, route, status_code, elapsed_s) -> None:
        if not self.metrics_enabled:
            return
        elapsed = _safe_float(elapsed_s)
        if elapsed is None or elapsed < 0:
            elapsed = 0.0
        route_label = str(route) if isinstance(route, str) and route.startswith("/") else "unmatched"
        if len(route_label) > 200:
            route_label = "unmatched"
        method_label = _sanitize_method(method)
        try:
            status_label = str(int(status_code))
        except (TypeError, ValueError):
            status_label = "500"
        self._metrics["http_requests"].labels(
            method=method_label, route=route_label, status=status_label).inc()
        self._metrics["http_duration"].labels(
            method=method_label, route=route_label).observe(elapsed)

    def refresh_harness(self, info) -> None:
        if not self.metrics_enabled:
            return
        occupied = capacity = sessions = 0
        if isinstance(info, dict):
            occupied = int(info.get("occupied_slots", 0) or 0)
            capacity = int(info.get("capacity", 0) or 0)
            sessions = int(info.get("sessions", 0) or 0)
        self._metrics["occupied_slots"].set(occupied)
        self._metrics["capacity"].set(capacity)
        self._metrics["sessions"].set(sessions)
        ratio = (occupied / capacity) if capacity > 0 else 0.0
        self._metrics["saturation"].set(ratio)

    def observe_harness_turn(self, status, elapsed_s, trace=None) -> None:
        """Harness observer hook. Called with status, duration and raw trace."""
        status_label = status if status in ASK_STATUSES else "other"
        elapsed = _safe_float(elapsed_s)
        if elapsed is None or elapsed < 0:
            elapsed = 0.0
        if self.metrics_enabled:
            self._metrics["ask_total"].labels(status=status_label).inc()
            self._metrics["ask_duration"].labels(status=status_label).observe(elapsed)
        summary = self._summarize_trace(trace, status_label)
        self._annotate_span(status_label, summary, elapsed)

    def _summarize_trace(self, trace, status_label):
        summary = {"stages": {}, "tokens": {}, "cost_usd": 0.0,
                   "blocked": False, "block_stage": None}
        if not isinstance(trace, dict):
            return summary
        result = trace.get("result")
        if isinstance(result, dict) and result.get("status") == "blocked":
            summary["blocked"] = True
            summary["block_stage"] = _sanitize_stage(
                result.get("block_stage") or trace.get("block_stage") or "unknown")
        elif status_label == "blocked":
            summary["blocked"] = True
            summary["block_stage"] = _sanitize_stage(
                trace.get("block_stage") or "unknown")
        stages = trace.get("stage_latency_ms")
        if isinstance(stages, dict):
            for stage, value in stages.items():
                ms = _safe_float(value)
                if ms is None or ms < 0:
                    continue
                label = stage if isinstance(stage, str) and stage in KNOWN_STAGES else "other"
                summary["stages"][label] = summary["stages"].get(label, 0.0) + ms
        calls = trace.get("model_calls")
        if isinstance(calls, dict):
            seen = set()
            tokens = {"prompt": 0, "completion": 0, "total": 0}
            cost = 0.0
            for audit in calls.values():
                if not isinstance(audit, list) or id(audit) in seen:
                    continue
                seen.add(id(audit))
                for row in audit:
                    if not isinstance(row, dict):
                        continue
                    for key, kind in (("prompt_tokens", "prompt"),
                                      ("completion_tokens", "completion"),
                                      ("total_tokens", "total")):
                        value = _safe_float(row.get(key))
                        if value is not None and value > 0:
                            tokens[kind] += value
                    row_cost = _safe_float(row.get("cost_usd"))
                    if row_cost is not None and row_cost > 0:
                        cost += row_cost
            summary["tokens"] = {k: v for k, v in tokens.items() if v > 0}
            summary["cost_usd"] = cost
        trace_cost = _safe_float(trace.get("cost_usd"))
        if trace_cost is not None and trace_cost > 0:
            summary["cost_usd"] += trace_cost
        return summary

    def _annotate_span(self, status_label, summary, elapsed) -> None:
        if self.metrics_enabled:
            if summary["blocked"]:
                self._metrics["gate_blocked"].labels(
                    stage=summary["block_stage"] or "other").inc()
            for stage, ms in summary["stages"].items():
                self._metrics["stage_latency"].labels(stage=stage).observe(ms / 1000.0)
            for kind, value in summary["tokens"].items():
                self._metrics["tokens"].labels(kind=kind).inc(value)
            if summary["cost_usd"] > 0:
                self._metrics["cost_usd"].inc(summary["cost_usd"])
        span = self.current_span()
        try:
            if not span.is_recording():
                return
            span.set_attribute("finops.harness_status", status_label)
            span.set_attribute("finops.turn_duration_ms", round(elapsed * 1000.0, 3))
            if summary["blocked"]:
                span.set_attribute("finops.block_stage", summary["block_stage"] or "other")
            for stage, ms in summary["stages"].items():
                span.set_attribute(f"finops.stage_ms.{stage}", round(ms, 3))
            for kind, value in summary["tokens"].items():
                span.set_attribute(f"finops.tokens.{kind}", int(value) if float(value).is_integer() else value)
            if summary["cost_usd"] > 0:
                span.set_attribute("finops.cost_usd", summary["cost_usd"])
        except Exception:
            pass

    def render_metrics(self):
        if not self.metrics_enabled or self._registry is None:
            return b"# metrics disabled\n", "text/plain; version=0.0.4; charset=utf-8"
        return generate_latest(self._registry), CONTENT_TYPE_LATEST

    def set_span_error(self, span, error_type: str) -> None:
        try:
            if span is not None and span.is_recording() and OTEL_AVAILABLE:
                span.set_attribute("error.type", error_type)
                span.set_status(Status(StatusCode.ERROR))
        except Exception:
            pass


class _NullSpan:
    """No-op span used when OpenTelemetry is unavailable."""

    def is_recording(self):
        return False

    def set_attribute(self, key, value):
        return self

    def set_status(self, status):
        return self

    def add_event(self, name, attributes=None):
        return self
