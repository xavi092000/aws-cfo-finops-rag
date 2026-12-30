"""FastAPI surface for the FinOps V3 application harness.

No business engine is reimplemented here: sessions, concurrency, cancellation,
timeouts and memory reuse ``finops_app.harness.Harness`` and the frozen V3
router via ``FinOpsApplication``. External model calls are only made by the
injected/configured harness; importing this module performs no network calls.
"""
from __future__ import annotations

import hmac
import json
import logging
import math
import os
import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, perf_counter
from typing import Literal

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from .operations import FinOpsOperations
from .powerbi import PowerBIConfig, PowerBIConnector
from .selection import (
    SelectionError,
    canonical_selection,
    engine_selection,
)
from .telemetry import Telemetry, configure_logging
from .unified import UnifiedFinOpsApp

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("finops.api")
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


@dataclass(frozen=True)
class APISettings:
    root: Path = ROOT
    auth_mode: str = "none"  # none | bearer
    api_token: str = field(default="", repr=False)
    max_pending: int = 2
    timeout: float = 45.0
    max_sessions: int = 32
    history_limit: int = 8
    harness_mode: str = "live"  # live | disabled
    metrics_enabled: bool = True
    otel_enabled: bool = True
    service_name: str = "finops-api"

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))
        if self.auth_mode not in {"none", "bearer"}:
            raise ValueError("FINOPS_AUTH_MODE must be 'none' or 'bearer'")
        if self.auth_mode == "bearer" and not self.api_token:
            raise ValueError("FINOPS_API_TOKEN is required when auth mode is bearer")
        if self.harness_mode not in {"live", "disabled"}:
            raise ValueError("FINOPS_HARNESS_MODE must be 'live' or 'disabled'")
        if type(self.metrics_enabled) is not bool or type(self.otel_enabled) is not bool:
            raise ValueError("invalid telemetry flags")
        for name in ("max_pending", "max_sessions", "history_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "max_pending" else 1):
                raise ValueError(f"invalid {name}")
        if (isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float))
                or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("invalid timeout")

    @classmethod
    def from_env(cls, env=None):
        e = os.environ if env is None else env

        def _int(name, default):
            raw = e.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            return int(str(raw).strip())

        def _float(name, default):
            raw = e.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            return float(str(raw).strip())

        def _bool(name, default):
            raw = e.get(name)
            if raw is None or str(raw).strip() == "":
                return default
            value = str(raw).strip().lower()
            if value in {"1", "true", "yes", "on"}:
                return True
            if value in {"0", "false", "no", "off"}:
                return False
            raise ValueError(f"{name} must be a boolean")

        return cls(
            root=Path(e.get("FINOPS_ROOT", str(ROOT))),
            auth_mode=str(e.get("FINOPS_AUTH_MODE", "none")).strip().lower(),
            api_token=e.get("FINOPS_API_TOKEN", ""),
            max_pending=_int("FINOPS_MAX_PENDING", 2),
            timeout=_float("FINOPS_TIMEOUT_SECONDS", 45.0),
            max_sessions=_int("FINOPS_MAX_SESSIONS", 32),
            history_limit=_int("FINOPS_HISTORY_LIMIT", 8),
            harness_mode=str(e.get("FINOPS_HARNESS_MODE", "live")).strip().lower(),
            metrics_enabled=_bool("FINOPS_METRICS_ENABLED", True),
            otel_enabled=_bool("FINOPS_OTEL_ENABLED", True),
            service_name=str(e.get("OTEL_SERVICE_NAME", "finops-api")).strip() or "finops-api",
        )


class SelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["days", "weeks", "months"]
    weeks: list[int] | None = None
    week: int | None = None
    day_labels: list[str] | None = None
    days: int | None = None
    number_of_weeks: int | None = None
    monthly_block: str | None = None
    block: str | None = None
    period: str | None = None

    @model_validator(mode="after")
    def validate_period(self):
        try:
            canonical_selection(self.model_dump(exclude_none=True))
        except SelectionError as exc:
            raise ValueError(str(exc)) from None
        return self

    def to_selection(self) -> dict:
        return canonical_selection(self.model_dump(exclude_none=True))


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=4000)
    include_report: bool = False
    include_narration: bool = False
    include_preview: bool = False
    followup: bool = True

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value):
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str, *,
                 request_id: str | None = None, details=None, headers=None):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.request_id = request_id
        self.details = details
        self.headers = headers
        super().__init__(message)


STATUS_ERRORS = {
    "invalid_question": (422, "invalid_question", "Question is invalid"),
    "invalid_request": (422, "invalid_request", "Request is invalid"),
    "unknown_session": (404, "session_not_found", "Session not found"),
    "session_busy": (409, "session_busy", "Session already has an active request"),
    "overloaded": (429, "backpressure", "Service is busy; retry later"),
    "timeout": (504, "timeout", "Request timed out"),
    "cancelled": (408, "cancelled", "Request was cancelled"),
    "blocked": (422, "answer_blocked", "Answer blocked by validation gates"),
    "closed": (503, "service_unavailable", "Service is shutting down"),
    "error": (500, "internal_error", "Internal server error"),
    "live_required": (503, "service_unavailable", "FinOps harness is not available"),
}


async def require_auth(request: Request,
                       authorization: str | None = Header(default=None)):
    settings: APISettings = request.app.state.settings
    if settings.auth_mode == "none":
        return
    scheme, _, token = (authorization or "").partition(" ")
    expected = settings.api_token
    if (scheme.lower() != "bearer" or not token or not expected
            or not hmac.compare_digest(token, expected)):
        raise APIError(401, "unauthorized", "Missing or invalid bearer token",
                       headers={"WWW-Authenticate": "Bearer"})


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def create_app(settings: APISettings | None = None, *, harness=None,
               harness_factory=None, connector=None, operations=None,
               telemetry: Telemetry | None = None,
               span_exporter=None) -> FastAPI:
    settings = settings or APISettings.from_env()
    tel = telemetry or Telemetry(
        service_name=settings.service_name,
        enable_metrics=settings.metrics_enabled,
        enable_otel=settings.otel_enabled,
        span_exporter=span_exporter)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        effective = harness
        if effective is None:
            if harness_factory is not None:
                effective = harness_factory(settings)
            elif settings.harness_mode == "live":
                from .harness import build_live_harness
                effective = build_live_harness(
                    settings.root, max_pending=settings.max_pending,
                    timeout=settings.timeout, max_sessions=settings.max_sessions,
                    history_limit=settings.history_limit,
                    observer=tel.observe_harness_turn)
        connection = connector or PowerBIConnector(PowerBIConfig.from_env())
        ops = operations or FinOpsOperations(connection)
        app.state.harness = effective
        app.state.connector = connection
        app.state.operations = ops
        app.state.session_views = {}
        app.state.unified = UnifiedFinOpsApp(
            settings.root, harness=effective, connector=connection,
            operations=ops, allow_live=effective is not None)
        if effective is not None:
            if getattr(effective, "observer", None) is None:
                effective.observer = tel.observe_harness_turn
            try:
                tel.refresh_harness(effective.telemetry())
            except Exception:
                pass
        try:
            yield
        finally:
            if effective is not None and not effective.closed:
                await effective.aclose(grace=5.0)
            tel.refresh_harness(None)
            tel.shutdown()

    app = FastAPI(
        title="FinOps Agentic Platform API",
        description="Thin API over the frozen FinOps Operator V3 and existing Harness.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.harness = None
    app.state.operations = None
    app.state.unified = None
    app.state.session_views = {}
    app.state.telemetry = tel

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id")
        rid = incoming if incoming and REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex
        request.state.request_id = rid
        started = monotonic()
        status_code = 500
        route = "unmatched"
        with tel.start_as_current_span(
                "http.request",
                {"http.method": request.method, "finops.request_id": rid}) as span:
            try:
                response = await call_next(request)
                status_code = response.status_code
            except Exception:
                response = JSONResponse(
                    status_code=500,
                    content={"error": {"code": "internal_error",
                                       "message": "Internal server error",
                                       "request_id": rid}})
                status_code = 500
            route_obj = request.scope.get("route")
            candidate = getattr(route_obj, "path", None)
            if isinstance(candidate, str) and candidate.startswith("/") and len(candidate) <= 200:
                route = candidate
            elapsed = max(0.0, monotonic() - started)
            elapsed_ms = round(elapsed * 1000, 3)
            response.headers["X-Request-ID"] = rid
            response.headers["X-Correlation-ID"] = rid
            tel.record_http_request(request.method, route, status_code, elapsed)
            try:
                span.set_attribute("http.route", route)
                span.set_attribute("http.status_code", status_code)
                if status_code >= 500:
                    tel.set_span_error(span, "http_5xx")
                    span.set_attribute("error.type", "http_5xx")
            except Exception:
                pass
            LOGGER.info("http_request", extra={
                "event": "http_request", "request_id": rid,
                "method": request.method, "route": route,
                "status_code": status_code, "elapsed_ms": elapsed_ms,
            })
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        rid = _request_id(request) or exc.request_id
        payload = {"error": {"code": exc.code, "message": exc.message,
                             "request_id": rid}}
        if exc.details is not None:
            payload["error"]["details"] = exc.details
        headers = dict(exc.headers or {})
        if exc.status_code == 401:
            headers.setdefault("WWW-Authenticate", "Bearer")
        return JSONResponse(status_code=exc.status_code, content=payload,
                            headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        details = []
        for error in exc.errors():
            details.append({
                "loc": [str(item) for item in error.get("loc", [])],
                "msg": str(error.get("msg", "invalid")),
                "type": str(error.get("type", "value_error")),
            })
        return JSONResponse(status_code=422, content={"error": {
            "code": "validation_error", "message": "Request validation failed",
            "request_id": _request_id(request), "details": details}})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        code = "not_found" if exc.status_code == 404 else "http_error"
        message = "Resource not found" if exc.status_code == 404 else "Request failed"
        return JSONResponse(status_code=exc.status_code, content={"error": {
            "code": code, "message": message,
            "request_id": _request_id(request)}})

    def get_harness(request: Request):
        effective = getattr(request.app.state, "harness", None)
        if effective is None or effective.closed:
            raise APIError(503, "service_unavailable",
                           "FinOps harness is not available")
        return effective

    def get_session(request: Request, session_id: str):
        effective = get_harness(request)
        if session_id not in effective.sessions:
            raise APIError(404, "session_not_found", "Session not found")
        view = request.app.state.session_views.get(session_id)
        if view is None:
            view = canonical_selection(effective.sessions[session_id].selection)
        return effective, view

    @app.get("/health/live")
    async def health_live():
        return {"status": "ok", "service": "finops-api", "version": "1.0.0"}

    @app.get("/health/ready")
    async def health_ready(request: Request):
        effective = getattr(request.app.state, "harness", None)
        ops = getattr(request.app.state, "operations", None)
        checks = {
            "harness_configured": effective is not None,
            "harness_open": bool(effective is not None and not effective.closed),
            "operations_configured": ops is not None,
            "data_present": (settings.root / "data" /
                             "Products_Daily_Budget.csv").is_file(),
        }
        ready = (checks["harness_open"] and checks["operations_configured"]
                 and checks["data_present"])
        if not ready:
            return JSONResponse(status_code=503,
                                content={"status": "not_ready", "checks": checks})
        return {"status": "ready", "checks": checks,
                "auth_mode": settings.auth_mode}

    if settings.metrics_enabled:
        @app.get("/metrics", include_in_schema=False)
        async def metrics(request: Request):
            effective = getattr(request.app.state, "harness", None)
            if effective is not None and not effective.closed:
                try:
                    tel.refresh_harness(effective.telemetry())
                except Exception:
                    pass
            content, media_type = tel.render_metrics()
            return Response(content=content, media_type=media_type)

    @app.post("/v1/sessions", status_code=201)
    async def create_session(payload: SelectionRequest, request: Request,
                             _=Depends(require_auth)):
        effective = get_harness(request)
        canonical = payload.to_selection()
        engine = engine_selection(canonical)
        try:
            session_id = effective.open_session(engine)
        except ValueError:
            raise APIError(422, "invalid_selection", "Invalid period selection")
        except RuntimeError as exc:
            if "capacity" in str(exc):
                raise APIError(503, "session_capacity",
                               "Session capacity unavailable")
            raise APIError(503, "service_unavailable",
                           "FinOps harness is unavailable")
        request.app.state.session_views[session_id] = canonical
        return {"session_id": session_id, "selection": canonical,
                "engine_selection": engine, "history_limit": effective.history_limit}

    @app.get("/v1/sessions/{session_id}")
    async def get_session_info(session_id: str, request: Request,
                               _=Depends(require_auth)):
        effective, view = get_session(request, session_id)
        return {"session_id": session_id, "selection": view,
                "history": effective.history(session_id)}

    @app.patch("/v1/sessions/{session_id}/selection")
    async def update_session_selection(session_id: str, payload: SelectionRequest,
                                       request: Request, _=Depends(require_auth)):
        effective, _ = get_session(request, session_id)
        canonical = payload.to_selection()
        engine = engine_selection(canonical)
        try:
            effective.set_selection(session_id, engine)
        except KeyError:
            raise APIError(404, "session_not_found", "Session not found")
        except RuntimeError as exc:
            message = str(exc)
            if "busy" in message:
                raise APIError(409, "session_busy",
                               "Session already has an active request")
            raise APIError(503, "service_unavailable",
                           "FinOps harness is unavailable")
        request.app.state.session_views[session_id] = canonical
        return {"session_id": session_id, "selection": canonical,
                "engine_selection": engine}

    @app.delete("/v1/sessions/{session_id}")
    async def delete_session(session_id: str, request: Request,
                             _=Depends(require_auth)):
        effective, _ = get_session(request, session_id)
        try:
            effective.close_session(session_id)
        except KeyError:
            raise APIError(404, "session_not_found", "Session not found")
        except RuntimeError as exc:
            if "busy" in str(exc):
                raise APIError(409, "session_busy",
                               "Session already has an active request")
            raise APIError(503, "service_unavailable",
                           "FinOps harness is unavailable")
        request.app.state.session_views.pop(session_id, None)
        return {"status": "closed", "session_id": session_id}

    @app.get("/v1/sessions/{session_id}/history")
    async def get_history(session_id: str, request: Request,
                          _=Depends(require_auth)):
        effective, _ = get_session(request, session_id)
        return {"session_id": session_id, "history": effective.history(session_id)}

    @app.post("/v1/sessions/{session_id}/cancel")
    async def cancel_session(session_id: str, request: Request,
                             _=Depends(require_auth)):
        effective, _ = get_session(request, session_id)
        return {"session_id": session_id, "cancelled": bool(effective.cancel(session_id))}

    async def handle_question(request: Request, session_id: str,
                              payload: QuestionRequest, endpoint_route: str):
        get_harness(request)
        _, view = get_session(request, session_id)
        unified = request.app.state.unified
        if unified is None:
            raise APIError(503, "service_unavailable",
                           "FinOps harness is not available")
        with tel.start_as_current_span(
                "finops.ask", {"finops.endpoint_route": endpoint_route}) as span:
            out = await unified.ask(
                payload.question, view, sid=session_id,
                include_report=payload.include_report,
                include_narration=payload.include_narration,
                include_preview=payload.include_preview,
                followup=payload.followup)
            status = out.get("status", "error")
            try:
                span.set_attribute("finops.harness_status", str(status))
                if out.get("behavior"):
                    span.set_attribute("finops.behavior", str(out["behavior"]))
                if out.get("context_used"):
                    span.set_attribute("finops.context_used", True)
                if status != "released":
                    tel.set_span_error(span, f"harness_{status}")
            except Exception:
                pass
        if out.get("status") == "released":
            result = dict(out)
            result["endpoint_route"] = endpoint_route
            result["session_id"] = session_id
            return result
        status = out.get("status", "error")
        status_code, code, message = STATUS_ERRORS.get(
            status, (500, "internal_error", "Internal server error"))
        raise APIError(status_code, code, message,
                       request_id=out.get("request_id"),
                       details={"harness_status": status})

    @app.post("/v1/sessions/{session_id}/questions")
    async def ask_question(session_id: str, payload: QuestionRequest,
                           request: Request, _=Depends(require_auth)):
        return await handle_question(request, session_id, payload, "auto")

    def make_route_handler(route: str):
        async def route_question(session_id: str, payload: QuestionRequest,
                                 request: Request, _=Depends(require_auth)):
            return await handle_question(request, session_id, payload, route)
        return route_question

    for route in ("analytical", "documentary", "hybrid"):
        app.add_api_route(
            f"/v1/sessions/{{session_id}}/questions/{route}",
            make_route_handler(route), methods=["POST"],
            name=f"ask_{route}")

    @app.post("/v1/reporting/preview")
    async def reporting_preview(payload: SelectionRequest, request: Request,
                                _=Depends(require_auth)):
        selection = payload.to_selection()
        ops = request.app.state.operations
        if ops is None:
            raise APIError(503, "service_unavailable", "Operations unavailable")
        return {"selection": selection,
                "preview": ops.preview(selection, settings.root)}

    @app.post("/v1/reporting/narration")
    async def reporting_narration(payload: SelectionRequest, request: Request,
                                  _=Depends(require_auth)):
        selection = payload.to_selection()
        ops = request.app.state.operations
        if ops is None:
            raise APIError(503, "service_unavailable", "Operations unavailable")
        return {"selection": selection,
                "narration": ops.narration(selection, settings.root)}

    return app


app = create_app()
