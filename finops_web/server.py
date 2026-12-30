"""Same-origin local UI; no change to the existing V3 engine or API."""
import io
import os
import wave
import threading
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Query, Request
from fastapi.responses import Response, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(ROOT.parent / ".env", override=False)

from finops_app.api import APIError, app, require_auth, SelectionRequest
from finops_app.selection import (
    SelectionError,
    canonical_selection,
    selection_label,
    validate_days,
    validate_months,
    validate_weeks,
)
from finops_app.voice.providers import GroqSTT, MODEL as STT_MODEL, URL as STT_URL
from finops_app.voice.audio import RATE as AUDIO_RATE, BLOCK as AUDIO_BLOCK, MAX_SECONDS, validate_audio
from finops_app.voice.vad import EnergyVAD
from finops_app.voice.spoken import spoken_text
from finops_web import presentation
from finops_web.simulation import OperationError, SimulationManager
from finops_web.live_sync import Config as LiveConfig, LiveManager

VOICES = {"en": "en_US-lessac-medium", "fr": "fr_FR-siwis-medium"}
MAX_WAV = AUDIO_RATE * MAX_SECONDS * 2 + 4096
speech_lock = threading.Lock()
stt_lock = threading.Lock()
voices = {}


def _voice_contract():
    """Public voice metadata: never includes keys, URLs with secrets or audio."""
    vad = EnergyVAD()
    return {
        "vad": {
            "source": "finops_app.voice.vad.EnergyVAD (same parameters)",
            "threshold": vad.threshold,
            "start_frames": vad.start_frames,
            "end_frames": vad.end_frames,
            "pre_frames": vad.pre_frames,
            "min_voiced": vad.min_voiced,
            "max_frames": vad.max_frames,
            "frame_ms": round(AUDIO_BLOCK / AUDIO_RATE * 1000),
            "sample_rate": AUDIO_RATE,
            "max_seconds": MAX_SECONDS,
        },
        "modes": {
            "dictation": "Transcription placée dans le brouillon ; envoi manuel uniquement.",
            "handsfree": "Après finalisation (silence VAD), envoi automatique vers la conversation uniquement, jamais vers une confirmation d'opération.",
        },
        "stt": {
            "service": "Groq Whisper",
            "model": STT_MODEL,
            "endpoint_host": "api.groq.com",
            "server_side": True,
            "audio_leaves_machine": True,
            "key_in_browser": False,
            "max_seconds": MAX_SECONDS,
        },
        "tts": {
            "service": "Piper",
            "runs_on": "Hôte du serveur local (modèle ONNX local)",
            "cloud_tts": False,
            "paid_call": False,
        },
        "memory": {
            "scope": "Mémoire conversationnelle du harness limitée à la session ; sessions isolées entre elles.",
            "database": False,
            "audio_stored": False,
        },
        "transparency": [
            "Le micro n'est capté qu'après activation explicite ; l'audio est mis en mémoire du navigateur puis envoyé au serveur local.",
            "La transcription est envoyée par le serveur à Groq Whisper (api.groq.com) : le clip audio quitte cette machine. La clé reste côté serveur.",
            "Piper s'exécute localement sur l'hôte du serveur ; aucune synthèse cloud payante n'est utilisée.",
            "La question transcrite est transmise au harness FinOps configuré (fournisseur LLM éventuel) ; les réponses sont filtrées par les Validation Gates.",
            "Les clips audio et transcriptions ne sont pas journalisés par ce serveur ; la mémoire est limitée à la session et non persistée en base.",
            "Pas de barge-in vocal : l'écoute est suspendue pendant toute lecture audio ; utilisez Stop audio puis parlez.",
            "En cas d'échec micro, STT ou TTS, le texte et les commandes restent disponibles.",
        ],
    }

INTRO_TEXT = (
    "Welcome to the FinOps AI assistant. This pipeline helps you configure "
    "your financial analysis within the period of your choosing. First, provide "
    "a local display name. Then select your analysis mode: days, weeks, or "
    "months. Important rule: Week 1 includes a holiday shutdown period. Monday "
    "and Tuesday of Week 1 are unavailable for analysis; operational selection "
    "for Week 1 starts on Wednesday. I will guide you step by step. You can "
    "change any choice before execution."
)

def origin_guard(request: Request):
    origin = request.headers.get("origin")
    if origin and origin not in {"http://127.0.0.1:8000", "http://localhost:8000", "http://127.0.0.1:8001", "http://localhost:8001"}:
        raise HTTPException(403, "Local browser only")
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site request rejected")

def synthesize(text, language):
    if not speech_lock.acquire(blocking=False):
        raise ValueError("Speech already in progress")
    try:
        from piper_tts import PiperVoice
        if language not in voices:
            model = ROOT / "models" / "piper" / (VOICES[language] + ".onnx")
            if not model.is_file():
                raise ValueError("Local voice model unavailable")
            voices[language] = PiperVoice.load(str(model))
        result = io.BytesIO()
        fmt = None
        size = 0
        with wave.open(result, "wb") as out:
            for chunk in voices[language].synthesize(spoken_text(text)):
                current = (chunk.sample_rate, chunk.sample_width, chunk.sample_channels)
                if current[1:] != (2, 1) or not 8000 <= current[0] <= 96000:
                    raise ValueError("Invalid audio format")
                if fmt is None:
                    fmt = current
                    out.setparams((1, 2, fmt[0], 0, "NONE", "not compressed"))
                if fmt != current:
                    raise ValueError("Audio format changed")
                raw = chunk.audio_int16_bytes
                size += len(raw)
                if size > 20_000_000 or len(raw) % 2:
                    raise ValueError("Audio output exceeds limit")
                out.writeframesraw(raw)
            if not size:
                raise ValueError("No speech produced")
        return result.getvalue()
    finally:
        speech_lock.release()

def transcribe(data, language):
    if not stt_lock.acquire(blocking=False):
        raise ValueError("Transcription already in progress")
    try:
        return GroqSTT(os.environ.get("GROQ_API_KEY", ""), language).transcribe(data)
    finally:
        stt_lock.release()

def released_answer(history, expected):
    if not history or not isinstance(expected, str) or len(expected) > 16000:
        raise ValueError("No released answer")
    for item in reversed(history):
        if item.get("behavior") in ("answer", "clarify", "abstain") and item.get("answer") == expected:
            return expected
    raise ValueError("Answer is not in the released history")

class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    answer: str
    language: Literal["en", "fr"] = "en"

class NarrationAudioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    selection: SelectionRequest
    segment_index: int = Field(ge=0, le=50)
    language: Literal["en", "fr"] = "en"
    analysis_id: str = Field(min_length=1, max_length=64)

class DraftSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["days", "weeks", "months"]
    block: str | None = None
    week: int | None = None
    days: int | None = None
    weeks: list[int] | None = None
    monthly_block: str | None = None

class OperationPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(min_length=1, max_length=128)
    operation: Literal["update_powerbi_views", "refresh_powerbi"]
    refresh_mode: Literal["manual", "automatic"] = "manual"

class OperationExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(min_length=1, max_length=128)
    preview_id: str = Field(min_length=1, max_length=256)
    confirmation: str = ""
    refresh_mode: Literal["manual", "automatic"] | None = None

class OperationCancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(min_length=1, max_length=128)
    preview_id: str = Field(min_length=1, max_length=256)

class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(min_length=1, max_length=128)


def _settings_root(request: Request) -> Path:
    settings = getattr(request.app.state, "settings", None)
    root = getattr(settings, "root", ROOT)
    return Path(root)


def _active_session_selection(request: Request, session_id: str):
    harness = getattr(request.app.state, "harness", None)
    if harness is None or getattr(harness, "closed", False):
        raise APIError(503, "service_unavailable", "FinOps harness is not available")
    sessions = getattr(harness, "sessions", None)
    if not isinstance(sessions, dict) or session_id not in sessions:
        raise APIError(404, "session_not_found", "Session not found")
    views = getattr(request.app.state, "session_views", {}) or {}
    view = views.get(session_id)
    if view is None:
        view = getattr(sessions[session_id], "selection", None)
    try:
        return canonical_selection(view)
    except Exception:
        raise APIError(409, "invalid_session_selection",
                       "Session selection is unavailable") from None


def _simulation_manager(request: Request) -> SimulationManager:
    manager = getattr(request.app.state, "web_sim", None)
    if manager is None:
        connector = getattr(request.app.state, "connector", None)
        config = getattr(connector, "config", None)
        target = {
            "workspace_id": getattr(config, "workspace_id", "") if config else "",
            "dataset_id": getattr(config, "dataset_id", "") if config else "",
        }
        manager = SimulationManager(target=target)
        request.app.state.web_sim = manager
    return manager


class LivePreviewRequest(SessionRequest):
    refresh_mode: Literal["manual", "automatic"] = "manual"

class LiveExecuteRequest(LivePreviewRequest):
    preview_id: str = Field(min_length=1, max_length=256)
    confirmation: str = Field(max_length=128)

class LiveStatusRequest(SessionRequest):
    preview_id: str = Field(min_length=1, max_length=256)

_live_lock = threading.Lock()

def live_enabled():
    return os.getenv("FINOPS_LIVE_SYNC", "") == "1"

def live_origin(request: Request):
    # No remote browser access, even if bound to a public interface.
    if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        raise APIError(403, "local_only", "Live sync requires a local browser")
    if request.headers.get("origin") != f"http://{request.url.netloc}":
        raise APIError(403, "origin_required", "Same-origin local browser required")
    origin_guard(request)

def live_manager(request: Request):
    if not live_enabled():
        raise APIError(403, "live_disabled", "Live synchronization is disabled")
    with _live_lock:
        manager = getattr(request.app.state, "live_sync", None)
        if manager is None:
            config = LiveConfig.from_env()
            if not config.ready():
                raise APIError(503, "live_unconfigured", "Check Athena and Power BI configuration")
            manager = LiveManager(config, pending_path=_settings_root(request) / "outputs" / "live_sync_pending.json")
            request.app.state.live_sync = manager
        return manager

@app.post("/ui-api/live/preview", dependencies=[Depends(require_auth), Depends(live_origin)])
async def live_preview(payload: LivePreviewRequest, request: Request):
    manager = live_manager(request)
    selection = _active_session_selection(request, payload.session_id)
    try:
        return await run_in_threadpool(manager.prepare, payload.session_id, selection, payload.refresh_mode)
    except OperationError as exc:
        _raise_operation(exc)

@app.post("/ui-api/live/execute", dependencies=[Depends(require_auth), Depends(live_origin)])
async def live_execute(payload: LiveExecuteRequest, request: Request):
    manager = live_manager(request)
    selection = _active_session_selection(request, payload.session_id)
    try:
        return await run_in_threadpool(manager.execute, payload.session_id, payload.preview_id,
                                       payload.confirmation, selection, payload.refresh_mode)
    except OperationError as exc:
        _raise_operation(exc)

@app.post("/ui-api/live/status", dependencies=[Depends(require_auth), Depends(live_origin)])
async def live_status(payload: LiveStatusRequest, request: Request):
    manager = live_manager(request)
    try:
        return await run_in_threadpool(manager.status, payload.session_id, payload.preview_id)
    except OperationError as exc:
        _raise_operation(exc)

def _raise_operation(error: OperationError):
    raise APIError(error.status_code, error.code, error.message,
                   details=error.details)


@app.get("/ui-api/config", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def config(request: Request):
    connector = request.app.state.connector
    return {"report": connector.report(), "groq_ready": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "voices": {k: (ROOT / "models" / "piper" / (v + ".onnx")).is_file() for k,v in VOICES.items()},
            "simulation": True,
            "live_sync": {"enabled": live_enabled(), "configured": LiveConfig.from_env().ready() if live_enabled() else False},
            "simulation_notice": "AWS/Athena et Power BI sont simulés dans ce parcours. "
                                 "Aucune requête réelle ni synchronisation.",
            "intro_text": INTRO_TEXT,
            "voice": _voice_contract()}

@app.post("/ui-api/selection/validate", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def validate_selection(payload: DraftSelectionRequest):
    try:
        if payload.mode == "days":
            if payload.block is None or payload.week is None or payload.days is None:
                raise SelectionError("Choose a block, one week and a number of days")
            selection = validate_days(payload.block, payload.week, payload.days)
            label = selection_label(selection)
            if selection["week"] == 1:
                message = (f"Valid selection. Block {payload.block.upper()}, week 1: {label}. "
                           "Monday and Tuesday of Week 1 are excluded due to the holiday shutdown.")
            else:
                message = f"Valid selection. Block {payload.block.upper()}, week {selection['week']}: {label}."
        elif payload.mode == "weeks":
            if payload.block is None or payload.weeks is None:
                raise SelectionError("Choose a block and 1 to 3 consecutive weeks")
            selection = validate_weeks(payload.block, payload.weeks)
            label = selection_label(selection)
            if 1 in selection["weeks"]:
                message = (f"Valid selection. Block {payload.block.upper()}, weeks {selection['weeks']}. "
                           "Reminder: Week 1 includes a holiday shutdown, so Monday and Tuesday "
                           "are non-operational days.")
            else:
                message = f"Valid selection. Block {payload.block.upper()}, weeks {selection['weeks']}."
        else:
            if payload.monthly_block is None:
                raise SelectionError("Choose a monthly block: A, B, C, AB, BC or ABC")
            selection = validate_months(payload.monthly_block)
            label = selection_label(selection)
            if selection["monthly_block"] in {"A", "AB", "ABC"}:
                message = (f"Valid selection. Monthly block {selection['monthly_block']}. "
                           "Reminder: Week 1 inside this monthly scope includes a holiday shutdown, "
                           "so Monday and Tuesday are non-operational days.")
            else:
                message = f"Valid selection. Monthly block {selection['monthly_block']}."
        return {"selection": selection, "label": label, "message": message}
    except SelectionError as exc:
        raise APIError(422, "invalid_selection", str(exc)) from None

@app.post("/ui-api/analysis", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def analysis(payload: SelectionRequest, request: Request):
    selection = payload.to_selection()
    try:
        return await run_in_threadpool(
            presentation.build_analysis, selection, _settings_root(request))
    except Exception as exc:
        raise APIError(503, "analysis_unavailable",
                       "Local analysis preview is unavailable",
                       details={"error_type": type(exc).__name__}) from None

@app.post("/ui-api/operations/preview", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def operation_preview(payload: OperationPreviewRequest, request: Request):
    selection = _active_session_selection(request, payload.session_id)
    manager = _simulation_manager(request)
    try:
        return await run_in_threadpool(
            manager.prepare_preview, payload.session_id, selection,
            payload.operation, payload.refresh_mode)
    except OperationError as exc:
        _raise_operation(exc)

@app.post("/ui-api/operations/execute", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def operation_execute(payload: OperationExecuteRequest, request: Request):
    selection = _active_session_selection(request, payload.session_id)
    manager = _simulation_manager(request)
    try:
        return await run_in_threadpool(
            manager.execute, payload.session_id, payload.preview_id,
            payload.confirmation, current_selection=selection,
            refresh_mode=payload.refresh_mode)
    except OperationError as exc:
        _raise_operation(exc)

@app.post("/ui-api/operations/cancel", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def operation_cancel(payload: OperationCancelRequest, request: Request):
    _active_session_selection(request, payload.session_id)
    manager = _simulation_manager(request)
    try:
        return await run_in_threadpool(
            manager.cancel_preview, payload.session_id, payload.preview_id)
    except OperationError as exc:
        _raise_operation(exc)

@app.get("/ui-api/operations/state", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def operation_state(request: Request,
                          session_id: str = Query(min_length=1, max_length=128)):
    _active_session_selection(request, session_id)
    manager = _simulation_manager(request)
    return manager.refresh_state(session_id)

@app.post("/ui-api/operations/auto-stop", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def operation_auto_stop(payload: SessionRequest, request: Request):
    _active_session_selection(request, payload.session_id)
    manager = _simulation_manager(request)
    return manager.stop_refresh(payload.session_id)

@app.post("/ui-api/transcribe", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def stt(request: Request, language: Literal["en", "fr"] = "en"):
    if request.headers.get("content-type", "").split(";")[0] != "audio/wav":
        raise HTTPException(415, "Expected audio/wav")
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > MAX_WAV:
            raise HTTPException(413, "Recording too long")
        data.extend(part)
    try:
        validate_audio(bytes(data))
    except Exception:
        raise HTTPException(422, "Invalid recording") from None
    try:
        return {"text": await run_in_threadpool(transcribe, bytes(data), language)}
    except Exception:
        raise HTTPException(503, "Transcription unavailable; check Groq configuration") from None

@app.post("/ui-api/speech", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def speech(payload: SpeechRequest, request: Request):
    try:
        answer = released_answer(request.app.state.harness.history(payload.session_id), payload.answer)
    except Exception:
        raise HTTPException(422, "No matching released answer") from None
    try:
        data = await run_in_threadpool(synthesize, answer, payload.language)
        return Response(data, media_type="audio/wav", headers={"Cache-Control":"no-store"})
    except Exception:
        raise HTTPException(503, "Local speech unavailable; check Piper model") from None

@app.post("/ui-api/narration-speech", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def narration_speech(payload: SelectionRequest, request: Request, language: Literal["en","fr"]="en"):
    try:
        narration = await run_in_threadpool(request.app.state.operations.narration, payload.to_selection(), request.app.state.settings.root)
        if not isinstance(narration, str) or not narration.strip() or len(narration)>16000:
            raise ValueError("Invalid narration")
        data = await run_in_threadpool(synthesize, narration, language)
        return Response(data, media_type="audio/wav", headers={"Cache-Control":"no-store"})
    except Exception:
        raise HTTPException(503, "Narration audio unavailable") from None

@app.post("/ui-api/narration-audio", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def narration_audio(payload: NarrationAudioRequest, request: Request):
    selection = payload.selection.to_selection()
    try:
        analysis = await run_in_threadpool(
            presentation.build_analysis, selection, _settings_root(request))
    except Exception as exc:
        raise APIError(503, "analysis_unavailable",
                       "Local analysis preview is unavailable",
                       details={"error_type": type(exc).__name__}) from None
    if payload.analysis_id != analysis.get("analysis_id"):
        raise APIError(409, "analysis_changed",
                       "Displayed data changed; refresh the analysis before narration")
    segments = analysis["narration"]["segments"]
    if payload.segment_index >= len(segments):
        raise APIError(422, "invalid_segment", "Unknown narration segment")
    segment = segments[payload.segment_index]
    chart = segment.get("chart")
    if chart is not None:
        # The spoken segment is only valid for the chart that actually carries
        # the same local data identified by analysis_id.
        if chart not in analysis.get("charts", {}):
            raise APIError(422, "invalid_segment", "Narration chart is unavailable")
    text = segment["text"]
    if not isinstance(text, str) or not text.strip() or len(text) > 16000:
        raise APIError(422, "invalid_segment", "Invalid narration segment")
    try:
        data = await run_in_threadpool(synthesize, text, payload.language)
        return Response(data, media_type="audio/wav", headers={"Cache-Control":"no-store"})
    except Exception:
        raise APIError(503, "tts_unavailable",
                       "Narration audio unavailable; text is still displayed") from None

@app.get("/ui-api/intro-speech", dependencies=[Depends(require_auth), Depends(origin_guard)])
async def intro_speech(language: Literal["en", "fr"] = "en"):
    try:
        data = await run_in_threadpool(synthesize, INTRO_TEXT, language)
        return Response(data, media_type="audio/wav", headers={"Cache-Control":"no-store"})
    except Exception:
        raise HTTPException(503, "Intro audio unavailable") from None

@app.get("/", include_in_schema=False)
async def ui_redirect():
    return RedirectResponse("/ui/")

DEFAULT_ALLOWED_HOSTS = (
    "127.0.0.1", "localhost", "api", "finops-api", "*.svc.cluster.local",
)


def _allowed_hosts():
    configured = os.getenv("FINOPS_ALLOWED_HOSTS", "")
    hosts = [item.strip() for item in configured.split(",") if item.strip()]
    return hosts or list(DEFAULT_ALLOWED_HOSTS)


app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())
app.mount("/ui", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="finops-ui")
