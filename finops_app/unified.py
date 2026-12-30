"""Unified application facade: V3 harness, sessions, reporting, Power BI and voice."""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from . import reporting
from .operations import ConfirmationRequired, FinOpsOperations, OPERATION_TOKENS
from .powerbi import PowerBIConfig, PowerBIConnector, PowerBIError
from .selection import (
    SelectionError,
    canonical_selection,
    engine_selection,
    prompt_selection,
    selection_label,
)
from .voice.context import resolve_followup

ROOT = Path(__file__).resolve().parents[1]
VOICES = {"en": "en_US-lessac-medium", "fr": "fr_FR-siwis-medium"}


class UnifiedFinOpsApp:
    def __init__(self, root, *, harness=None, connector=None, operations=None,
                 allow_live=None):
        self.root = Path(root)
        self.harness = harness
        if connector is None:
            connector = PowerBIConnector(PowerBIConfig.from_env())
        self.connector = connector
        self.operations = operations or FinOpsOperations(connector)
        self.allow_live = (harness is not None) if allow_live is None else bool(allow_live)

    async def ask(self, question, selection, *, sid=None, include_report=False,
                  include_narration=False, include_preview=False,
                  report_path=None, followup=True):
        canonical = canonical_selection(selection)
        if self.harness is None:
            return {"status": "live_required",
                    "reason": "Start the unified app with --live to run FinOps V3."}
        engine = engine_selection(canonical)
        own_session = sid is None
        if own_session:
            sid = self.harness.open_session(engine)
        resolved_question = question
        context_used = False
        if followup and not own_session:
            resolved_question, context_used = resolve_followup(
                question, self.harness.history(sid))
        try:
            out = await self.harness.ask(
                sid, resolved_question, include_report=include_report)
        finally:
            if own_session and sid in self.harness.sessions:
                try:
                    self.harness.close_session(sid)
                except RuntimeError:
                    # A timed-out synchronous worker still owns the slot.
                    pass
        if context_used:
            out["context_used"] = True
        if out.get("status") != "released":
            return out
        out["selection"] = canonical
        if include_narration:
            try:
                out["narration"] = reporting.generate_narration(canonical, self.root)
            except Exception as exc:
                out["narration_error"] = type(exc).__name__
        if include_preview:
            try:
                out["preview"] = reporting.preview_summary(canonical, self.root)
            except Exception as exc:
                out["preview_error"] = type(exc).__name__
        if report_path:
            report = reporting.format_report({
                "selection": canonical,
                "result": out,
                "narration": out.get("narration"),
                "preview": out.get("preview"),
                "powerbi": out.get("powerbi"),
                "root": self.root,
            })
            out["report_file"] = reporting.write_report(report_path, report)
        return out

    def _default_report_path(self):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return self.root / "outputs" / "reports" / f"unified_report_{stamp}.md"

    async def run_interactive(self, *, selection=None, input_fn=input,
                              output_fn=print, include_report=False):
        if selection is None:
            selection = prompt_selection(input_fn, output_fn)
        canonical = canonical_selection(selection)
        harness = self.harness
        sid = (harness.open_session(engine_selection(canonical))
               if harness is not None else None)
        output_fn(f"FinOps unified shell — {selection_label(canonical)}")
        output_fn("Type a question, or /help for commands.")
        if harness is None:
            output_fn("Offline mode: questions and network operations require --live.")
        turns = 0
        last_result = None
        try:
            while True:
                try:
                    line = input_fn("finops> ")
                except (EOFError, KeyboardInterrupt):
                    break
                line = str(line).strip()
                if not line:
                    continue
                if line in ("/quit", "/exit"):
                    break
                if line == "/help":
                    output_fn("Commands: /history /preview /narration /report /powerbi "
                              "/check /powerbi-history /refresh /update-views /voice "
                              "/selection /quit")
                    continue
                if line == "/selection":
                    output_fn(json.dumps({"selection": canonical,
                                          "label": selection_label(canonical)},
                                         ensure_ascii=False))
                    continue
                if line == "/history":
                    history = harness.history(sid) if harness is not None and sid else []
                    output_fn(json.dumps(history, ensure_ascii=False))
                    continue
                if line == "/preview":
                    try:
                        out = self.operations.preview(canonical, self.root)
                    except Exception as exc:
                        out = {"status": "error", "error_type": type(exc).__name__}
                    output_fn(json.dumps(out, ensure_ascii=False))
                    continue
                if line == "/narration":
                    try:
                        output_fn(self.operations.narration(canonical, self.root))
                    except Exception as exc:
                        output_fn(json.dumps({"status": "error",
                                              "error_type": type(exc).__name__}))
                    continue
                if line == "/report":
                    try:
                        narration = (last_result or {}).get("narration")
                        if narration is None:
                            narration = self.operations.narration(canonical, self.root)
                        report = reporting.format_report({
                            "selection": canonical,
                            "result": last_result,
                            "narration": narration,
                            "preview": self.operations.preview(canonical, self.root),
                            "powerbi": (last_result or {}).get("powerbi"),
                        })
                        path = reporting.write_report(
                            self._default_report_path(), report)
                        output_fn(json.dumps({"status": "written", "report_file": path},
                                             ensure_ascii=False))
                    except Exception as exc:
                        output_fn(json.dumps({"status": "error",
                                              "error_type": type(exc).__name__}))
                    continue
                if line == "/powerbi":
                    try:
                        output_fn(json.dumps(self.operations.powerbi_report(),
                                             ensure_ascii=False))
                    except Exception as exc:
                        output_fn(json.dumps({"status": "error",
                                              "error_type": type(exc).__name__}))
                    continue
                if line == "/check":
                    try:
                        output_fn(json.dumps(self.operations.powerbi_check(),
                                             ensure_ascii=False))
                    except Exception as exc:
                        output_fn(json.dumps({"status": "error",
                                              "error_type": type(exc).__name__}))
                    continue
                if line == "/powerbi-history":
                    if not self.allow_live:
                        output_fn(json.dumps({"status": "live_required",
                                              "operation": "powerbi_history"}))
                        continue
                    try:
                        output_fn(json.dumps(self.operations.powerbi_history(),
                                             ensure_ascii=False))
                    except PowerBIError as exc:
                        output_fn(json.dumps({"status": "error", "reason": str(exc)}))
                    except Exception as exc:
                        output_fn(json.dumps({"status": "error",
                                              "error_type": type(exc).__name__}))
                    continue
                if line in ("/refresh", "/update-views"):
                    operation = ("refresh_powerbi" if line == "/refresh"
                                 else "update_powerbi_views")
                    if not self.allow_live:
                        output_fn(json.dumps({"status": "live_required",
                                              "operation": operation}))
                        continue
                    token = OPERATION_TOKENS[operation]
                    try:
                        typed = input_fn(
                            f"Type {token} to confirm {operation} (anything else cancels): ")
                        if operation == "refresh_powerbi":
                            out = self.operations.refresh_powerbi(
                                confirmation=str(typed).strip())
                        else:
                            out = self.operations.update_powerbi_views(
                                canonical, confirmation=str(typed).strip())
                        output_fn(json.dumps(out, ensure_ascii=False))
                    except ConfirmationRequired:
                        output_fn(json.dumps({"status": "confirmation_required",
                                              "operation": operation}))
                    except Exception as exc:
                        output_fn(json.dumps({"status": "error",
                                              "operation": operation,
                                              "error_type": type(exc).__name__}))
                    continue
                if line == "/voice":
                    output_fn("Offline voice check: python -m finops_app voice --check")
                    output_fn("Live voice (microphone/speakers local): python -m finops_app "
                              "voice --live --selection-json '"
                              + json.dumps(canonical, separators=(",", ":")) + "'")
                    continue
                if line.startswith("/"):
                    output_fn("Unknown command. Type /help.")
                    continue
                if harness is None:
                    out = {"status": "live_required",
                           "reason": "Start the unified app with --live to run FinOps V3."}
                    output_fn(json.dumps(out, ensure_ascii=False))
                    continue
                out = await self.ask(
                    line, canonical, sid=sid, include_report=include_report,
                    followup=True)
                turns += 1
                if out.get("status") == "released":
                    last_result = out
                    output_fn(f"[released:{out.get('behavior')}] "
                              f"request_id={out.get('request_id')}")
                    output_fn(out.get("answer", ""))
                    if out.get("powerbi", {}).get("url"):
                        output_fn("Power BI: " + out["powerbi"]["url"])
                    if out.get("context_used"):
                        output_fn("Context: previous confirmed question reused.")
                else:
                    output_fn(json.dumps(out, ensure_ascii=False))
        finally:
            if harness is not None and sid is not None:
                try:
                    harness.close_session(sid)
                except RuntimeError:
                    pass
        return {"status": "closed", "turns": turns, "selection": canonical}


def build_voice_namespace(*, language="en", headphones=False, auto_confirm=False,
                          max_turns=3, threshold=350, input_device=None,
                          output_device=None, include_report=False):
    return SimpleNamespace(
        language=language, headphones=headphones, auto_confirm=auto_confirm,
        max_turns=max_turns, threshold=threshold, input_device=input_device,
        output_device=output_device, include_report=include_report)


def launch_voice(selection, *, live=False, language="en", model_path=None,
                 headphones=False, auto_confirm=False, max_turns=3,
                 threshold=350, input_device=None, output_device=None,
                 include_report=False, root=None):
    """Reuse the existing Voice Agent V2 (VAD, Groq STT, Piper TTS) client.

    The API/container never opens the Windows microphone; this function runs on
    the local Windows client only. Non-live mode is a configuration check.
    """
    if language not in VOICES:
        raise ValueError("voice language must be en or fr")
    if not 1 <= int(max_turns) <= 12 or not 100 <= int(threshold) <= 10000:
        raise ValueError("invalid max_turns or threshold")
    root = Path(root) if root is not None else ROOT
    from .voice.__main__ import check, setup_env
    model = Path(model_path) if model_path is not None else (
        root / "models" / "piper" / (VOICES[language] + ".onnx"))
    if not live:
        stats = check(model)
        stats["network_calls"] = 0
        return stats
    canonical = canonical_selection(selection)
    if os.name != "nt":
        raise RuntimeError("live voice client currently requires Windows")
    setup_env(root)
    stats = check(model)
    needed = ("groq_key_configured", "openai_key_configured",
              "sounddevice_installed", "piper_installed",
              "voice_model_present", "voice_config_present")
    missing = [name for name in needed if not stats.get(name)]
    if missing:
        raise RuntimeError("voice configuration incomplete: " + ", ".join(missing))
    import sounddevice as sd
    from piper_tts import PiperVoice
    from .harness import build_live_harness
    from .voice.audio import PiperSpeaker, RATE
    from .voice.handsfree import run
    from .voice.providers import GroqSTT
    from .voice.__main__ import Keys
    sd.check_input_settings(device=input_device, channels=1, dtype="int16",
                            samplerate=RATE)
    speaker = PiperSpeaker(PiperVoice.load(str(model)), sd, output_device)
    harness = build_live_harness(root)
    stt = GroqSTT(os.environ["GROQ_API_KEY"], language)
    args = build_voice_namespace(
        language=language, headphones=headphones, auto_confirm=auto_confirm,
        max_turns=max_turns, threshold=threshold, input_device=input_device,
        output_device=output_device, include_report=include_report)
    asyncio.run(run(harness, sd, stt, speaker, Keys(), canonical, args))
    return {"status": "closed", "selection": canonical}
