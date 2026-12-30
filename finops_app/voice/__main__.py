"""Windows microphone demo. --check is offline; --live explicitly permits API calls."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import threading

from .audio import Microphone, PiperSpeaker, RATE, MAX_SECONDS
from .providers import GroqSTT
from .agent import VoiceAgent

ROOT = Path(__file__).resolve().parents[2]
VOICES = {"en": "en_US-lessac-medium", "fr": "fr_FR-siwis-medium"}


def setup_env(root):
    from dotenv import load_dotenv
    load_dotenv(root / ".env", override=False)
    load_dotenv(root.parent / ".env", override=False)


def check(model):
    return {"groq_key_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "openai_key_configured": bool(os.getenv("OPENAI_API_KEY", "").strip()),
            "sounddevice_installed": importlib.util.find_spec("sounddevice") is not None,
            "piper_installed": importlib.util.find_spec("piper_tts") is not None,
            "voice_model_present": model.is_file(),
            "voice_config_present": Path(str(model) + ".json").is_file(),
            "network_calls": 0}


class Keys:
    def __init__(self):
        import msvcrt
        self.console = msvcrt

    def poll(self):
        if not self.console.kbhit():
            return None
        key = self.console.getwch()
        if key in ("\x00", "\xe0"):  # discard Windows extended key
            self.console.getwch()
            return None
        return {"\r": "enter", "\x1b": "escape", " ": "space",
                "q": "quit", "Q": "quit"}.get(key)

    async def wait(self, allowed):
        while True:
            key = self.poll()
            if key in allowed:
                return key
            await asyncio.sleep(.025)


async def record(mic, keys):
    stop = threading.Event()
    task = asyncio.create_task(asyncio.to_thread(mic.record, stop))
    discard = False
    quit_requested = False
    print(f"Recording (max {MAX_SECONDS}s). ENTER = finish; ESC = discard.", flush=True)
    try:
        while not task.done():
            key = keys.poll()
            if key in ("enter", "escape", "quit"):
                stop.set()
                discard = key != "enter"
                quit_requested = key == "quit"
                break
            await asyncio.sleep(.025)
        wav = await task
        return (None if discard else wav), quit_requested
    finally:
        stop.set()


async def conversation(harness, mic, stt, speaker, keys, selection, include_report):
    session = harness.open_session(selection)
    voice = VoiceAgent(harness, session, stt, speaker)
    try:
        while True:
            print("\nENTER = new voice question; Q = quit.", flush=True)
            if await keys.wait({"enter", "quit"}) == "quit":
                break
            try:
                wav, quit_requested = await record(mic, keys)
            except Exception as exc:
                print("Microphone error:", type(exc).__name__, flush=True)
                continue
            if quit_requested:
                break
            if wav is None:
                continue
            accepted = asyncio.Event()
            async def confirm(transcript, stop):
                print("\nTranscript:", transcript, flush=True)
                print("ENTER = confirm and execute (OpenAI charges may apply); ESC = discard.", flush=True)
                while not stop.is_set() and not accepted.is_set():
                    await asyncio.sleep(.025)
                return accepted.is_set() and not stop.is_set()
            def show_answer(result):
                print("\nValidated answer:\n" + result["answer"], flush=True)
                if result.get("powerbi", {}).get("url"):
                    print("Power BI link (period not verified):", result["powerbi"]["url"], flush=True)
                print("SPACE or ESC = interrupt audio.", flush=True)
            print("Transcribing... SPACE/ESC = cancel.", flush=True)
            turn = asyncio.create_task(voice.turn(wav, confirm, show_answer, include_report=include_report))
            await asyncio.sleep(0)  # initialize the turn before reading interruption keys
            quit_requested = False
            while not turn.done():
                key = keys.poll()
                if key == "quit":
                    quit_requested = True
                    voice.interrupt()
                elif key in ("escape", "space"):
                    voice.interrupt()
                elif key == "enter" and voice.stage == "confirmation":
                    accepted.set()
                await asyncio.sleep(.025)
            print(json.dumps(await turn, ensure_ascii=False), flush=True)
            if quit_requested:
                break
    finally:
        drained = await harness.aclose()
        if not drained:
            print("Waiting for an already-running provider call to finish.", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--check", action="store_true")
    m.add_argument("--devices", action="store_true")
    m.add_argument("--live", action="store_true")
    m.add_argument("--speaker-test", action="store_true")
    p.add_argument("--language", choices=VOICES, default="en")
    p.add_argument("--model-path", type=Path)
    p.add_argument("--weeks", type=int, nargs="+")
    p.add_argument("--input-device", type=int)
    p.add_argument("--output-device", type=int)
    p.add_argument("--include-report", action="store_true")
    a = p.parse_args(argv)
    setup_env(ROOT)
    model = a.model_path or ROOT / "models" / "piper" / (VOICES[a.language] + ".onnx")
    stats = check(model)
    if a.check:
        print(json.dumps(stats))
        return 0
    if not stats["sounddevice_installed"]:
        p.error("sounddevice is not installed")
    import sounddevice as sd
    if a.devices:
        print(sd.query_devices())
        return 0
    needed = ("piper_installed", "voice_model_present", "voice_config_present")
    if a.live:
        needed += ("groq_key_configured", "openai_key_configured")
        if not a.weeks:
            p.error("--weeks is required for live operation")
        from operator_runtime.query_catalog import normalize_selection
        selection = {"mode": "weeks", "weeks": a.weeks, "number_of_weeks": len(a.weeks)}
        try:
            normalize_selection(selection)
        except ValueError:
            p.error("weeks must be distinct values from 1 to 12")
    missing = [k for k in needed if not stats[k]]
    if missing:
        p.error("missing setup: " + ", ".join(missing))
    try:
        if a.live:
            if os.name != "nt":
                p.error("live console currently requires Windows")
            sd.check_input_settings(device=a.input_device, channels=1, dtype="int16", samplerate=RATE)
        from piper_tts import PiperVoice
        voice = PiperVoice.load(str(model))
        speaker = PiperSpeaker(voice, sd, a.output_device)
        if a.speaker_test:
            phrase = ("Voice test. Actual cost: sixteen dollars and fifty cents."
                      if a.language == "en" else
                      "Test vocal. Coût réel : seize dollars et cinquante cents.")
            ok = speaker.speak(phrase, threading.Event(), lambda: None)
            print(json.dumps({"status": "speaker_test_ok" if ok else "interrupted",
                              "network_calls": 0}))
            return 0 if ok else 1
        from finops_app.harness import build_live_harness
        print("Initializing FinOps V3 (local models)...", flush=True)
        harness = build_live_harness(ROOT)
        asyncio.run(conversation(harness, Microphone(sd, a.input_device),
                    GroqSTT(os.environ["GROQ_API_KEY"], a.language), speaker, Keys(),
                    selection, a.include_report))
        return 0
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
