"""Windows hands-free voice demo. Headset required for automatic barge-in."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from queue import Queue, Empty, Full
import threading
from .__main__ import ROOT, VOICES, Keys, setup_env, check
from .audio import RATE, BLOCK, PiperSpeaker
from .agent import VoiceAgent
from .providers import GroqSTT
from .vad import EnergyVAD
from .context import resolve_followup


class InputQueue:
    def __init__(self, size=100):
        self.queue = Queue(maxsize=size)
        self.lost = threading.Event()

    def callback(self, data, frames, time_info, status):
        if status or frames != BLOCK:
            self.lost.set()
            return
        try:
            self.queue.put_nowait(bytes(data))
        except Full:
            self.lost.set()

    def drain(self):
        result = []
        for _ in range(self.queue.maxsize):
            try:
                result.append(self.queue.get_nowait())
            except Empty:
                break
        lost = self.lost.is_set()
        if lost:
            self.lost.clear()
            return [], True
        return result, False


def listen_allowed(active_turn, stage, headset, recording, pending):
    if pending:
        return False
    return recording or not active_turn or (headset and stage in ("speech", "finops"))


async def run(harness, sd, stt, speaker, keys, selection, args):
    sid = harness.open_session(selection)
    voice = VoiceAgent(harness, sid, stt, speaker)
    detector = EnergyVAD(args.threshold)
    frames = InputQueue()
    turn = None
    pending = None
    turns = 0
    accepted = asyncio.Event()
    context_used = False
    quit_requested = False

    def resolve(text):
        nonlocal context_used
        request, context_used = resolve_followup(text, harness.history(sid))
        print("\nTranscript:", text, flush=True)
        if context_used:
            print("Contextual request:", request, flush=True)
        return request

    async def confirm(text, stop):
        if args.auto_confirm and not context_used:
            print("Auto-confirmed (live API calls authorized).", flush=True)
            return not stop.is_set()
        print("ENTER = confirm request; ESC = discard.", flush=True)
        while not stop.is_set() and not accepted.is_set():
            await asyncio.sleep(.025)
        return accepted.is_set() and not stop.is_set()

    def show_answer(result):
        print("\nValidated answer:\n" + result["answer"], flush=True)
        if args.include_report and result.get("powerbi", {}).get("url"):
            print("Power BI:", result["powerbi"]["url"], flush=True)

    stream = None
    try:
        print("Listening automatically. Q = quit; SPACE/ESC = interrupt/discard.", flush=True)
        while True:
            key = keys.poll()
            if key == "quit":
                quit_requested = True
                pending = None
                detector.reset()
                voice.interrupt()
            elif key in ("space", "escape"):
                voice.interrupt()
                pending = None
                detector.reset()
            elif key == "enter" and voice.stage == "confirmation":
                accepted.set()
            if turn is not None and turn.done():
                print(json.dumps(await turn, ensure_ascii=False), flush=True)
                turn = None
                if not detector.active and pending is None and turns < args.max_turns:
                    print("Listening...", flush=True)
            if (quit_requested or turns >= args.max_turns) and turn is None:
                break
            # Wait for physical inference worker to finish before a new paid STT.
            if (not quit_requested and pending is not None and turn is None
                    and harness.telemetry()["occupied_slots"] == 0):
                if not args.headphones and stream is not None:
                    stream.close()
                    stream = None
                    frames.drain()
                audio, pending = pending, None
                turns += 1
                accepted.clear()
                context_used = False
                print(f"Transcribing turn {turns}/{args.max_turns}...", flush=True)
                turn = asyncio.create_task(voice.turn(audio, confirm, show_answer,
                                  include_report=args.include_report, resolve=resolve))
                await asyncio.sleep(0)
            # In speaker mode release the microphone during STT/inference/TTS.
            if stream is None and turn is None and pending is None and not quit_requested and turns < args.max_turns:
                stream = sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=BLOCK,
                                           device=args.input_device, callback=frames.callback)
                stream.start()
            batch, lost = frames.drain()
            if lost:
                detector.reset()
                print("Audio buffer overflow; incomplete recording discarded.", flush=True)
            allowed = (not quit_requested and turns < args.max_turns and listen_allowed(
                turn is not None, voice.stage, args.headphones, detector.active, pending is not None))
            if not allowed:
                detector.reset()
            else:
                for frame in batch:
                    event, payload = detector.feed(frame)
                    if event == "start":
                        if turn is not None and voice.stage in ("speech", "finops"):
                            voice.interrupt()
                            print("Voice interruption detected.", flush=True)
                        print("Speech detected...", flush=True)
                    elif event == "end":
                        pending = payload
                        print("Speech ended.", flush=True)
                        break
                    elif event == "discard":
                        print("Short noise discarded.", flush=True)
            await asyncio.sleep(.015)
    finally:
        if stream is not None:
            stream.close()
        if turn is not None and not turn.done():
            voice.interrupt()
            await turn
        drained = await harness.aclose()
        if not drained:
            print("A previously running provider request is still draining.", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--live", action="store_true")
    p.add_argument("--language", choices=VOICES, default="en")
    p.add_argument("--weeks", nargs="+", type=int)
    p.add_argument("--headphones", action="store_true", help="enable automatic interruption; headphones required")
    p.add_argument("--auto-confirm", action="store_true", help="authorize automatic API calls for standalone questions")
    p.add_argument("--max-turns", type=int, default=3)
    p.add_argument("--threshold", type=int, default=350)
    p.add_argument("--input-device", type=int)
    p.add_argument("--output-device", type=int)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--include-report", action="store_true")
    a = p.parse_args(argv)
    if not 1 <= a.max_turns <= 12 or not 100 <= a.threshold <= 10000:
        p.error("invalid max-turns or threshold")
    setup_env(ROOT)
    model = a.model_path or ROOT/"models/piper"/(VOICES[a.language]+".onnx")
    stats = check(model)
    if a.check:
        print(json.dumps({**stats, "vad": "local_energy", "auto_confirm": a.auto_confirm,
                          "barge_in": a.headphones, "max_turns": a.max_turns}))
        return 0
    if os.name != "nt" or not a.weeks:
        p.error("Windows and --weeks required")
    if not all(v for k,v in stats.items() if k != "network_calls"):
        p.error("Voice V1 configuration incomplete; run --check")
    from operator_runtime.query_catalog import normalize_selection
    selection = {"mode":"weeks","weeks":a.weeks,"number_of_weeks":len(a.weeks)}
    try:
        normalize_selection(selection)
        import sounddevice as sd
        from piper_tts import PiperVoice
        from finops_app.harness import build_live_harness
        sd.check_input_settings(device=a.input_device, channels=1, dtype="int16", samplerate=RATE)
        speaker = PiperSpeaker(PiperVoice.load(str(model)), sd, a.output_device)
        print("Initializing FinOps V3...", flush=True)
        harness = build_live_harness(ROOT)
        asyncio.run(run(harness, sd, GroqSTT(os.environ["GROQ_API_KEY"], a.language),
                        speaker, Keys(), selection, a))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(json.dumps({"status":"error","error_type":type(e).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
