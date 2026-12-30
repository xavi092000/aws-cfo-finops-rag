"""Local audio replay of the user's previously validated demonstration answer."""
import argparse
from pathlib import Path
import threading
import json
from .audio import PiperSpeaker, Microphone
from .spoken import spoken_text

DEMO = (
    "Ranking: 1 service entities, products scope, highest to lowest actual cost.\n"
    "- Actual cost | products | Week 3 and Week 4 | all entities: 16,514.51 USD\n"
    "- Actual cost | products | Week 3 and Week 4 | service: Bedrock | rank 1: 13,704.61 USD"
)
ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after-mic", action="store_true",
                   help="open the mic for one second then discard audio before playback")
    p.add_argument("--input-device", type=int)
    p.add_argument("--output-device", type=int)
    p.add_argument("--model-path", type=Path,
                   default=ROOT/"models/piper/en_US-lessac-medium.onnx")
    args = p.parse_args()
    import sounddevice as sd
    from piper_tts import PiperVoice
    if args.after_mic:
        print("Local microphone routing test (one second; not sent or saved).", flush=True)
        stop = threading.Event()
        timer = threading.Timer(1.0, stop.set)
        timer.start()
        try:
            Microphone(sd, args.input_device).record(stop)
        finally:
            timer.cancel()
    print("Replaying the previously validated answer locally:\n" + spoken_text(DEMO), flush=True)
    voice = PiperVoice.load(str(args.model_path))
    result = PiperSpeaker(voice, sd, args.output_device).speak(
        DEMO, threading.Event(), lambda: print("Audio started", flush=True))
    print(json.dumps({"status": "spoken" if result else "interrupted", "network_calls": 0}))
    return 0 if result else 1


if __name__ == "__main__":
    raise SystemExit(main())
