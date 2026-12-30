"""One voice turn: STT -> explicit transcript confirmation -> gated V3 -> TTS."""
import asyncio
import threading
from time import monotonic
from .audio import validate_audio


class VoiceAgent:
    def __init__(self, harness, session, stt, speaker):
        self.harness, self.session = harness, session
        self.stt, self.speaker = stt, speaker
        self.stop = threading.Event()
        self.stage = "idle"

    def interrupt(self):
        self.stop.set()
        if self.stage == "finops":
            self.harness.cancel(self.session)

    async def _worker(self, function, *args):
        # If an external client cancels the coroutine, suppress delivery and
        # wait for the physical STT/TTS worker to exit before allowing reuse.
        work = asyncio.create_task(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            self.interrupt()
            try:
                await work
            except Exception:
                pass
            raise

    async def turn(self, wav, confirm, on_answer=lambda result: None, *, include_report=False, resolve=lambda text: text):
        if self.stage != "idle":
            return {"status": "voice_busy"}
        self.stop.clear()
        t0 = monotonic()
        times = {}
        def elapsed(t):
            return round((monotonic() - t) * 1000, 1)
        def finish(status, **kwargs):
            return {"status": status, "timing_ms": {**times, "total_after_recording": elapsed(t0)},
                    **kwargs}
        try:
            self.stage = "transcription"
            seconds = validate_audio(wav)
            t = monotonic()
            transcript = await self._worker(self.stt.transcribe, wav)
            times["stt"] = elapsed(t)
            if self.stop.is_set():
                return finish("interrupted")
            transcript = resolve(transcript)
            self.stage = "confirmation"
            t = monotonic()
            accepted = await confirm(transcript, self.stop)
            times["confirmation"] = elapsed(t)
            if self.stop.is_set() or accepted is not True:
                return finish("interrupted" if self.stop.is_set() else "not_confirmed")
            self.stage = "finops"
            t = monotonic()
            result = await self.harness.ask(self.session, transcript, include_report=include_report)
            times["finops"] = elapsed(t)
            if self.stop.is_set():
                return finish("interrupted")
            if (result.get("status") != "released" or
                    result.get("behavior") not in ("answer", "clarify", "abstain") or
                    not isinstance(result.get("answer"), str) or not result["answer"].strip()):
                return finish("not_released", finops_status=result.get("status"))
            # Never rewrite, summarize or translate validated financial amounts for audio.
            on_answer(result)
            self.stage = "speech"
            t = monotonic()
            def first_audio():
                times.setdefault("tts_first_write", elapsed(t))
                times.setdefault("after_recording_first_write", elapsed(t0))
            spoken = await self._worker(self.speaker.speak, result["answer"], self.stop, first_audio)
            times["tts_playback"] = elapsed(t)
            return finish("spoken" if spoken and not self.stop.is_set() else "interrupted",
                          recorded_seconds=seconds)
        except asyncio.CancelledError:
            self.interrupt()
            raise
        except Exception as exc:
            # Do not persist provider bodies, transcripts, secrets or audio.
            return finish("error", stage=self.stage, error_type=type(exc).__name__)
        finally:
            self.stage = "idle"
