import asyncio
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, AsyncMock, MagicMock

from finops_app.voice.audio import wav_bytes, validate_audio, AudioError, Microphone, PiperSpeaker
from finops_app.voice.providers import GroqSTT, SpeechError, URL, MODEL
from finops_app.voice.agent import VoiceAgent

WAV = wav_bytes(b"\x00\x04" * 8000)
ANSWER = "Actual cost | products | Weeks 3-4: 16,514.51 USD"


class AudioTests(unittest.TestCase):
    def test_valid_pcm(self):
        self.assertEqual(validate_audio(WAV), .5)
    def test_silence_and_invalid(self):
        for bad in (b"not wav", wav_bytes(b"\x00\x00" * 8000), wav_bytes(b"\x00\x04" * 100)):
            with self.assertRaises(AudioError):
                validate_audio(bad)
    def test_capture_stop(self):
        sd = Mock()
        stop = threading.Event()
        stream = sd.RawInputStream.return_value = MagicMock()
        def read(_):
            stop.set()
            return b"\x00\x04" * 320, False
        stream.__enter__.return_value.read.side_effect = read
        out = Microphone(sd).record(stop)
        self.assertEqual(out, wav_bytes(b"\x00\x04" * 320))
        self.assertEqual(stream.__enter__.return_value.read.call_count, 1)
    def test_capture_overflow(self):
        sd = Mock()
        sd.RawInputStream.return_value = MagicMock()
        sd.RawInputStream.return_value.__enter__.return_value.read.return_value = (b"", True)
        with self.assertRaises(AudioError):
            Microphone(sd).record(threading.Event())


def chunk():
    return SimpleNamespace(sample_rate=22050, sample_width=2, sample_channels=1,
                           audio_int16_bytes=b"\x00\x04" * 1000)


class SpeakerTests(unittest.TestCase):
    def test_stream_and_exact_text(self):
        voice, sd, cb = Mock(), Mock(), Mock()
        voice.synthesize.return_value = iter([chunk(), chunk()])
        self.assertTrue(PiperSpeaker(voice, sd).speak(ANSWER, threading.Event(), cb))
        voice.synthesize.assert_called_once_with(ANSWER)
        cb.assert_called_once()
        stream = sd.RawOutputStream.return_value
        self.assertGreater(stream.write.call_count, 2)
        stream.stop.assert_called_once()
        stream.close.assert_called_once()
        stream.abort.assert_not_called()
    def test_interrupt_aborts_output(self):
        voice, sd, stop = Mock(), Mock(), threading.Event()
        voice.synthesize.return_value = iter([chunk(), chunk()])
        stream = sd.RawOutputStream.return_value
        stream.write.side_effect = lambda data: stop.set()
        self.assertFalse(PiperSpeaker(voice, sd).speak(ANSWER, stop, Mock()))
        self.assertEqual(stream.write.call_count, 1)
        stream.abort.assert_called_once()
        stream.stop.assert_not_called()
        stream.close.assert_called_once()
    def test_playback_error_aborts(self):
        voice, sd = Mock(), Mock()
        voice.synthesize.return_value = iter([chunk()])
        stream = sd.RawOutputStream.return_value
        stream.write.side_effect = OSError
        with self.assertRaises(OSError):
            PiperSpeaker(voice, sd).speak(ANSWER, threading.Event(), Mock())
        stream.abort.assert_called_once()
        stream.close.assert_called_once()


class STTTests(unittest.TestCase):
    def test_request_language_and_model(self):
        tr = MagicMock()
        response = tr.post.return_value.__enter__.return_value
        response.status_code = 200
        response.json.return_value = {"text": "Question"}
        self.assertEqual(GroqSTT("key", "fr", tr).transcribe(WAV), "Question")
        args, kw = tr.post.call_args
        self.assertEqual(args, (URL,))
        self.assertEqual(kw["data"]["model"], MODEL)
        self.assertEqual(kw["data"]["language"], "fr")
        self.assertEqual(kw["files"]["file"][1], WAV)
        self.assertFalse(kw["allow_redirects"])
    def test_provider_error_redacted_no_retry(self):
        tr = MagicMock()
        tr.post.return_value.__enter__.return_value.status_code = 429
        with self.assertRaisesRegex(SpeechError, "HTTP 429"):
            GroqSTT("PRIVATE", "en", tr).transcribe(WAV)
        self.assertEqual(tr.post.call_count, 1)
        tr.post.side_effect = RuntimeError("PRIVATE")
        with self.assertRaisesRegex(SpeechError, "^Groq transcription failed$"):
            GroqSTT("PRIVATE", "en", tr).transcribe(WAV)
    def test_empty_transcript_rejected(self):
        tr = MagicMock()
        response = tr.post.return_value.__enter__.return_value
        response.status_code = 200
        response.json.return_value = {"text": ""}
        with self.assertRaises(SpeechError):
            GroqSTT("key", "en", tr).transcribe(WAV)
    def test_invalid_audio_never_sent(self):
        tr = Mock()
        with self.assertRaises(AudioError):
            GroqSTT("key", "en", tr).transcribe(b"bad")
        tr.post.assert_not_called()


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.h = Mock()
        self.h.ask = AsyncMock(return_value={"status": "released", "behavior": "answer", "answer": ANSWER})
        self.stt, self.speaker = Mock(), Mock()
        self.stt.transcribe.return_value = "actual cost?"
        def speak(text, stop, cb):
            cb()
            return True
        self.speaker.speak.side_effect = speak
        self.agent = VoiceAgent(self.h, "session", self.stt, self.speaker)
        self.confirm = AsyncMock(return_value=True)
    async def test_gated_answer_exact_and_timing(self):
        out = await self.agent.turn(WAV, self.confirm)
        self.assertEqual(out["status"], "spoken")
        self.h.ask.assert_awaited_once_with("session", "actual cost?", include_report=False)
        self.assertEqual(self.speaker.speak.call_args.args[0], ANSWER)
        self.assertIn("tts_first_write", out["timing_ms"])
        self.assertIn("finops", out["timing_ms"])
    async def test_confirmation_required(self):
        self.confirm.return_value = False
        out = await self.agent.turn(WAV, self.confirm)
        self.assertEqual(out["status"], "not_confirmed")
        self.h.ask.assert_not_awaited()
        self.speaker.speak.assert_not_called()
    async def test_blocked_never_spoken(self):
        self.h.ask.return_value = {"status": "blocked", "answer": "not approved"}
        self.assertEqual((await self.agent.turn(WAV, self.confirm))["status"], "not_released")
        self.speaker.speak.assert_not_called()
    async def test_valid_clarification_is_spoken(self):
        self.h.ask.return_value = {"status": "released", "behavior": "clarify", "answer": "Which product?"}
        self.assertEqual((await self.agent.turn(WAV, self.confirm))["status"], "spoken")
        self.assertEqual(self.speaker.speak.call_args.args[0], "Which product?")
    async def test_interrupt_finops(self):
        entered, leave = asyncio.Event(), asyncio.Event()
        async def ask(*a, **k):
            entered.set()
            await leave.wait()
            return {"status": "released", "behavior": "answer", "answer": ANSWER}
        self.h.ask.side_effect = ask
        turn = asyncio.create_task(self.agent.turn(WAV, self.confirm))
        await entered.wait()
        self.agent.interrupt()
        leave.set()
        self.assertEqual((await turn)["status"], "interrupted")
        self.h.cancel.assert_called_once_with("session")
        self.speaker.speak.assert_not_called()
    async def test_stt_failure_no_paid_finops(self):
        self.stt.transcribe.side_effect = SpeechError("sensitive")
        out = await self.agent.turn(WAV, self.confirm)
        self.assertEqual(out["stage"], "transcription")
        self.assertNotIn("sensitive", str(out))
        self.h.ask.assert_not_awaited()
    async def test_busy_turn_rejected(self):
        entered, leave = asyncio.Event(), asyncio.Event()
        async def confirm(*a):
            entered.set()
            await leave.wait()
            return False
        turn = asyncio.create_task(self.agent.turn(WAV, confirm))
        await entered.wait()
        self.assertEqual((await self.agent.turn(WAV, self.confirm))["status"], "voice_busy")
        leave.set()
        await turn
