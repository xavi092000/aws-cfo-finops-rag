import asyncio
import unittest
from unittest.mock import Mock, AsyncMock

from finops_app.voice.audio import BLOCK, wav_bytes, validate_audio
from finops_app.voice.vad import EnergyVAD
from finops_app.voice.context import resolve_followup, MARKER
from finops_app.voice.handsfree import InputQueue, listen_allowed
from finops_app.voice.agent import VoiceAgent

LOUD = b"\x00\x04" * BLOCK
QUIET = b"\x00\x00" * BLOCK
WAV = wav_bytes(LOUD*25)


def feed(vad, frames):
    return [event for frame in frames if (event := vad.feed(frame))[0] is not None]


class VADTests(unittest.TestCase):
    def test_silence_never_triggers(self):
        self.assertEqual(feed(EnergyVAD(), [QUIET]*100), [])
    def test_start_end_and_preroll(self):
        v = EnergyVAD()
        events = feed(v, [QUIET]*15+[LOUD]*20+[QUIET]*30)
        self.assertEqual([e[0] for e in events], ["start", "end"])
        self.assertGreater(validate_audio(events[1][1]), .5)
    def test_short_transient_discarded(self):
        events = feed(EnergyVAD(), [LOUD]*6+[QUIET]*30)
        self.assertEqual([e[0] for e in events], ["start", "discard"])
        self.assertIsNone(events[-1][1])
    def test_reset_drops_partial(self):
        v = EnergyVAD()
        self.assertEqual(feed(v, [LOUD]*12)[0][0], "start")
        v.reset()
        self.assertEqual(feed(v, [QUIET]*40), [])
    def test_forced_limit_suppresses_continuation(self):
        v = EnergyVAD(max_frames=25)
        events = feed(v, [LOUD]*100)
        self.assertEqual([e[0] for e in events], ["start", "end"])
        self.assertTrue(v.cooldown)
        feed(v, [QUIET]*30)
        self.assertEqual(feed(v, [LOUD]*6)[0][0], "start")
    def test_bad_frame(self):
        with self.assertRaises(ValueError):
            EnergyVAD().feed(b"bad")
    def test_queue_bounded_and_overflow_discarded(self):
        q = InputQueue(size=2)
        for _ in range(3):
            q.callback(LOUD, BLOCK, None, None)
        self.assertEqual(q.drain(), ([], True))
        self.assertEqual(q.drain(), ([], False))
    def test_headphones_barge_in_policy(self):
        for stage in ("speech", "finops"):
            self.assertFalse(listen_allowed(True, stage, False, False, False))
            self.assertTrue(listen_allowed(True, stage, True, False, False))
        self.assertFalse(listen_allowed(True, "confirmation", True, False, False))
        self.assertFalse(listen_allowed(False, "idle", True, False, True))
        self.assertTrue(listen_allowed(True, "idle", True, True, False))


class ContextTests(unittest.TestCase):
    def test_clarification_completion(self):
        history = [{"question": "What is the actual cost?", "behavior": "clarify",
                    "answer": "private prior answer"}]
        text, used = resolve_followup("products dataset", history)
        self.assertTrue(used)
        self.assertIn("What is the actual cost?", text)
        self.assertIn("products dataset", text)
        self.assertNotIn("private prior answer", text)
    def test_followup(self):
        text, used = resolve_followup("What about Lambda?", [{"question": "Cost of Bedrock?", "behavior": "answer"}])
        self.assertTrue(used)
        self.assertIn("What about Lambda?", text)
    def test_standalone_unchanged(self):
        q = "What was the actual cost for Lambda in the products dataset?"
        self.assertEqual(resolve_followup(q, [{"question":"old", "behavior":"answer"}]), (q, False))
        self.assertEqual(resolve_followup("What about Lambda?", []), ("What about Lambda?", False))
    def test_no_recursive_context(self):
        q = "What about Lambda?"
        self.assertEqual(resolve_followup(q,[{"question":MARKER+" old", "behavior":"answer"}]), (q,False))


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolved_exact_preview_and_gate_input(self):
        h, stt, speaker = Mock(), Mock(), Mock()
        h.ask = AsyncMock(return_value={"status":"released","behavior":"answer","answer":"verified"})
        stt.transcribe.return_value = "products dataset"
        speaker.speak.return_value = True
        agent = VoiceAgent(h, "sid", stt, speaker)
        confirm = AsyncMock(return_value=True)
        history = [{"question":"What was actual cost?", "behavior":"clarify"}]
        await agent.turn(WAV, confirm, resolve=lambda q:resolve_followup(q,history)[0])
        shown = confirm.call_args.args[0]
        self.assertIn(MARKER, shown)
        h.ask.assert_awaited_once_with("sid", shown, include_report=False)
    async def test_context_refused_no_execution(self):
        h, stt, speaker=Mock(), Mock(), Mock()
        h.ask=AsyncMock()
        stt.transcribe.return_value="products dataset"
        agent=VoiceAgent(h,"sid",stt,speaker)
        out=await agent.turn(WAV, AsyncMock(return_value=False), resolve=lambda q:"rewritten "+q)
        self.assertEqual(out["status"],"not_confirmed")
        h.ask.assert_not_awaited()
        speaker.speak.assert_not_called()
