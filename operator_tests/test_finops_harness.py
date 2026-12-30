import asyncio
import threading
import unittest
from unittest.mock import Mock

from finops_app.harness import Harness

WEEKS = {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2}
OTHER = {"mode": "weeks", "weeks": [5], "number_of_weeks": 1}


def released(answer="Verified answer", behavior="answer"):
    return {"result": {"status": "released", "behavior": behavior, "answer": answer},
            "trace": {"secret": "not for output"}}


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = Mock()
        self.app.ask.return_value = released()
        self.h = Harness(self.app, timeout=1, max_pending=1, history_limit=2)
        self.sid = self.h.open_session(WEEKS)
        self.gates = []

    async def asyncTearDown(self):
        for gate in self.gates:
            gate.set()
        await self.h.aclose(grace=2)

    def slow(self):
        start, gate = threading.Event(), threading.Event()
        self.gates.append(gate)
        def run(*args, **kwargs):
            start.set()
            gate.wait(2)
            return released("late")
        self.app.ask.side_effect = run
        return start, gate

    async def wait_for(self, predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(.005)
        self.fail("condition did not become true")

    async def test_public_result_and_no_trace(self):
        out = await self.h.ask(self.sid, "cost?")
        self.assertEqual(out["status"], "released")
        self.assertEqual(out["answer"], "Verified answer")
        self.assertNotIn("trace", out)
        self.assertEqual(self.h.history(self.sid)[0]["selection"], WEEKS)
        self.app.ask.assert_called_once_with("cost?", WEEKS, include_report=False)

    async def test_isolated_bounded_copy_history(self):
        other = self.h.open_session(OTHER)
        for n in range(3):
            await self.h.ask(self.sid, str(n))
        history = self.h.history(self.sid)
        self.assertEqual([r["question"] for r in history], ["1", "2"])
        history[0]["selection"]["weeks"].append(12)
        self.assertEqual(self.h.history(self.sid)[0]["selection"], WEEKS)
        self.assertEqual(self.h.history(other), [])

    async def test_selection_is_explicit(self):
        self.h.set_selection(self.sid, OTHER)
        await self.h.ask(self.sid, "cost?")
        self.app.ask.assert_called_once_with("cost?", OTHER, include_report=False)
        with self.assertRaises(ValueError):
            self.h.set_selection(self.sid, {"mode": "weeks", "weeks": []})

    async def test_bad_input_no_execution(self):
        for q in ("", " ", "x"*4001, None):
            self.assertEqual((await self.h.ask(self.sid, q))["status"], "invalid_question")
        self.assertEqual((await self.h.ask("unknown", "x"))["status"], "unknown_session")
        self.app.ask.assert_not_called()

    async def test_block_and_error_fail_closed(self):
        self.app.ask.return_value = {"result": {"status": "blocked", "answer": "unsafe raw"}}
        out = await self.h.ask(self.sid, "cost?")
        self.assertEqual(out["status"], "blocked")
        self.assertNotIn("answer", out)
        self.app.ask.side_effect = RuntimeError("secret")
        out = await self.h.ask(self.sid, "cost?")
        self.assertEqual(out["status"], "error")
        self.assertNotIn("secret", str(self.h.telemetry()))
        self.assertEqual(self.h.history(self.sid), [])
        self.assertEqual(self.app.ask.call_count, 2)

    async def test_malformed_release_rejected(self):
        self.app.ask.return_value = {"result": {"status": "released", "behavior": "answer", "answer": ""}}
        self.assertEqual((await self.h.ask(self.sid, "q"))["status"], "error")
        self.assertEqual(self.h.history(self.sid), [])

    async def test_clarify_and_abstain_preserved(self):
        for behavior in ("clarify", "abstain"):
            self.app.ask.return_value = {**released("ask again", behavior),
                                          "powerbi": {"url": "irrelevant"}}
            out = await self.h.ask(self.sid, "q", include_report=True)
            self.assertEqual(out["behavior"], behavior)
            self.assertNotIn("powerbi", out)

    async def test_report_is_opt_in(self):
        self.app.ask.return_value = {**released(), "powerbi": {"url": "https://app.powerbi.com/x"}}
        self.assertNotIn("powerbi", await self.h.ask(self.sid, "no"))
        self.assertIn("powerbi", await self.h.ask(self.sid, "yes", include_report=True))

    async def test_backpressure_and_single_worker(self):
        start, gate = self.slow()
        second = self.h.open_session(OTHER)
        third = self.h.open_session(OTHER)
        a = asyncio.create_task(self.h.ask(self.sid, "a"))
        await self.wait_for(start.is_set)
        b = asyncio.create_task(self.h.ask(second, "b"))
        await self.wait_for(lambda: len(self.h.jobs) == 2)
        self.assertEqual((await self.h.ask(third, "c"))["status"], "overloaded")
        self.assertEqual((await self.h.ask(self.sid, "dup"))["status"], "session_busy")
        self.assertEqual(self.app.ask.call_count, 1)
        with self.assertRaises(RuntimeError):
            self.h.set_selection(self.sid, OTHER)
        gate.set()
        self.assertEqual((await a)["status"], "released")
        self.assertEqual((await b)["status"], "released")
        self.assertEqual(self.app.ask.call_count, 2)

    async def test_cancel_running_keeps_slot_and_discards_memory(self):
        start, gate = self.slow()
        task = asyncio.create_task(self.h.ask(self.sid, "first"))
        await self.wait_for(start.is_set)
        self.assertTrue(self.h.cancel(self.sid))
        self.assertEqual((await task)["status"], "cancelled")
        self.assertEqual(self.h.telemetry()["occupied_slots"], 1)
        self.assertEqual((await self.h.ask(self.sid, "new"))["status"], "session_busy")
        self.assertEqual(self.h.history(self.sid), [])
        gate.set()
        await self.wait_for(lambda: not self.h.jobs)
        self.assertFalse(self.h.cancel(self.sid))
        self.assertEqual(self.h.history(self.sid), [])

    async def test_cancel_queued_never_executes(self):
        start, gate = self.slow()
        other = self.h.open_session(OTHER)
        task = asyncio.create_task(self.h.ask(self.sid, "first"))
        await self.wait_for(start.is_set)
        queued = asyncio.create_task(self.h.ask(other, "queued"))
        await self.wait_for(lambda: other in self.h.jobs)
        self.assertTrue(self.h.cancel(other))
        self.assertEqual((await queued)["status"], "cancelled")
        self.assertEqual(self.app.ask.call_count, 1)
        gate.set()
        await task
        self.assertEqual(self.app.ask.call_count, 1)

    async def test_timeout_keeps_worker_until_physical_completion(self):
        self.h.timeout = .1
        start, gate = self.slow()
        task = asyncio.create_task(self.h.ask(self.sid, "slow"))
        await self.wait_for(start.is_set)
        self.assertEqual((await task)["status"], "timeout")
        self.assertIn(self.sid, self.h.jobs)
        self.assertEqual(self.app.ask.call_count, 1)
        gate.set()
        await self.wait_for(lambda: not self.h.jobs)
        self.assertEqual(self.h.history(self.sid), [])

    async def test_client_task_cancel_is_not_release(self):
        start, gate = self.slow()
        task = asyncio.create_task(self.h.ask(self.sid, "slow"))
        await self.wait_for(start.is_set)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIn(self.sid, self.h.jobs)
        gate.set()
        await self.wait_for(lambda: not self.h.jobs)
        self.assertEqual(self.h.history(self.sid), [])

    async def test_shutdown_truthful_and_closed(self):
        start, gate = self.slow()
        task = asyncio.create_task(self.h.ask(self.sid, "slow"))
        await self.wait_for(start.is_set)
        self.assertFalse(await self.h.aclose(grace=.01))
        self.assertEqual((await task)["status"], "cancelled")
        self.assertEqual((await self.h.ask(self.sid, "new"))["status"], "closed")
        gate.set()
        await self.wait_for(lambda: not self.h.jobs)
        self.assertTrue(await self.h.aclose())

    async def test_sessions_cap_and_remove(self):
        self.h.max_sessions = 1
        with self.assertRaises(RuntimeError):
            self.h.open_session(OTHER)
        self.h.close_session(self.sid)
        self.assertNotEqual(self.h.open_session(OTHER), self.sid)

    async def test_telemetry_no_question_or_answer(self):
        await self.h.ask(self.sid, "private question")
        telemetry = self.h.telemetry()
        self.assertEqual(telemetry["counts"]["released"], 1)
        self.assertEqual(telemetry["occupied_slots"], 0)
        self.assertNotIn("private question", str(telemetry))
        self.assertNotIn("Verified answer", str(telemetry))
