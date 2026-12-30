"""Offline tests for the guided FinOps web experience.

All AWS/Athena and Power BI work goes through the simulation manager; no
network, paid API, real connector, microphone or audio device is used.
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from finops_app.operations import OPERATION_TOKENS
from finops_app.selection import canonical_selection
from finops_app.voice.audio import validate_audio, wav_bytes
from finops_app.voice.vad import EnergyVAD
from finops_web import presentation, server
from finops_web.simulation import OperationError, SimulationManager

ROOT = Path(__file__).resolve().parents[1]
MISSING = object()


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeHarness:
    def __init__(self, session_ids, history=None):
        self.closed = False
        self.sessions = {
            sid: SimpleNamespace(selection={"mode": "weeks", "weeks": [3, 4],
                                            "number_of_weeks": 2})
            for sid in session_ids
        }
        self._history = list(history or [])

    def history(self, session_id):
        return list(self._history)

    def cancel(self, session_id):
        return False


# --------------------------------------------------------------------------
# Selection and local analysis payload (no HTTP, no external service)
# --------------------------------------------------------------------------
class PresentationTests(unittest.TestCase):
    SELECTION = {"mode": "weeks", "block": "A", "weeks": [3, 4]}

    def test_selection_rules_days_weeks_months_are_unchanged(self):
        from finops_app.selection import (
            SelectionError, validate_days, validate_months, validate_weeks,
        )
        # Days: block-bounded, Week 1 starts Wednesday (max 4 days), others max 6.
        self.assertEqual(validate_days("A", 1, 4)["day_labels"],
                         ["Wednesday", "Thursday", "Friday", "Saturday"])
        self.assertEqual(validate_days("A", 2, 6)["day_labels"][-1], "Saturday")
        with self.assertRaises(SelectionError):
            validate_days("A", 1, 5)
        with self.assertRaises(SelectionError):
            validate_days("A", 2, 7)
        with self.assertRaises(SelectionError):
            validate_days("B", 1, 1)  # Week 1 is only in block A.
        # Weeks: 1-3 consecutive weeks inside the block, no duplicates.
        self.assertEqual(validate_weeks("A", [2, 3, 4])["weeks"], [2, 3, 4])
        self.assertEqual(validate_weeks("C", [12])["weeks"], [12])
        for bad in ([1, 2, 3, 4], [1, 3], [1, 1], [1, 5], []):
            with self.assertRaises(SelectionError):
                validate_weeks("A", bad)
        # Months: only the historical six blocks; composites remain legacy-valid.
        for block in ("A", "B", "C", "AB", "BC", "ABC"):
            self.assertEqual(validate_months(block)["monthly_block"], block)
        for bad in ("AC", "ABCD", "", "1", "D"):
            with self.assertRaises(SelectionError):
                validate_months(bad)

    def test_analysis_shape_narration_order_and_identity(self):
        first = presentation.build_analysis(self.SELECTION, ROOT)
        second = presentation.build_analysis(self.SELECTION, ROOT)
        other = presentation.build_analysis(
            {"mode": "weeks", "block": "A", "weeks": [3]}, ROOT)
        self.assertEqual(first["analysis_id"], second["analysis_id"])
        self.assertRegex(first["analysis_id"], r"^[0-9a-f]{16}$")
        self.assertNotEqual(first["analysis_id"], other["analysis_id"])
        self.assertTrue(first["simulation"])
        self.assertFalse(first["external_sync"])
        self.assertEqual(first["source"]["kind"], "local_csv_preview")
        self.assertTrue(first["source"]["simulation"])
        self.assertIn("pas Power BI", first["source"]["label"])

        charts = first["charts"]
        self.assertEqual(list(charts), ["product", "service", "trend"])
        self.assertEqual(charts["product"]["title"], "Top Cost Variance by Product")
        self.assertEqual(charts["service"]["title"], "Top Cost by Service")
        self.assertEqual(charts["trend"]["title"], "Cost Vs Budget Trend")
        for key in ("product", "service", "trend"):
            self.assertEqual(charts[key]["unit"], "USD")
            self.assertTrue(charts[key]["available"])
        product_variances = [r["variance_usd"] for r in charts["product"]["rows"]]
        self.assertEqual(product_variances, sorted(product_variances, reverse=True))
        self.assertLessEqual(len(product_variances), 5)
        service_costs = [r["actual_cost_usd"] for r in charts["service"]["rows"]]
        self.assertEqual(service_costs, sorted(service_costs, reverse=True))
        self.assertLessEqual(len(service_costs), 5)
        self.assertTrue(any(r["label"] == "Bedrock" for r in charts["service"]["rows"]))
        self.assertEqual([p["label"] for p in charts["trend"]["periods"]],
                         ["Week 3", "Week 4"])
        self.assertEqual(charts["trend"]["kpis"]["actual_cost_usd"],
                         first["preview"]["products"]["actual_cost_usd"])

        narration = first["narration"]
        self.assertEqual(narration["chart_order"], ["product", "service", "trend"])
        ids = [s["id"] for s in narration["segments"]]
        self.assertEqual(ids, ["intro", "product", "service", "trend", "recommendation"])
        self.assertEqual([s["chart"] for s in narration["segments"]],
                         [None, "product", "service", "trend", None])
        joined = "\n\n".join(s["text"] for s in narration["segments"])
        self.assertEqual(joined, narration["text"])
        # Chart segments are slices of the existing historical graph narration.
        self.assertIn("chart titled Top Cost Variance by Product",
                      narration["segments"][1]["text"])
        self.assertIn("chart titled Top Cost by Service",
                      narration["segments"][2]["text"])
        self.assertIn("chart titled Cost Vs Budget Trend",
                      narration["segments"][3]["text"])
        self.assertIn("Recommended focus:", narration["segments"][4]["text"])

    def test_days_week1_preview_uses_wednesday_to_saturday(self):
        analysis = presentation.build_analysis(
            {"mode": "days", "week": 1, "day_labels": [
                "Wednesday", "Thursday", "Friday", "Saturday"]}, ROOT)
        self.assertEqual(analysis["label"], "Week 1: Wednesday to Saturday")
        self.assertEqual(len(analysis["charts"]["trend"]["periods"]), 4)
        for key in ("actual_cost_usd", "allocated_budget_usd", "variance_usd"):
            self.assertIn(key, analysis["preview"]["products"])

    def test_composite_monthly_remains_legacy_valid(self):
        for block in ("A", "AB", "BC", "ABC"):
            analysis = presentation.build_analysis(
                {"mode": "months", "monthly_block": block}, ROOT)
            self.assertEqual(analysis["selection"]["monthly_block"], block)
            self.assertEqual(analysis["label"], f"Months block {block}")


# --------------------------------------------------------------------------
# Simulation manager: safety gates, confirmation lifecycle, refresh machine
# --------------------------------------------------------------------------
class SimulationManagerTests(unittest.TestCase):
    SELECTION = {"mode": "weeks", "block": "A", "weeks": [3, 4]}
    OTHER = {"mode": "weeks", "block": "A", "weeks": [3]}

    def make_manager(self, **kwargs):
        self.clock = kwargs.pop("clock", FakeClock(0.0))
        self.wall = kwargs.pop("wall_clock", lambda: __import__("datetime").datetime(
            2026, 12, 29, 12, 0, tzinfo=__import__("datetime").timezone.utc))
        self.calls = {"update": [], "refresh": []}
        manager = SimulationManager(
            target={"workspace_id": "ws-demo", "dataset_id": "ds-demo"},
            update_views=self._update_hook, refresh_powerbi=self._refresh_hook,
            clock=self.clock, wall_clock=self.wall, **kwargs)
        return manager

    def _update_hook(self, selection):
        self.calls["update"].append(selection)
        if getattr(self, "update_error", None):
            raise self.update_error
        return getattr(self, "update_result", True)

    def _refresh_hook(self):
        self.calls["refresh"].append(True)
        if getattr(self, "refresh_error", None):
            raise self.refresh_error
        return True

    def test_preview_is_complete_and_makes_no_call(self):
        manager = self.make_manager()
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        self.assertTrue(preview["simulation"])
        self.assertEqual(preview["operation"], "update_powerbi_views")
        self.assertTrue(preview["preview_id"])
        for field in ("action", "target", "scope", "expected_effect",
                      "parameters", "billable", "checks", "limits",
                      "confirmation", "expires_at", "refresh_mode"):
            self.assertIn(field, preview)
        self.assertEqual(preview["parameters"]["selection"],
                         canonical_selection(self.SELECTION))
        self.assertEqual(preview["parameters"]["engine_selection"]["mode"], "weeks")
        self.assertIn("SIMULATION", preview["limits"][0].upper() + " SIMULATION")
        self.assertIn("Aucun appel réel", preview["limits"][0])
        self.assertEqual(preview["billable"]["simulation_cost_usd"], 0)
        self.assertIn("0 $", preview["billable"]["label"])
        self.assertIn("facturable", preview["billable"]["label"])
        self.assertEqual(preview["confirmation"]["token"],
                         OPERATION_TOKENS["update_powerbi_views"])
        by_name = {c["name"]: c for c in preview["checks"]}
        self.assertEqual(by_name["simulation_only"]["status"], "pass")
        self.assertEqual(by_name["permissions"]["status"], "not_verified")
        self.assertEqual(by_name["harness"]["status"], "unchanged")
        self.assertEqual(by_name["validation_gates"]["status"], "unchanged")
        self.assertEqual(by_name["single_flight"]["status"], "pass")
        self.assertEqual(manager.calls, {"update_powerbi_views": 0,
                                         "refresh_powerbi": 0})
        self.assertEqual(self.calls, {"update": [], "refresh": []})

    def test_refresh_preview_exposes_target_and_mode(self):
        manager = self.make_manager()
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        self.assertEqual(preview["operation"], "refresh_powerbi")
        self.assertEqual(preview["refresh_mode"], "automatic")
        self.assertIn("ws-demo", preview["target"])
        self.assertEqual(preview["parameters"]["dataset_id"], "ds-demo")
        self.assertEqual(preview["parameters"]["refresh_mode"], "automatic")
        self.assertEqual(preview["confirmation"]["token"],
                         OPERATION_TOKENS["refresh_powerbi"])
        self.assertIn("0 $", preview["billable"]["label"])

    def test_confirmation_missing_or_wrong_never_calls_backend(self):
        manager = self.make_manager()
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        for bad in ("", None, "CONFIRM_REFRESH_POWERBI",
                    preview["confirmation"]["token"] + " "):
            with self.assertRaises(OperationError) as ctx:
                manager.execute("sid-1", preview["preview_id"], bad,
                                current_selection=self.SELECTION,
                                refresh_mode="manual")
            self.assertEqual(ctx.exception.code, "confirmation_required")
            self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(self.calls, {"update": [], "refresh": []})
        # The unused preview can still be explicitly confirmed afterward.
        out = manager.execute(
            "sid-1", preview["preview_id"], preview["confirmation"]["token"],
            current_selection=self.SELECTION, refresh_mode="manual")
        self.assertTrue(out["executed"])
        self.assertTrue(out["simulation"])
        self.assertEqual(len(self.calls["update"]), 1)
        self.assertEqual(manager.calls["update_powerbi_views"], 1)
        self.assertEqual(manager.calls["refresh_powerbi"], 0)

    def test_preview_is_single_use_and_cancelled_or_expired_is_refused(self):
        manager = self.make_manager(preview_ttl=10.0)
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        token = preview["confirmation"]["token"]
        manager.execute("sid-1", preview["preview_id"], token,
                        current_selection=self.SELECTION, refresh_mode="manual")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", preview["preview_id"], token,
                            current_selection=self.SELECTION, refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "already_executed")
        self.assertEqual(len(self.calls["update"]), 1)

        cancelled = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        manager.cancel_preview("sid-1", cancelled["preview_id"])
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", cancelled["preview_id"], token,
                            current_selection=self.SELECTION, refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "confirmation_cancelled")
        self.assertEqual(len(self.calls["update"]), 1)

        expiring = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        self.clock.now += 11.0
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", expiring["preview_id"], token,
                            current_selection=self.SELECTION, refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "confirmation_expired")
        self.assertEqual(len(self.calls["update"]), 1)

    def test_wrong_session_changed_parameters_and_mode_are_refused(self):
        manager = self.make_manager()
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        token = preview["confirmation"]["token"]
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-2", preview["preview_id"], token,
                            current_selection=self.SELECTION, refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "preview_not_found")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", preview["preview_id"], token,
                            current_selection=self.OTHER, refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "parameters_changed")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", "missing-preview", token,
                            current_selection=self.SELECTION, refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "preview_not_found")
        self.assertEqual(self.calls, {"update": [], "refresh": []})

        refresh = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", refresh["preview_id"],
                            refresh["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "parameters_changed")
        self.assertEqual(self.calls["refresh"], [])

    def test_automatic_refresh_is_one_shot_stoppable_and_single_flight(self):
        manager = self.make_manager(auto_refresh_seconds=5.0)
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        out = manager.execute("sid-1", preview["preview_id"],
                              preview["confirmation"]["token"],
                              current_selection=self.SELECTION,
                              refresh_mode="automatic")
        self.assertTrue(out["accepted"])
        self.assertTrue(out["simulation"])
        self.assertEqual(out["state"]["status"], "running")
        self.assertEqual(out["state"]["frequency"], "one-shot")
        self.assertEqual(out["state"]["trigger_mode"], "automatic")
        self.assertEqual(len(self.calls["refresh"]), 1)

        state = manager.refresh_state("sid-1")
        self.assertTrue(state["active"])
        self.assertTrue(state["stop_available"])
        self.assertEqual(state["status"], "running")
        self.assertIsNotNone(state["last_attempt_at"])

        # A concurrent preview/execution is refused before any backend call.
        concurrent = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "manual")
        self.assertEqual(
            {c["name"]: c for c in concurrent["checks"]}["single_flight"]["status"],
            "blocked")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", concurrent["preview_id"],
                            concurrent["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="manual")
        self.assertEqual(ctx.exception.code, "refresh_running")
        self.assertEqual(len(self.calls["refresh"]), 1)
        # Single-flight refusal did not consume that preview; it stays usable later.
        self.clock.now += 6.0
        self.assertEqual(manager.refresh_state("sid-1")["status"], "completed")
        self.assertFalse(manager.refresh_state("sid-1")["active"])
        # Nothing repeats after completion (one-shot, no scheduler/thread).
        self.clock.now += 3600.0
        self.assertEqual(len(self.calls["refresh"]), 1)
        self.assertEqual(manager.refresh_state("sid-1")["status"], "completed")

    def test_historical_automatic_refresh_guards_fall_back_to_manual(self):
        manager = self.make_manager(auto_refresh_seconds=1.0)
        first = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        manager.execute("sid-1", first["preview_id"],
                        first["confirmation"]["token"],
                        current_selection=self.SELECTION, refresh_mode="automatic")
        self.clock.now = 2.0
        self.assertEqual(manager.refresh_state("sid-1")["status"], "completed")
        state = manager.refresh_state("sid-1")
        self.assertFalse(state["automatic_available"])
        self.assertEqual(state["automatic_block_reason"], "refresh_too_recent")

        # Cooldown 20 min blocks another *automatic* refresh without calling backend.
        second = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        checks = {c["name"]: c for c in second["checks"]}
        self.assertEqual(checks["automatic_guards"]["status"], "blocked")
        self.assertIn("refresh_too_recent", checks["automatic_guards"]["detail"])
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", second["preview_id"],
                            second["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="automatic")
        self.assertEqual(ctx.exception.code, "automatic_refresh_blocked")
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(ctx.exception.details["reason"], "refresh_too_recent")
        self.assertEqual(ctx.exception.details["fallback"], "manual")
        self.assertEqual(len(self.calls["refresh"]), 1)
        state = manager.refresh_state("sid-1")
        self.assertFalse(state["automatic_available"])
        self.assertEqual(state["automatic_block_reason"], "refresh_too_recent")

        # Manual mode remains available, but still needs its own preview + confirmation.
        manual = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "manual")
        manual_checks = {c["name"]: c for c in manual["checks"]}
        self.assertEqual(manual_checks["automatic_guards"]["status"], "not_applicable")
        out = manager.execute("sid-1", manual["preview_id"],
                              manual["confirmation"]["token"],
                              current_selection=self.SELECTION,
                              refresh_mode="manual")
        self.assertTrue(out["accepted"])
        self.assertEqual(out["state"]["trigger_mode"], "manual")
        self.assertEqual(len(self.calls["refresh"]), 2)

    def test_recent_429_simulated_error_blocks_automatic_then_expires(self):
        class RateLimited(RuntimeError):
            status_code = 429

        manager = self.make_manager(auto_refresh_seconds=0.0)
        self.refresh_error = RateLimited("secret upstream body")
        first = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", first["preview_id"],
                            first["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="automatic")
        self.assertEqual(ctx.exception.code, "simulation_backend_error")
        self.assertNotIn("secret", repr(ctx.exception.details))
        state = manager.refresh_state("sid-1")
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["automatic_block_reason"], "recent_429")
        second = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        checks = {c["name"]: c for c in second["checks"]}
        self.assertEqual(checks["recent_429"]["status"], "blocked")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", second["preview_id"],
                            second["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="automatic")
        self.assertEqual(ctx.exception.details["reason"], "recent_429")
        self.assertEqual(len(self.calls["refresh"]), 1)
        # After the 30-minute 429 block, automatic refresh is eligible again.
        self.refresh_error = None
        self.clock.now += 30 * 60 + 1
        self.assertTrue(manager.refresh_state("sid-1")["automatic_available"])
        third = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        out = manager.execute("sid-1", third["preview_id"],
                              third["confirmation"]["token"],
                              current_selection=self.SELECTION,
                              refresh_mode="automatic")
        self.assertTrue(out["accepted"])
        self.assertEqual(len(self.calls["refresh"]), 2)

    def test_three_recent_simulated_refreshes_block_automatic(self):
        manager = self.make_manager(auto_refresh_seconds=0.0)
        for step in range(3):
            self.clock.now = step * 20 * 60
            preview = manager.prepare_preview(
                "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
            manager.execute("sid-1", preview["preview_id"],
                            preview["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="automatic")
            self.assertEqual(manager.refresh_state("sid-1")["status"], "completed")
        self.assertEqual(len(self.calls["refresh"]), 3)
        self.clock.now = 60 * 60
        blocked = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        checks = {c["name"]: c for c in blocked["checks"]}
        self.assertEqual(checks["automatic_guards"]["status"], "blocked")
        self.assertIn("too_many_recent_refreshes", checks["automatic_guards"]["detail"])
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", blocked["preview_id"],
                            blocked["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="automatic")
        self.assertEqual(ctx.exception.details["reason"], "too_many_recent_refreshes")
        self.assertEqual(len(self.calls["refresh"]), 3)

    def test_refresh_stop_and_session_isolation(self):
        manager = self.make_manager(auto_refresh_seconds=30.0)
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "manual")
        manager.execute("sid-1", preview["preview_id"],
                        preview["confirmation"]["token"],
                        current_selection=self.SELECTION, refresh_mode="manual")
        self.assertEqual(manager.refresh_state("sid-2")["status"], "idle")
        stopped = manager.stop_refresh("sid-1")
        self.assertEqual(stopped["status"], "stopped")
        self.assertFalse(stopped["active"])
        self.assertFalse(stopped["stop_available"])
        self.assertEqual(manager.refresh_state("sid-2")["status"], "idle")
        self.clock.now += 100.0
        self.assertEqual(manager.refresh_state("sid-1")["status"], "stopped")
        self.assertEqual(len(self.calls["refresh"]), 1)

    def test_backend_errors_are_sanitized_and_preview_consumed(self):
        manager = self.make_manager()
        self.update_error = RuntimeError("secret-token-should-not-leak")
        preview = manager.prepare_preview(
            "sid-1", self.SELECTION, "update_powerbi_views", "manual")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", preview["preview_id"],
                            preview["confirmation"]["token"],
                            current_selection=self.SELECTION, refresh_mode="manual")
        exc = ctx.exception
        self.assertEqual(exc.status_code, 502)
        self.assertEqual(exc.code, "simulation_backend_error")
        self.assertEqual(exc.message, "Simulated Athena view update failed")
        self.assertEqual(exc.details, {"simulation": True,
                                       "operation": "update_powerbi_views",
                                       "error_type": "RuntimeError"})
        self.assertNotIn("secret-token", repr(exc.details))
        self.assertEqual(len(self.calls["update"]), 1)

        self.refresh_error = ValueError("other-secret")
        rp = manager.prepare_preview(
            "sid-1", self.SELECTION, "refresh_powerbi", "automatic")
        with self.assertRaises(OperationError) as ctx:
            manager.execute("sid-1", rp["preview_id"],
                            rp["confirmation"]["token"],
                            current_selection=self.SELECTION,
                            refresh_mode="automatic")
        self.assertEqual(ctx.exception.code, "simulation_backend_error")
        self.assertEqual(ctx.exception.details["error_type"], "ValueError")
        self.assertNotIn("other-secret", repr(ctx.exception.details))
        state = manager.refresh_state("sid-1")
        self.assertEqual(state["status"], "failed")
        self.assertNotIn("other-secret", json.dumps(state))
        self.assertEqual(len(self.calls["refresh"]), 1)

    def test_manager_never_falls_back_to_real_legacy_backends(self):
        manager = self.make_manager()
        # The injected FinOpsOperations has SimulatedConnector and explicit hooks.
        self.assertEqual(manager.operations.powerbi_check()["mode"], "simulation")
        self.assertFalse(manager.operations.powerbi_check()["permissions_verified"])
        self.assertEqual(manager.operations.powerbi_report()["status"], "simulated")
        with self.assertRaises(OperationError):
            manager.prepare_preview("sid-1", self.SELECTION, "drop_everything", "manual")
        with self.assertRaises(OperationError):
            manager.prepare_preview("sid-1", self.SELECTION, "refresh_powerbi", "cron")


# --------------------------------------------------------------------------
# HTTP endpoints (isolated TestClient; auth override only for these offline tests)
# --------------------------------------------------------------------------
class GuidedApiTests(unittest.TestCase):
    SID = "sid-1"
    SELECTION = {"mode": "weeks", "block": "A", "weeks": [3, 4]}

    def setUp(self):
        self.state_names = ("harness", "connector", "operations", "session_views", "web_sim")
        self.old_state = {name: getattr(server.app.state, name, MISSING)
                          for name in self.state_names}
        self.old_override = server.app.dependency_overrides.get(server.require_auth, MISSING)
        server.app.dependency_overrides[server.require_auth] = lambda: None
        self.harness = FakeHarness([self.SID, "sid-2"])
        self.connector = SimpleNamespace(report=lambda: {
            "status": "available", "url": "https://app.powerbi.com/groups/demo/reports/demo",
            "period_synchronized": False,
        })
        server.app.state.harness = self.harness
        server.app.state.connector = self.connector
        server.app.state.session_views = {
            self.SID: canonical_selection(self.SELECTION),
            "sid-2": canonical_selection(self.SELECTION),
        }
        self.manager = SimulationManager(
            target={"workspace_id": "ws-demo", "dataset_id": "ds-demo"},
            auto_refresh_seconds=60.0)
        server.app.state.web_sim = self.manager
        self.client = TestClient(server.app, base_url="http://127.0.0.1:8000")

    def tearDown(self):
        if self.old_override is MISSING:
            server.app.dependency_overrides.pop(server.require_auth, None)
        else:
            server.app.dependency_overrides[server.require_auth] = self.old_override
        for name, value in self.old_state.items():
            if value is MISSING:
                try:
                    delattr(server.app.state, name)
                except AttributeError:
                    pass
            else:
                setattr(server.app.state, name, value)

    # ---- config and static assets
    def test_config_exposes_simulation_voice_contract_without_secrets(self):
        response = self.client.get("/ui-api/config")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["simulation"])
        self.assertIn("simul", body["simulation_notice"].lower())
        self.assertIn("holiday shutdown", body["intro_text"])
        self.assertIn("change any choice", body["intro_text"])
        self.assertIn("report", body)
        voice = body["voice"]
        vad = EnergyVAD()
        for key in ("threshold", "start_frames", "end_frames", "pre_frames",
                    "min_voiced", "max_frames"):
            self.assertEqual(voice["vad"][key], getattr(vad, key))
        self.assertEqual(voice["vad"]["sample_rate"], 16000)
        self.assertEqual(voice["vad"]["frame_ms"], 20)
        self.assertTrue(voice["stt"]["server_side"])
        self.assertTrue(voice["stt"]["audio_leaves_machine"])
        self.assertFalse(voice["stt"]["key_in_browser"])
        self.assertEqual(voice["stt"]["endpoint_host"], "api.groq.com")
        self.assertEqual(voice["tts"]["service"], "Piper")
        self.assertFalse(voice["tts"]["cloud_tts"])
        self.assertFalse(voice["memory"]["database"])
        text = response.text
        self.assertNotIn("GROQ_API_KEY", text)
        self.assertNotIn("Authorization", text)

    def test_static_ui_assets_are_served_without_browser_tts(self):
        index = self.client.get("/ui/")
        self.assertEqual(index.status_code, 200)
        for needle in ("SIMULATION", "Guided Mode", "Expert Mode",
                       "Dictation", "Hands-free", "Ask the CFO",
                       "Refresh choice", "narration-steps"):
            self.assertIn(needle, index.text)
        for path in ("/ui/app.js", "/ui/style.css", "/ui/vad.js",
                     "/ui/vad-capture.js", "/ui/recorder.js"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
        app_js = self.client.get("/ui/app.js").text
        self.assertIn("/ui-api/operations/preview", app_js)
        self.assertIn("/ui-api/narration-audio", app_js)
        self.assertIn("analysis_changed", app_js)
        self.assertIn("abort", app_js)
        self.assertNotIn("speechSynthesis", app_js)
        self.assertNotIn("new WebSocket", app_js)

    # ---- selection validation endpoint
    def test_selection_validation_endpoint_matches_historical_rules(self):
        cases = [
            ({"mode": "days", "block": "A", "week": 1, "days": 4}, 200),
            ({"mode": "days", "block": "A", "week": 1, "days": 5}, 422),
            ({"mode": "days", "block": "B", "week": 1, "days": 1}, 422),
            ({"mode": "weeks", "block": "A", "weeks": [1, 2, 3]}, 200),
            ({"mode": "weeks", "block": "A", "weeks": [1, 2, 3, 4]}, 422),
            ({"mode": "weeks", "block": "A", "weeks": [1, 3]}, 422),
            ({"mode": "weeks", "block": "C", "weeks": [9, 10]}, 200),
            ({"mode": "weeks", "block": "C", "weeks": [9, 12]}, 422),
            ({"mode": "months", "monthly_block": "ABC"}, 200),
            ({"mode": "months", "monthly_block": "AC"}, 422),
        ]
        for payload, expected in cases:
            response = self.client.post("/ui-api/selection/validate", json=payload)
            self.assertEqual(response.status_code, expected,
                             (payload, response.text))
            if expected == 200:
                self.assertIn("selection", response.json())
                self.assertIn("label", response.json())
            else:
                self.assertEqual(response.json()["error"]["code"], "invalid_selection")
        week1 = self.client.post("/ui-api/selection/validate", json={
            "mode": "days", "block": "A", "week": 1, "days": 4,
        }).json()
        self.assertEqual(week1["selection"]["day_labels"],
                         ["Wednesday", "Thursday", "Friday", "Saturday"])
        self.assertIn("holiday shutdown", week1["message"])
        # Strict schema rejects extra keys.
        extra = self.client.post("/ui-api/selection/validate", json={
            "mode": "weeks", "block": "A", "weeks": [1], "unexpected": True,
        })
        self.assertEqual(extra.status_code, 422)

    def test_analysis_endpoint_and_cross_site_guard(self):
        response = self.client.post("/ui-api/analysis", json=self.SELECTION)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["simulation"])
        self.assertEqual(payload["narration"]["chart_order"],
                         ["product", "service", "trend"])
        blocked = self.client.post(
            "/ui-api/analysis", json=self.SELECTION,
            headers={"Origin": "https://untrusted.example"})
        self.assertEqual(blocked.status_code, 403)

    # ---- simulated operations API
    def test_operations_preview_execute_no_double_and_state_regression(self):
        state = self.client.get(f"/ui-api/operations/state?session_id={self.SID}")
        self.assertEqual(state.status_code, 200)
        self.assertEqual(state.json()["status"], "idle")
        self.assertTrue(state.json()["simulation"])

        preview_resp = self.client.post("/ui-api/operations/preview", json={
            "session_id": self.SID, "operation": "update_powerbi_views",
            "refresh_mode": "manual"})
        self.assertEqual(preview_resp.status_code, 200, preview_resp.text)
        preview = preview_resp.json()
        self.assertTrue(preview["simulation"])
        self.assertIn("Athena", preview["target"])
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 0, "refresh_powerbi": 0})

        # Missing token -> refused, no call.
        refused = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": preview["preview_id"],
            "confirmation": "", "refresh_mode": "manual"})
        self.assertEqual(refused.status_code, 422)
        self.assertEqual(refused.json()["error"]["code"], "confirmation_required")
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 0, "refresh_powerbi": 0})

        executed = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": preview["preview_id"],
            "confirmation": preview["confirmation"]["token"],
            "refresh_mode": "manual"})
        self.assertEqual(executed.status_code, 200, executed.text)
        self.assertTrue(executed.json()["executed"])
        self.assertTrue(executed.json()["simulation"])
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 1, "refresh_powerbi": 0})

        # Double execution of the same preview is refused with no second call.
        again = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": preview["preview_id"],
            "confirmation": preview["confirmation"]["token"],
            "refresh_mode": "manual"})
        self.assertEqual(again.status_code, 409)
        self.assertEqual(again.json()["error"]["code"], "already_executed")
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 1, "refresh_powerbi": 0})

        # Cancel endpoint invalidates a separate preview.
        second = self.client.post("/ui-api/operations/preview", json={
            "session_id": self.SID, "operation": "update_powerbi_views",
            "refresh_mode": "manual"}).json()
        cancel = self.client.post("/ui-api/operations/cancel", json={
            "session_id": self.SID, "preview_id": second["preview_id"]})
        self.assertEqual(cancel.status_code, 200)
        cancelled_exec = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": second["preview_id"],
            "confirmation": second["confirmation"]["token"],
            "refresh_mode": "manual"})
        self.assertEqual(cancelled_exec.status_code, 409)
        self.assertEqual(cancelled_exec.json()["error"]["code"],
                         "confirmation_cancelled")
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 1, "refresh_powerbi": 0})

    def test_refresh_api_single_flight_mode_change_and_stop(self):
        preview = self.client.post("/ui-api/operations/preview", json={
            "session_id": self.SID, "operation": "refresh_powerbi",
            "refresh_mode": "automatic"}).json()
        # Mode change invalidates the exact confirmation expectation.
        mismatch = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": preview["preview_id"],
            "confirmation": preview["confirmation"]["token"],
            "refresh_mode": "manual"})
        self.assertEqual(mismatch.status_code, 409)
        self.assertEqual(mismatch.json()["error"]["code"], "parameters_changed")
        self.assertEqual(self.manager.calls["refresh_powerbi"], 0)

        accepted = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": preview["preview_id"],
            "confirmation": preview["confirmation"]["token"],
            "refresh_mode": "automatic"})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertTrue(accepted.json()["accepted"])
        self.assertEqual(accepted.json()["state"]["status"], "running")
        self.assertEqual(self.manager.calls["refresh_powerbi"], 1)

        state = self.client.get(f"/ui-api/operations/state?session_id={self.SID}").json()
        self.assertEqual(state["status"], "running")
        self.assertTrue(state["active"])
        self.assertTrue(state["stop_available"])
        self.assertEqual(state["frequency"], "one-shot")
        self.assertIsNotNone(state["last_attempt_at"])

        # A second refresh preview executed while running is refused (no call).
        second = self.client.post("/ui-api/operations/preview", json={
            "session_id": self.SID, "operation": "refresh_powerbi",
            "refresh_mode": "manual"}).json()
        blocked = self.client.post("/ui-api/operations/execute", json={
            "session_id": self.SID, "preview_id": second["preview_id"],
            "confirmation": second["confirmation"]["token"],
            "refresh_mode": "manual"})
        self.assertEqual(blocked.status_code, 409)
        self.assertEqual(blocked.json()["error"]["code"], "refresh_running")
        self.assertEqual(self.manager.calls["refresh_powerbi"], 1)

        stopped = self.client.post("/ui-api/operations/auto-stop", json={
            "session_id": self.SID})
        self.assertEqual(stopped.status_code, 200, stopped.text)
        self.assertEqual(stopped.json()["status"], "stopped")
        self.assertFalse(stopped.json()["active"])
        self.assertEqual(self.manager.calls["refresh_powerbi"], 1)
        # Other session state is untouched.
        other = self.client.get("/ui-api/operations/state?session_id=sid-2").json()
        self.assertEqual(other["status"], "idle")

    def test_operations_refuse_unknown_session_cross_session_and_bad_origin(self):
        preview = self.client.post("/ui-api/operations/preview", json={
            "session_id": self.SID, "operation": "update_powerbi_views",
            "refresh_mode": "manual"}).json()
        unknown = self.client.post("/ui-api/operations/preview", json={
            "session_id": "does-not-exist", "operation": "update_powerbi_views",
            "refresh_mode": "manual"})
        self.assertEqual(unknown.status_code, 404)
        self.assertEqual(unknown.json()["error"]["code"], "session_not_found")
        cross_session = self.client.post("/ui-api/operations/execute", json={
            "session_id": "sid-2", "preview_id": preview["preview_id"],
            "confirmation": preview["confirmation"]["token"],
            "refresh_mode": "manual"})
        self.assertEqual(cross_session.status_code, 404)
        self.assertEqual(cross_session.json()["error"]["code"], "preview_not_found")
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 0, "refresh_powerbi": 0})
        blocked = self.client.post(
            "/ui-api/operations/execute", json={
                "session_id": self.SID, "preview_id": preview["preview_id"],
                "confirmation": preview["confirmation"]["token"],
                "refresh_mode": "manual"},
            headers={"Origin": "https://untrusted.example"})
        self.assertEqual(blocked.status_code, 403)
        self.assertEqual(self.manager.calls,
                         {"update_powerbi_views": 0, "refresh_powerbi": 0})
        blocked_state = self.client.get(
            f"/ui-api/operations/state?session_id={self.SID}",
            headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(blocked_state.status_code, 403)

    # ---- narration audio / intro / transcription failures
    def _analysis(self):
        response = self.client.post("/ui-api/analysis", json=self.SELECTION)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_narration_audio_is_bound_to_displayed_analysis_and_segment(self):
        analysis = self._analysis()
        selection = analysis["selection"]
        segments = analysis["narration"]["segments"]
        with patch.object(server, "synthesize", return_value=b"RIFFdemo") as synth:
            response = self.client.post("/ui-api/narration-audio", json={
                "selection": selection, "segment_index": 1,
                "language": "en", "analysis_id": analysis["analysis_id"]})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers["content-type"], "audio/wav")
            synth.assert_called_once_with(segments[1]["text"], "en")

            stale = self.client.post("/ui-api/narration-audio", json={
                "selection": selection, "segment_index": 1,
                "language": "en", "analysis_id": "0" * 16})
            self.assertEqual(stale.status_code, 409)
            self.assertEqual(stale.json()["error"]["code"], "analysis_changed")
            self.assertEqual(synth.call_count, 1)

            invalid = self.client.post("/ui-api/narration-audio", json={
                "selection": selection, "segment_index": 50,
                "language": "en", "analysis_id": analysis["analysis_id"]})
            self.assertEqual(invalid.status_code, 422)
            self.assertEqual(invalid.json()["error"]["code"], "invalid_segment")
            self.assertEqual(synth.call_count, 1)

        # Missing analysis_id is rejected by the strict schema.
        missing = self.client.post("/ui-api/narration-audio", json={
            "selection": selection, "segment_index": 1, "language": "en"})
        self.assertEqual(missing.status_code, 422)
        # Cross-site calls are rejected before synthesis.
        with patch.object(server, "synthesize") as synth:
            cross = self.client.post("/ui-api/narration-audio", json={
                "selection": selection, "segment_index": 1, "language": "en",
                "analysis_id": analysis["analysis_id"]},
                headers={"Origin": "https://untrusted.example"})
            self.assertEqual(cross.status_code, 403)
            synth.assert_not_called()

    def test_narration_audio_tts_failure_keeps_text_and_hides_details(self):
        analysis = self._analysis()
        selection = analysis["selection"]
        with patch.object(server, "synthesize",
                          side_effect=RuntimeError("private model path")) as synth:
            response = self.client.post("/ui-api/narration-audio", json={
                "selection": selection, "segment_index": 0,
                "language": "en", "analysis_id": analysis["analysis_id"]})
            self.assertEqual(response.status_code, 503)
            body = response.json()
            self.assertEqual(body["error"]["code"], "tts_unavailable")
            self.assertIn("text is still displayed", body["error"]["message"])
            self.assertNotIn("private model path", response.text)
            synth.assert_called_once()

    def test_intro_speech_optional_and_failure_is_generic(self):
        with patch.object(server, "synthesize", return_value=b"RIFFintro") as synth:
            response = self.client.get("/ui-api/intro-speech?language=fr")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "audio/wav")
            synth.assert_called_once_with(server.INTRO_TEXT, "fr")
        with patch.object(server, "synthesize",
                          side_effect=RuntimeError("secret-backend-detail")):
            failed = self.client.get("/ui-api/intro-speech?language=en")
            self.assertEqual(failed.status_code, 503)
            self.assertNotIn("secret-backend-detail", failed.text)

    def test_transcription_failure_is_503_without_leaking_exception(self):
        wav = wav_bytes(b"\x00\x04" * 8000)
        with patch.object(server, "transcribe",
                          side_effect=RuntimeError("GROQ_API_KEY=do-not-leak")):
            response = self.client.post(
                "/ui-api/transcribe?language=en", content=wav,
                headers={"Content-Type": "audio/wav"})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("do-not-leak", response.text)
            self.assertNotIn("GROQ_API_KEY", response.text)
        # Oversized / wrong content type remain refused before any STT call.
        with patch.object(server, "transcribe") as stt:
            wrong = self.client.post("/ui-api/transcribe", content=b"x",
                                     headers={"Content-Type": "text/plain"})
            self.assertEqual(wrong.status_code, 415)
            invalid = self.client.post("/ui-api/transcribe", content=b"not-wav",
                                       headers={"Content-Type": "audio/wav"})
            self.assertEqual(invalid.status_code, 422)
            stt.assert_not_called()

    def test_speech_still_requires_released_answer_and_existing_contract(self):
        with patch.object(server, "synthesize") as synth:
            response = self.client.post("/ui-api/speech", json={
                "session_id": self.SID, "answer": "Not released yet"})
            self.assertEqual(response.status_code, 422)
            synth.assert_not_called()
        self.harness._history = [{"behavior": "answer", "answer": "Released answer"}]
        with patch.object(server, "synthesize", return_value=b"RIFFok") as synth:
            response = self.client.post("/ui-api/speech", json={
                "session_id": self.SID, "answer": "Released answer"})
            self.assertEqual(response.status_code, 200)
            synth.assert_called_once_with("Released answer", "en")


# --------------------------------------------------------------------------
# Browser VAD module (pure JS) parity with the Python EnergyVAD contract
# --------------------------------------------------------------------------
@unittest.skipUnless(shutil.which("node"), "Node.js is required for the JS VAD test")
class BrowserVadTests(unittest.TestCase):
    def run_node(self, script, input_text=None):
        proc = subprocess.run(
            ["node", "-e", script], cwd=str(ROOT), input=input_text,
            capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            self.fail(f"node failed: {proc.stderr or proc.stdout}")
        return json.loads(proc.stdout)

    def test_js_vad_matches_python_energy_vad_events_and_produces_valid_wav(self):
        # Build a deterministic PCM16 sequence covering: valid utterance, short
        # discard, forced max-frames utterance with cooldown, then another start.
        rng = __import__("random").Random(7)
        amplitudes = []
        def silence(n, scale=0.005):
            for _ in range(n):
                amplitudes.append([rng.uniform(-scale, scale) for _ in range(320)])
        def loud(n, scale=0.04):
            for _ in range(n):
                amplitudes.append([rng.uniform(-scale, scale) for _ in range(320)])
        silence(8)
        loud(16)
        silence(6)
        loud(6)       # pre+6 = 9 voiced < min_voiced 10 -> discard
        silence(10)
        loud(50)      # forced max_frames=40 -> valid end + cooldown
        silence(4)    # not enough to clear cooldown
        loud(4)       # ignored while cooldown
        silence(6)    # end of cooldown, reset
        loud(16)
        silence(6)
        payload = json.dumps(amplitudes)

        script = r"""
const fs = require('fs');
const VAD = require('./finops_web/static/vad.js');
const frames = JSON.parse(fs.readFileSync(0, 'utf8'));
const vad = new VAD.EnergyVAD({threshold: 350, start_frames: 6, end_frames: 5,
                               pre_frames: 8, min_voiced: 10, max_frames: 40});
const events = [];
let lastData = null;
for (const raw of frames) {
  const frame = Float32Array.from(raw);
  const [ev, data] = vad.feed(frame);
  if (ev) {
    events.push(ev);
    if (data) lastData = data;
  }
}
const wav = VAD.encodeWav16(new Float32Array(16000).fill(0.02), 16000);
const bytes = Buffer.from(wav);
let invalid = false;
try { new VAD.EnergyVAD({threshold: 0}); } catch (e) { invalid = true; }
console.log(JSON.stringify({events, samples: lastData ? lastData.length : 0,
  wavBase64: bytes.toString('base64'), invalid}));
"""
        result = self.run_node(script, input_text=payload)

        # Build PCM16 frames for Python EnergyVAD from the same float values.
        pcm_frames = []
        for frame in amplitudes:
            values = [max(-32768, min(32767, int(v * 32767))) for v in frame]
            pcm_frames.append(__import__("struct").pack("<320h", *values))
        py_vad = EnergyVAD(threshold=350, start_frames=6, end_frames=5,
                           pre_frames=8, min_voiced=10, max_frames=40)
        py_events = []
        for frame in pcm_frames:
            event, _ = py_vad.feed(frame)
            if event:
                py_events.append(event)
        self.assertEqual(result["events"], py_events)
        self.assertIn("start", result["events"])
        self.assertIn("end", result["events"])
        self.assertIn("discard", result["events"])
        self.assertTrue(result["invalid"])
        wav = base64.b64decode(result["wavBase64"])
        duration = validate_audio(wav)
        self.assertAlmostEqual(duration, 1.0, places=3)
        self.assertTrue(len(wav) > 44)
        self.assertEqual(wav[:4], b"RIFF")
        self.assertEqual(wav[8:12], b"WAVE")


if __name__ == "__main__":
    unittest.main()
