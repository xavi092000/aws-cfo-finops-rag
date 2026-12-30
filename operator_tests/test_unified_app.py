"""Offline contract tests for the unified FinOps application surface (Phase 1)."""
import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

from operator_runtime.query_catalog import normalize_selection
from finops_app.application import FinOpsApplication
from finops_app.harness import Harness
from finops_app.operations import (
    ConfirmationRequired,
    OPERATION_TOKENS,
    FinOpsOperations,
)
from finops_app.powerbi import PowerBIConfig, PowerBIConnector
from finops_app import reporting
from finops_app import selection as sel
from finops_app.unified import UnifiedFinOpsApp, build_voice_namespace, launch_voice

ROOT = Path(__file__).resolve().parents[1]
ID = "00000000-0000-0000-0000-000000000001"
URL = "https://app.powerbi.com/groups/me/reports/example"
CONFIG = PowerBIConfig(URL, ID, ID, "private-secret", ID, ID)


class SelectionTests(unittest.TestCase):
    def test_days_selection_rules(self):
        out = sel.validate_days("A", 1, 2)
        self.assertEqual(out, {"mode": "days", "week": 1,
                               "day_labels": ["Wednesday", "Thursday"]})
        normalize_selection(out)
        self.assertEqual(sel.validate_days("C", 12, 6)["day_labels"],
                         ["Monday", "Tuesday", "Wednesday", "Thursday",
                          "Friday", "Saturday"])
        for block, week, days in [("A", 1, 5), ("A", 2, 7), ("A", 5, 1),
                                  ("D", 2, 1), ("A", 2, 0), ("A", 2, True)]:
            with self.subTest(block=block, week=week, days=days):
                with self.assertRaises(sel.SelectionError):
                    sel.validate_days(block, week, days)

    def test_weeks_selection_rules(self):
        out = sel.validate_weeks("B", "6, 5")
        self.assertEqual(out, {"mode": "weeks", "weeks": [5, 6],
                               "number_of_weeks": 2})
        normalize_selection(out)
        for block, weeks in [("A", [1, 3]), ("A", [1, 1]), ("B", [4, 5]),
                             ("A", [1, 2, 3, 4]), ("C", [])]:
            with self.subTest(block=block, weeks=weeks):
                with self.assertRaises(sel.SelectionError):
                    sel.validate_weeks(block, weeks)

    def test_months_selection_rules(self):
        self.assertEqual(sel.validate_months("ab"),
                         {"mode": "months", "monthly_block": "AB"})
        for bad in ("D", "AC", "", "ABCD"):
            with self.subTest(bad=bad), self.assertRaises(sel.SelectionError):
                sel.validate_months(bad)

    def test_canonical_legacy_selection(self):
        days = sel.canonical_selection({"mode": "days", "week": 1, "days": 2,
                                        "block": "A", "period": "Wednesday to Thursday"})
        self.assertEqual(days, {"mode": "days", "week": 1,
                                "day_labels": ["Wednesday", "Thursday"]})
        weeks = sel.canonical_selection({"mode": "weeks", "block": "B",
                                         "weeks": [5, 6], "number_of_weeks": 2})
        self.assertEqual(weeks, {"mode": "weeks", "weeks": [5, 6], "number_of_weeks": 2})
        months = sel.canonical_selection({"mode": "months", "monthly_block": "BC"})
        self.assertEqual(months, {"mode": "months", "monthly_block": "BC"})
        for value in (None, {}, {"mode": "quarters"}, {"mode": "days"},
                      {"mode": "months", "monthly_block": "D"}):
            with self.subTest(value=value), self.assertRaises(sel.SelectionError):
                sel.canonical_selection(value)

    def test_interactive_prompt_all_modes(self):
        prompts = iter(["1", "A", "1", "2"])
        self.assertEqual(sel.prompt_selection(lambda _prompt="": next(prompts), lambda *_: None),
                         {"mode": "days", "week": 1,
                          "day_labels": ["Wednesday", "Thursday"]})
        prompts = iter(["2", "B", "5,6"])
        self.assertEqual(sel.prompt_selection(lambda _prompt="": next(prompts), lambda *_: None),
                         {"mode": "weeks", "weeks": [5, 6], "number_of_weeks": 2})
        prompts = iter(["3", "AB"])
        self.assertEqual(sel.prompt_selection(lambda _prompt="": next(prompts), lambda *_: None),
                         {"mode": "months", "monthly_block": "AB"})

    def test_interactive_prompt_reprompts_on_invalid_input(self):
        values = iter(["9", "1", "D", "A", "5", "2", "7", "3"])
        outputs = []
        out = sel.prompt_selection(lambda _prompt="": next(values),
                                   lambda *parts: outputs.append(" ".join(map(str, parts))))
        self.assertEqual(out, {"mode": "days", "week": 2,
                               "day_labels": ["Monday", "Tuesday", "Wednesday"]})
        self.assertTrue(any("Invalid" in line for line in outputs))

    def test_selection_label(self):
        self.assertEqual(sel.selection_label({"mode": "days", "week": 1,
                                              "day_labels": ["Wednesday", "Thursday"]}),
                         "Week 1: Wednesday to Thursday")
        self.assertEqual(sel.selection_label({"mode": "weeks", "weeks": [3, 4]}),
                         "Weeks 3, 4")
        self.assertEqual(sel.selection_label({"mode": "months", "monthly_block": "AB"}),
                         "Months block AB")


class ReportingTests(unittest.TestCase):
    def test_preview_is_offline_deterministic_and_complete(self):
        first = reporting.preview_summary({"mode": "weeks", "weeks": [3, 4]}, ROOT)
        second = reporting.preview_summary({"mode": "weeks", "weeks": [3, 4]}, ROOT)
        self.assertEqual(first, second)
        self.assertGreater(first["products"]["rows"], 0)
        self.assertGreater(first["internal"]["rows"], 0)
        self.assertGreater(first["products"]["actual_cost_usd"], 0)
        self.assertGreater(first["products"]["allocated_budget_usd"], 0)
        self.assertEqual(first["label"], "Weeks 3, 4")

    def test_graph_narration_offline_for_all_modes(self):
        for selection in ({"mode": "days", "week": 1, "day_labels": ["Wednesday", "Thursday"]},
                          {"mode": "weeks", "weeks": [3, 4]},
                          {"mode": "months", "monthly_block": "AB"}):
            with self.subTest(selection=selection):
                text = reporting.generate_narration(selection, ROOT)
                self.assertIn("Top Cost Variance by Product", text)
                self.assertIn("Top Cost by Service", text)
                self.assertNotIn("DATA_NOT_AVAILABLE dollars", text)
                self.assertEqual(text, reporting.generate_narration(selection, ROOT))

    def test_report_markdown_contains_only_public_fields(self):
        result = {"status": "released", "behavior": "answer",
                  "answer": "- Actual cost | products | Weeks 3, 4 | all entities: 100.00 USD"}
        report = reporting.format_report({
            "selection": {"mode": "weeks", "weeks": [3, 4]},
            "result": result,
            "narration": "Dashboard narration for Weeks 3, 4.",
            "preview": reporting.preview_summary({"mode": "weeks", "weeks": [3, 4]}, ROOT),
            "powerbi": {"status": "available", "url": URL},
        })
        self.assertIn("Weeks 3, 4", report)
        self.assertIn(result["answer"], report)
        self.assertIn("Dashboard narration", report)
        self.assertIn(URL, report)
        self.assertNotIn("private-secret", report)

    def test_write_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            reporting.write_report(path, "# Report\n")
            self.assertEqual(path.read_text(encoding="utf-8"), "# Report\n")


class OperationTests(unittest.TestCase):
    def make_ops(self):
        connector = Mock(spec=PowerBIConnector)
        connector.check.return_value = {"mode": "read_only", "network_calls": 0}
        connector.report.return_value = {"status": "available", "url": URL}
        connector.latest_refresh.return_value = {"status": "retrieved", "refresh": {}}
        update = Mock(return_value=True)
        refresh = Mock(return_value=True)
        ops = FinOpsOperations(connector, update_views=update, refresh_powerbi=refresh)
        return ops, connector, update, refresh

    def test_catalog_separates_read_only_and_mutative(self):
        ops, connector, update, refresh = self.make_ops()
        catalog = {row["name"]: row for row in ops.catalog()}
        self.assertFalse(catalog["powerbi_report"]["mutative"])
        self.assertFalse(catalog["preview"]["mutative"])
        self.assertTrue(catalog["refresh_powerbi"]["mutative"])
        self.assertTrue(catalog["update_powerbi_views"]["mutative"])
        self.assertEqual(catalog["refresh_powerbi"]["confirmation"],
                         OPERATION_TOKENS["refresh_powerbi"])
        self.assertEqual(connector.mock_calls, [])
        self.assertEqual(update.mock_calls, [])
        self.assertEqual(refresh.mock_calls, [])

    def test_read_only_operations(self):
        ops, connector, update, refresh = self.make_ops()
        self.assertEqual(ops.powerbi_check(), {"mode": "read_only", "network_calls": 0})
        self.assertEqual(ops.powerbi_report()["url"], URL)
        self.assertEqual(ops.powerbi_history()["status"], "retrieved")
        self.assertIn("products", ops.preview({"mode": "weeks", "weeks": [3]}, ROOT))
        self.assertIn("Top Cost Variance by Product",
                      ops.narration({"mode": "weeks", "weeks": [3]}, ROOT))
        self.assertEqual(update.mock_calls, [])
        self.assertEqual(refresh.mock_calls, [])

    def test_mutative_operations_require_exact_confirmation(self):
        ops, connector, update, refresh = self.make_ops()
        for bad in (None, False, True, "", "yes", "confirm_refresh_powerbi"):
            with self.subTest(bad=bad), self.assertRaises(ConfirmationRequired):
                ops.refresh_powerbi(confirmation=bad)
        refresh.assert_not_called()
        token = OPERATION_TOKENS["refresh_powerbi"]
        out = ops.refresh_powerbi(confirmation=token)
        self.assertEqual(out, {"status": "executed", "operation": "refresh_powerbi",
                               "backend_result": True})
        refresh.assert_called_once_with()

        selection = {"mode": "weeks", "weeks": [3, 4]}
        for bad in (None, "", OPERATION_TOKENS["update_powerbi_views"] + " "):
            with self.subTest(bad=bad), self.assertRaises(ConfirmationRequired):
                ops.update_powerbi_views(selection, confirmation=bad)
        update.assert_not_called()
        token = OPERATION_TOKENS["update_powerbi_views"]
        out = ops.update_powerbi_views(selection, confirmation=token)
        self.assertEqual(out["status"], "executed")
        update.assert_called_once_with({"mode": "weeks", "weeks": [3, 4],
                                        "number_of_weeks": 2})

    def test_update_views_validates_selection_before_backend(self):
        ops, connector, update, refresh = self.make_ops()
        with self.assertRaises(sel.SelectionError):
            ops.update_powerbi_views({"mode": "weeks", "weeks": [13]},
                                     confirmation=OPERATION_TOKENS["update_powerbi_views"])
        update.assert_not_called()


class FakeOperator:
    def __init__(self, result=None):
        self.calls = []
        self.result = result or {
            "status": "released", "behavior": "answer",
            "answer": "- Actual cost | products | Weeks 3, 4 | all entities: 198.00 USD",
        }

    def run(self, question, selection):
        self.calls.append((question, selection))
        return {"result": dict(self.result), "trace": {"hidden": "trace-not-public"}}


def make_app(root=ROOT, operator=None, harness_limits=None):
    operator = operator or FakeOperator()
    connector = PowerBIConnector(CONFIG)
    application = FinOpsApplication(operator, connector)
    harness = Harness(application, **(harness_limits or {}))
    return UnifiedFinOpsApp(root, harness=harness, connector=connector), operator, harness


class UnifiedAppTests(unittest.TestCase):
    def test_ask_uses_harness_v3_reporting_and_closes_one_shot_session(self):
        app, operator, harness = make_app()
        out = asyncio.run(app.ask(
            "What is product actual cost in weeks 3 and 4?",
            {"mode": "weeks", "weeks": [3, 4]},
            include_report=True, include_narration=True, include_preview=True))
        self.assertEqual(out["status"], "released")
        self.assertEqual(out["behavior"], "answer")
        self.assertIn("198.00 USD", out["answer"])
        self.assertIn("Top Cost Variance by Product", out["narration"])
        self.assertEqual(out["preview"]["label"], "Weeks 3, 4")
        self.assertEqual(out["powerbi"]["url"], URL)
        self.assertEqual(operator.calls[0][0],
                         "What is product actual cost in weeks 3 and 4?")
        self.assertEqual(operator.calls[0][1],
                         {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2})
        self.assertNotIn("trace-not-public", json.dumps(out))
        self.assertEqual(harness.sessions, {})

    def test_ask_report_attachment_only_for_answer(self):
        operator = FakeOperator({"status": "released", "behavior": "clarify",
                                 "answer": "Which scope?"})
        app, _, _ = make_app(operator=operator)
        out = asyncio.run(app.ask("Cost?", {"mode": "weeks", "weeks": [3]},
                                  include_report=True))
        self.assertEqual(out["status"], "released")
        self.assertNotIn("powerbi", out)

    def test_ask_blocked_result_is_sanitized(self):
        operator = FakeOperator({"status": "blocked", "answer": "raw unsafe detail",
                                 "block_stage": "response_gate"})
        app, _, _ = make_app(operator=operator)
        out = asyncio.run(app.ask("Unsafe?", {"mode": "weeks", "weeks": [3]},
                                  include_narration=True))
        self.assertEqual(out["status"], "blocked")
        self.assertNotIn("raw unsafe detail", json.dumps(out))
        self.assertNotIn("narration", out)

    def test_ask_without_live_harness_is_explicit(self):
        app = UnifiedFinOpsApp(ROOT, harness=None, connector=PowerBIConnector(CONFIG))
        out = asyncio.run(app.ask("Cost?", {"mode": "weeks", "weeks": [3]}))
        self.assertEqual(out["status"], "live_required")

    def test_ask_writes_report_file(self):
        app, _, _ = make_app()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.md"
            out = asyncio.run(app.ask("Cost?", {"mode": "weeks", "weeks": [3, 4]},
                                      include_narration=True, report_path=path))
            self.assertEqual(out["status"], "released")
            text = path.read_text(encoding="utf-8")
            self.assertIn("198.00 USD", text)
            self.assertIn("Top Cost Variance by Product", text)

    def test_interactive_followup_memory_and_commands(self):
        app, operator, harness = make_app()
        commands = iter([
            "What is product actual cost in week 3?",
            "What about week 4?",
            "/history",
            "/preview",
            "/narration",
            "/help",
            "/quit",
        ])
        outputs = []
        asyncio.run(app.run_interactive(
            selection={"mode": "weeks", "weeks": [3]},
            input_fn=lambda _prompt="": next(commands),
            output_fn=lambda *parts: outputs.append(" ".join(map(str, parts)))))
        self.assertEqual(len(operator.calls), 2)
        self.assertEqual(operator.calls[0][0], "What is product actual cost in week 3?")
        self.assertTrue(operator.calls[1][0].startswith(
            "Previous confirmed question (context only):"))
        text = "\n".join(outputs)
        self.assertIn("What is product actual cost in week 3?", text)
        self.assertIn("Top Cost Variance by Product", text)
        self.assertIn("Weeks 3", text)
        self.assertEqual(harness.sessions, {})

    def test_interactive_mutative_commands_need_typed_confirmation(self):
        connector = Mock(spec=PowerBIConnector)
        connector.report.return_value = {"status": "available", "url": URL}
        connector.check.return_value = {"mode": "read_only"}
        refresh = Mock(return_value=True)
        update = Mock(return_value=True)
        ops = FinOpsOperations(connector, update_views=update, refresh_powerbi=refresh)
        app = UnifiedFinOpsApp(ROOT, harness=None, connector=connector,
                               operations=ops, allow_live=True)
        prompts = iter(["/refresh", "nope", "/refresh", OPERATION_TOKENS["refresh_powerbi"],
                        "/update-views", OPERATION_TOKENS["update_powerbi_views"], "/quit"])
        outputs = []
        # input_fn is used both for shell commands and confirmation lines.
        asyncio.run(app.run_interactive(
            selection={"mode": "weeks", "weeks": [3, 4]},
            input_fn=lambda prompt="": next(prompts),
            output_fn=lambda *parts: outputs.append(" ".join(map(str, parts)))))
        self.assertEqual(refresh.call_count, 1)
        self.assertEqual(update.call_count, 1)
        self.assertEqual(update.call_args.args[0],
                         {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2})
        text = "\n".join(outputs)
        self.assertIn("confirmation_required", text)
        self.assertIn("executed", text)


class VoiceLaunchTests(unittest.TestCase):
    def test_voice_check_offline_never_imports_audio_network(self):
        out = launch_voice(None, live=False, language="en", model_path=ROOT / "missing.onnx")
        self.assertEqual(out["network_calls"], 0)
        self.assertIn("groq_key_configured", out)

    def test_voice_live_rejects_invalid_selection_before_device_access(self):
        with self.assertRaises(sel.SelectionError):
            launch_voice({"mode": "weeks", "weeks": [13]}, live=True, language="en")

    def test_voice_namespace_defaults(self):
        ns = build_voice_namespace()
        self.assertEqual(ns.max_turns, 3)
        self.assertEqual(ns.threshold, 350)
        self.assertFalse(ns.auto_confirm)
        self.assertFalse(ns.headphones)
        self.assertFalse(ns.include_report)


class CliTests(unittest.TestCase):
    def run_main(self, argv):
        from finops_app.__main__ import main
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = main(argv)
        return code, stream.getvalue()

    def test_preview_and_narration_cli_offline(self):
        selection = json.dumps({"mode": "weeks", "weeks": [3, 4]})
        code, output = self.run_main(["preview", "--selection-json", selection])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["preview"]["label"], "Weeks 3, 4")
        code, output = self.run_main(["narration", "--selection-json", selection])
        self.assertEqual(code, 0)
        self.assertIn("Top Cost Variance by Product", json.loads(output)["narration"])

    def test_chat_one_shot_without_live_returns_live_required(self):
        code, output = self.run_main(["chat", "--selection-json",
                                      '{"mode":"weeks","weeks":[3]}',
                                      "--question", "Cost?"])
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(output)["status"], "live_required")

    def test_ops_list_and_confirmation_gate_cli(self):
        code, output = self.run_main(["ops", "list"])
        self.assertEqual(code, 0)
        names = {row["name"] for row in json.loads(output)["operations"]}
        self.assertIn("refresh_powerbi", names)
        code, output = self.run_main(["ops", "refresh", "--live"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output)["status"], "confirmation_required")
        code, output = self.run_main(["ops", "refresh", "--live", "--confirm", "yes"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output)["status"], "confirmation_required")


if __name__ == "__main__":
    unittest.main()
