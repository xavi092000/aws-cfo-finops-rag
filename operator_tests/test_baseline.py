import unittest
from unittest.mock import Mock, patch

from operator_runtime.baseline import WeeklyRequest, run_baseline, SAFE_ERROR


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.request = WeeklyRequest("What is the total cost?", (9, 10))

    def test_selection_and_audio_disabled(self):
        engine = Mock(return_value={"route": "analytical", "answer": "test", "fallback": False})
        result = run_baseline(self.request, pipeline=engine)
        engine.assert_called_once_with(
            {"mode": "weeks", "weeks": [9, 10], "number_of_weeks": 2},
            self.request.question, enable_audio=False, auto_open_audio=False)
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.route, "analytical")

    def test_general_and_hybrid(self):
        for route in ("general", "hybrid"):
            with self.subTest(route=route):
                result = run_baseline(self.request, pipeline=Mock(return_value={
                    "route": route, "answer": "test", "fallback": False}))
                self.assertEqual((result.route, result.status), (route, "answered"))

    def test_abstention(self):
        result = run_baseline(self.request, pipeline=Mock(return_value={
            "route": "general", "answer": "Insufficient evidence", "fallback": True}))
        self.assertEqual(result.status, "abstained")

    def test_error_is_not_abstention(self):
        result = run_baseline(self.request, pipeline=Mock(return_value={
            "route": "error", "answer": "internal detail", "fallback": True}))
        self.assertEqual((result.status, result.answer), ("failed", SAFE_ERROR))

    def test_exception_does_not_leak(self):
        result = run_baseline(self.request, pipeline=Mock(side_effect=RuntimeError("secret")))
        self.assertEqual(result.answer, SAFE_ERROR)
        self.assertEqual(result.status, "failed")

    def test_invalid_payloads_fail_closed(self):
        for raw in (None, {}, {"route": "unknown", "answer": "x", "fallback": False},
                    {"route": "general", "answer": "", "fallback": False},
                    {"route": "general", "answer": "x"},
                    {"route": "general", "answer": "x", "fallback": "false"}):
            with self.subTest(raw=raw):
                self.assertEqual(run_baseline(self.request, pipeline=Mock(return_value=raw)).status, "failed")

    def test_injected_engine_never_imports_legacy(self):
        with patch("operator_runtime.baseline.import_module") as importer:
            run_baseline(self.request, pipeline=Mock(return_value={
                "route": "general", "answer": "test", "fallback": False}))
            importer.assert_not_called()

    def test_default_engine_loaded_lazily(self):
        engine = Mock(return_value={"route": "analytical", "answer": "test", "fallback": False})
        with patch("operator_runtime.baseline.import_module") as importer:
            importer.return_value.run_finops_cfo_pipeline = engine
            self.assertEqual(run_baseline(self.request).status, "answered")
            importer.assert_called_once_with("cfo_finops_athena_rag_final")

    def test_metrics_exclude_question_and_answer(self):
        result = run_baseline(self.request, pipeline=Mock(return_value={
            "route": "analytical", "answer": "private", "fallback": False}))
        self.assertEqual(set(result.safe_metrics()), {"run_id", "status", "route", "latency_ms"})
        self.assertGreaterEqual(result.latency_ms, 0)

    def test_unique_run_ids(self):
        engine = Mock(return_value={"route": "general", "answer": "test", "fallback": False})
        self.assertNotEqual(run_baseline(self.request, pipeline=engine).run_id,
                            run_baseline(self.request, pipeline=engine).run_id)

    def test_invalid_week_selections(self):
        for weeks in ((), (0,), (13,), (9, 11), (10, 9), (9, 9), (1, 2), (True,), (9.0,)):
            with self.subTest(weeks=weeks), self.assertRaises(ValueError):
                WeeklyRequest("Q", weeks)

    def test_invalid_questions(self):
        for question in ("", "  ", "x" * 4001):
            with self.subTest(question=question[:10]), self.assertRaises(ValueError):
                WeeklyRequest(question, (9,))

    def test_week_one_is_valid_alone(self):
        self.assertEqual(WeeklyRequest("Q", (1,)).legacy_selection()["weeks"], [1])


if __name__ == "__main__":
    unittest.main()
