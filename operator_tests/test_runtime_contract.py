import unittest
from dataclasses import asdict
from unittest.mock import Mock, patch

from operator_runtime.baseline import (
    DayRequest,
    EvidenceMetadata,
    MonthRequest,
    WeeklyRequest,
    request_from_selection,
    run_baseline,
)


VALID_PAYLOAD = {
    "route": "analytical",
    "answer": "test",
    "fallback": False,
    "sources": "Selected-period product, division, and day-level spend datasets",
    "top_results": [],
    "confidence": {
        "label": "Data-driven",
        "reason": "Analytical answer from selected-period data",
    },
    "timestamp": "2025-03-24 10:00:00",
}


class RequestContractTests(unittest.TestCase):
    def test_day_request_legacy_selection(self):
        request = DayRequest("Monday cost?", 2, ("Monday",))
        self.assertEqual(
            request.legacy_selection(),
            {"mode": "days", "week": 2, "day_labels": ["Monday"]},
        )

    def test_day_request_preserves_explicit_order_and_labels(self):
        request = DayRequest("Cost?", 4, ("Tuesday", "Wednesday", "Thursday"))
        self.assertEqual(request.day_labels, ("Tuesday", "Wednesday", "Thursday"))
        self.assertEqual(
            request.legacy_selection()["day_labels"],
            ["Tuesday", "Wednesday", "Thursday"],
        )

    def test_month_request_all_legacy_blocks(self):
        for block in ("A", "B", "C", "AB", "BC", "ABC"):
            with self.subTest(block=block):
                request = MonthRequest("Cost?", block)
                self.assertEqual(
                    request.legacy_selection(),
                    {"mode": "months", "monthly_block": block},
                )

    def test_weekly_request_still_backwards_compatible(self):
        request = WeeklyRequest("Cost?", (9, 10))
        self.assertEqual(
            request.legacy_selection(),
            {"mode": "weeks", "weeks": [9, 10], "number_of_weeks": 2},
        )

    def test_request_from_selection_supports_all_dataset_shapes(self):
        cases = [
            (
                {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2},
                WeeklyRequest,
                {"mode": "weeks", "weeks": [3, 4], "number_of_weeks": 2},
            ),
            (
                {"mode": "days", "week": 2, "day_labels": ["Monday"]},
                DayRequest,
                {"mode": "days", "week": 2, "day_labels": ["Monday"]},
            ),
            (
                {"mode": "months", "monthly_block": "B"},
                MonthRequest,
                {"mode": "months", "monthly_block": "B"},
            ),
        ]
        for selection, expected_type, expected_legacy in cases:
            with self.subTest(selection=selection):
                request = request_from_selection("Question?", selection)
                self.assertIsInstance(request, expected_type)
                self.assertEqual(request.legacy_selection(), expected_legacy)

    def test_request_from_selection_supports_legacy_day_count_shapes(self):
        cases = [
            (1, 3, ["Wednesday", "Thursday", "Friday"]),
            (2, 1, ["Monday"]),
            (9, 3, ["Monday", "Tuesday", "Wednesday"]),
            (12, 6, ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]),
        ]
        for week, count, labels in cases:
            with self.subTest(week=week, count=count):
                request = request_from_selection(
                    "Question?",
                    {"mode": "days", "week": week, "days": count},
                )
                self.assertIsInstance(request, DayRequest)
                self.assertEqual(request.day_labels, tuple(labels))

    def test_day_request_validation(self):
        invalid = [
            (2, ()),
            (2, ["Monday"]),
            (2, ("Funday",)),
            (2, ("Monday", "Monday")),
            (0, ("Monday",)),
            (13, ("Monday",)),
            (True, ("Monday",)),
            (1, ("Monday",)),
            (1, ("Tuesday",)),
        ]
        for week, labels in invalid:
            with self.subTest(week=week, labels=labels), self.assertRaises(ValueError):
                DayRequest("Q", week, labels)

    def test_day_request_validation_of_question(self):
        for question in ("", "   ", "x" * 4001):
            with self.subTest(length=len(question)), self.assertRaises(ValueError):
                DayRequest(question, 2, ("Monday",))

    def test_month_request_validation(self):
        for block in ("", "D", "AB C", "abc", 1, None, ["A"]):
            with self.subTest(block=block), self.assertRaises(ValueError):
                MonthRequest("Q", block)

    def test_request_factory_validation(self):
        invalid_selections = [
            None,
            {},
            {"mode": "quarters", "quarter": 1},
            {"mode": "weeks"},
            {"mode": "weeks", "weeks": "not-a-list"},
            {"mode": "weeks", "weeks": [2, 3], "number_of_weeks": 1},
            {"mode": "days"},
            {"mode": "days", "week": 1, "days": 5},
            {"mode": "days", "week": 2, "days": 7},
            {"mode": "days", "week": 2, "days": True},
            {"mode": "days", "week": 2, "day_labels": []},
            {"mode": "months"},
            {"mode": "months", "monthly_block": "D"},
            [],
        ]
        for selection in invalid_selections:
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                request_from_selection("Q", selection)

    def test_run_baseline_accepts_day_and_month_requests(self):
        for request, expected_selection in [
            (
                DayRequest("Monday?", 2, ("Monday",)),
                {"mode": "days", "week": 2, "day_labels": ["Monday"]},
            ),
            (
                MonthRequest("Month?", "BC"),
                {"mode": "months", "monthly_block": "BC"},
            ),
        ]:
            with self.subTest(request=request):
                engine = Mock(return_value=dict(VALID_PAYLOAD))
                result = run_baseline(request, pipeline=engine)
                engine.assert_called_once_with(
                    expected_selection,
                    request.question,
                    enable_audio=False,
                    auto_open_audio=False,
                )
                self.assertEqual(result.status, "answered")


class EvidenceMetadataTests(unittest.TestCase):
    def test_rag_metadata_is_preserved_exactly(self):
        top_results = [
            {
                "index": 8,
                "text": "allocation hierarchy",
                "filename": "06_aws_cost_allocation_policy.md",
                "chunk_id": "1",
                "semantic_score": 0.8,
                "bm25_score": 2.0,
                "rerank_score": 0.9,
            }
        ]
        payload = {
            "route": "general",
            "answer": "Grounded answer",
            "fallback": False,
            "sources": "06_aws_cost_allocation_policy.md (chunk 1)",
            "top_results": top_results,
            "confidence": {"label": "High", "reason": "Strong reranker match"},
            "timestamp": "2025-03-24 10:00:00",
        }
        result = run_baseline(
            WeeklyRequest("Q", (3, 4)),
            pipeline=Mock(return_value=payload),
        )
        self.assertIsInstance(result.evidence, EvidenceMetadata)
        self.assertEqual(result.evidence.sources, payload["sources"])
        self.assertEqual(result.evidence.top_results, top_results)
        self.assertEqual(result.evidence.confidence, payload["confidence"])
        self.assertEqual(result.evidence.timestamp, payload["timestamp"])
        self.assertEqual(result.sources, payload["sources"])
        self.assertEqual(asdict(result)["evidence"]["top_results"], top_results)

    def test_analytical_empty_results_are_preserved_not_replaced(self):
        result = run_baseline(
            WeeklyRequest("Q", (9,)),
            pipeline=Mock(return_value=dict(VALID_PAYLOAD)),
        )
        self.assertEqual(result.evidence.sources, VALID_PAYLOAD["sources"])
        self.assertEqual(result.evidence.top_results, [])
        self.assertEqual(result.evidence.confidence, VALID_PAYLOAD["confidence"])
        self.assertEqual(result.evidence.timestamp, VALID_PAYLOAD["timestamp"])

    def test_missing_metadata_is_not_fabricated(self):
        result = run_baseline(
            WeeklyRequest("Q", (9,)),
            pipeline=Mock(
                return_value={
                    "route": "general",
                    "answer": "test",
                    "fallback": False,
                }
            ),
        )
        self.assertEqual(result.status, "answered")
        self.assertIsNone(result.evidence.sources)
        self.assertIsNone(result.evidence.top_results)
        self.assertIsNone(result.evidence.confidence)
        self.assertIsNone(result.evidence.timestamp)
        self.assertIsNone(result.sources)

    def test_abstention_metadata_is_preserved(self):
        payload = {
            "route": "general",
            "answer": "I don't have enough information in the retrieved documents.",
            "fallback": True,
            "sources": "No sufficiently reliable retrieved sources",
            "top_results": [],
            "confidence": {"label": "Low", "reason": "Weak reranker match"},
            "timestamp": "2025-03-24 10:00:00",
        }
        result = run_baseline(
            WeeklyRequest("Q", (9,)),
            pipeline=Mock(return_value=payload),
        )
        self.assertEqual(result.status, "abstained")
        self.assertEqual(result.evidence.sources, payload["sources"])
        self.assertEqual(result.evidence.top_results, [])
        self.assertEqual(result.evidence.confidence, payload["confidence"])

    def test_failed_runtime_does_not_expose_or_fabricate_evidence(self):
        payload = {
            "route": "error",
            "answer": "internal detail",
            "fallback": True,
            "sources": "system_error",
            "top_results": [{"filename": "secret.md", "chunk_id": "1"}],
            "confidence": {"label": "Low"},
            "timestamp": "2025-03-24 10:00:00",
        }
        result = run_baseline(
            WeeklyRequest("Q", (9,)),
            pipeline=Mock(return_value=payload),
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.evidence, EvidenceMetadata())

    def test_metadata_is_copied_from_mutating_source(self):
        top_results = [{"filename": "a.md", "chunk_id": "1"}]
        payload = {
            "route": "general",
            "answer": "test",
            "fallback": False,
            "top_results": top_results,
        }
        result = run_baseline(
            WeeklyRequest("Q", (9,)),
            pipeline=Mock(return_value=payload),
        )
        payload["top_results"].append({"filename": "b.md", "chunk_id": "2"})
        self.assertEqual(result.evidence.top_results, [{"filename": "a.md", "chunk_id": "1"}])

    def test_injected_engine_never_imports_legacy_for_new_requests(self):
        with patch("operator_runtime.baseline.import_module") as importer:
            run_baseline(
                MonthRequest("Q", "A"),
                pipeline=Mock(return_value=dict(VALID_PAYLOAD)),
            )
            importer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
