"""Targeted completion regressions, using the existing local reporting contract."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from finops_web import presentation

ROOT = Path(__file__).resolve().parents[1]
SELECTION = {"mode": "weeks", "weeks": [3, 4]}


class CompletionTests(TestCase):
    def test_chart_scopes_explicit(self):
        result = presentation.build_analysis(SELECTION, ROOT)
        self.assertEqual({k:v["scope"] for k,v in result["charts"].items()},
                         {"product":"products","service":"internal","trend":"products"})

    def test_preview_only_change_invalidates_analysis_id(self):
        first = presentation.build_analysis(SELECTION, ROOT)
        revised = deepcopy(first["preview"])
        revised["internal"]["variance_usd"] += 0.11
        with patch.object(presentation._reporting, "preview_summary", return_value=revised):
            second = presentation.build_analysis(SELECTION, ROOT)
        self.assertEqual(first["charts"], second["charts"])
        self.assertNotEqual(first["analysis_id"], second["analysis_id"])
