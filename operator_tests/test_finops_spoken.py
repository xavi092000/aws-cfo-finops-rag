import unittest
import threading
from unittest.mock import Mock
from types import SimpleNamespace
from finops_app.voice.spoken import spoken_text
from finops_app.voice.audio import PiperSpeaker
from finops_app.voice.replay import DEMO


class SpokenTests(unittest.TestCase):
    def test_actual_demo(self):
        result = spoken_text(DEMO)
        self.assertIn("16,514 US dollars and 51 cents", result)
        self.assertIn("13,704 US dollars and 61 cents", result)
        self.assertIn("service: Bedrock", result)
        self.assertIn("Rank 1.", result)
        self.assertIn("Week 3 and Week 4", result)
        self.assertIn("products dataset", result)
        self.assertNotIn("|", result)

    def test_negative_variance(self):
        line = "- Budget variance (actual minus allocated budget) | internal | Week 1 | service: Lambda: -1.01 USD"
        self.assertIn("minus 1 US dollar and 1 cent", spoken_text(line))

    def test_signed_percent_precision(self):
        line = "- Budget variance (% of allocated budget) | products | Week 1 | all entities: +0.05%"
        self.assertIn("plus 0 point zero five percent", spoken_text(line))

    def test_zero_and_large(self):
        for val, expected in [("0.00", "0 US dollars and 0 cents"),
                              ("123,456,789.09", "123,456,789 US dollars and 9 cents")]:
            row = f"- Actual cost | products | Week 1 | all entities: {val} USD"
            self.assertIn(expected, spoken_text(row))

    def test_general_answer_unchanged(self):
        for text in ["Can you specify the dataset?", "Policy: 10.50 USD.\nSources:\n[S1] policy", ""]:
            self.assertEqual(spoken_text(text), text)

    def test_unrecognized_format_unchanged(self):
        line = "- Unknown metric | products | Week 1 | all entities: 5.00 USD"
        self.assertEqual(spoken_text(line), line)

    def test_mixed_hybrid_preserves_documentary(self):
        financial = "- Actual cost | products | Week 1 | all entities: 5.00 USD"
        knowledge = "\n- Policy requires 2 approvals. [S1]\nSources:\n[S1] Policy."
        self.assertTrue(spoken_text(financial + knowledge).endswith(knowledge))

    def test_piper_receives_spoken_variant(self):
        voice, sd = Mock(), Mock()
        voice.synthesize.return_value = iter([SimpleNamespace(sample_rate=22050,
            sample_width=2, sample_channels=1, audio_int16_bytes=b"\x00\x04"*10)])
        self.assertTrue(PiperSpeaker(voice, sd).speak(DEMO, threading.Event(), Mock()))
        voice.synthesize.assert_called_once_with(spoken_text(DEMO))
