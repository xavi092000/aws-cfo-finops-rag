import tempfile
import unittest
from pathlib import Path

from evaluations.finops_alerting_install import COMPOSE, PROM, RULES, TESTS, plan

class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / PROM).parent.mkdir(parents=True)
        for name in (RULES, TESTS):
            (self.root / name).write_text("fixture")
        (self.root / PROM).write_bytes(b"global:\n  scrape_interval: 15s\n\nscrape_configs:\n  - job_name: finops-api\n")
        (self.root / COMPOSE).write_bytes(b"services:\n  prometheus:\n    volumes:\n      - ./deploy/observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro\n")

    def test_additive_idempotent(self):
        for p, content in plan(self.root).items():
            self.assertIn(b"/etc/prometheus/alerts.yml", content)
            p.write_bytes(content)
        for p, content in plan(self.root).items():
            self.assertEqual(p.read_bytes(), content)

    def test_windows_line_endings(self):
        for name in (PROM, COMPOSE):
            p = self.root / name
            p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
        for p, content in plan(self.root).items():
            self.assertNotIn(b"\n", content.replace(b"\r\n", b""))

    def test_conflicting_rules(self):
        p = self.root / PROM
        p.write_bytes(b"rule_files: [other.yml]\n" + p.read_bytes())
        with self.assertRaises(ValueError):
            plan(self.root)

    def test_missing_mount_no_mutation(self):
        p = self.root / COMPOSE
        p.write_bytes(b"services: {}\n")
        original = (self.root / PROM).read_bytes()
        with self.assertRaises(ValueError):
            plan(self.root)
        self.assertEqual(original, (self.root / PROM).read_bytes())

    def test_missing_rule_file(self):
        (self.root / RULES).unlink()
        with self.assertRaises(ValueError):
            plan(self.root)

if __name__ == "__main__":
    unittest.main()
