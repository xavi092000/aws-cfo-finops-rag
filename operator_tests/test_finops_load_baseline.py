import unittest
from evaluations.finops_load_baseline import percentile, summarize, SyntheticApplication, ANSWER

class LoadBaselineTests(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertIsNone(percentile([], .95))
        self.assertEqual(percentile([3, 1, 2], .95), 3)
        self.assertEqual(percentile([1, 2, 3, 4], .50), 2)

    def test_classified_goodput_and_backpressure(self):
        rows = [{"outcome":"released","ms":100},{"outcome":"backpressure","ms":2}]
        report=summarize(rows,1)
        self.assertEqual(report["released_per_s"],1)
        self.assertEqual(report["backpressure_rate"],.5)
        self.assertEqual(report["unexpected_errors"],0)
        self.assertEqual(report["latency"]["released"]["p95_ms"],100)
        self.assertEqual(report["latency"]["backpressure"]["p95_ms"],2)

    def test_unexpected_failure(self):
        report=summarize([{"outcome":"unexpected_http_500","ms":1}],1)
        self.assertEqual(report["unexpected_errors"],1)
        self.assertIsNone(report["latency"]["released"]["p95_ms"])

    def test_synthetic_worker(self):
        worker=SyntheticApplication(1)
        result=worker.ask("synthetic",{},False)
        self.assertEqual(result["result"]["answer"],ANSWER)
        self.assertEqual((worker.calls,worker.active,worker.max_active),(1,0,1))

if __name__ == "__main__":
    unittest.main()
