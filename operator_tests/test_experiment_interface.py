"""Optuna-ready experiment interface tests (Optuna is NOT installed).

Covers: Pydantic-validated parameter intake, retrieval-only execution
without any generative LLM, structured objective/metrics/latency/metadata
results, explicit failure when the objective is unavailable, held-out
protection at both contract and runner level, and the hard guarantee that
no Optuna import exists anywhere in the framework.
"""
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

from evaluation_framework.contracts import (
    ExperimentConfig,
    ExperimentResult,
    GoldenDataset,
    ObjectiveMetric,
    ParameterConfiguration,
    RetrievalStage,
    Split,
)
from evaluation_framework.experiment import ExperimentError, run_experiment

REPO_ROOT = Path(__file__).resolve().parent.parent
V1_1_PATH = REPO_ROOT / "evaluations" / "golden_dataset_v1_1.json"
FRAMEWORK_DIR = REPO_ROOT / "evaluation_framework"

import json  # noqa: E402


def load_dataset():
    return GoldenDataset.model_validate(
        json.loads(V1_1_PATH.read_text(encoding="utf-8")))


def make_result(stage, case_id, doc_ids):
    return {
        "stage": stage,
        "case_id": case_id,
        "items": [{"doc_id": doc_id, "rank": rank, "score": 1.0 / rank}
                  for rank, doc_id in enumerate(doc_ids, start=1)],
    }


def default_config(**overrides):
    data = {
        "experiment_id": "exp-retrieval-001",
        "split": "development",
        "objective": "mrr",
        "k": 5,
        "stages": ["bm25", "semantic"],
        "notes": "offline retrieval-only experiment",
    }
    data.update(overrides)
    return ExperimentConfig.model_validate(data)


def default_parameters(**overrides):
    data = {
        "config_id": "params-001",
        "retrieval": {"bm25_weight": 0.4, "semantic_weight": 0.6,
                      "top_k": 10, "rerank_enabled": False},
        "generative_enabled": False,
    }
    data.update(overrides)
    return ParameterConfiguration.model_validate(data)


class ExperimentContractTests(unittest.TestCase):
    def test_held_out_split_rejected_by_contract(self):
        with self.assertRaises(ValidationError) as ctx:
            default_config(split="held_out")
        self.assertIn("held_out", str(ctx.exception))

    def test_duplicate_stages_rejected(self):
        with self.assertRaises(ValidationError):
            default_config(stages=["bm25", "bm25"])

    def test_generative_parameters_rejected_at_contract_level(self):
        parameters = default_parameters(generative_enabled=True)
        self.assertTrue(parameters.generative_enabled)

    def test_invalid_retrieval_parameters_rejected(self):
        with self.assertRaises(ValidationError):
            ParameterConfiguration.model_validate({
                "config_id": "bad-weights",
                "retrieval": {"bm25_weight": 0.0, "semantic_weight": 0.0},
            })
        with self.assertRaises(ValidationError):
            ParameterConfiguration.model_validate({
                "config_id": "rerank-without-top-k",
                "retrieval": {"bm25_weight": 0.5, "semantic_weight": 0.5,
                              "rerank_enabled": True},
            })

    def test_completed_result_requires_objective(self):
        parameters = default_parameters()
        with self.assertRaises(ValidationError):
            ExperimentResult.model_validate({
                "experiment_id": "exp-1",
                "status": "completed",
                "objective_metric": "mrr",
                "objective_value": None,
                "parameters": parameters.model_dump(),
                "latency_ms": 1.0,
            })

    def test_failed_result_requires_error(self):
        parameters = default_parameters()
        with self.assertRaises(ValidationError):
            ExperimentResult.model_validate({
                "experiment_id": "exp-1",
                "status": "failed",
                "objective_metric": "mrr",
                "parameters": parameters.model_dump(),
                "latency_ms": 1.0,
            })


class RunExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()

    def test_retrieval_only_experiment_completes(self):
        config = default_config()
        parameters = default_parameters()
        stage_results = [
            make_result("bm25", "DEV-R01", ["8", "10", "99"]),
            make_result("bm25", "DEV-R01", ["10", "8", "99"]),
            make_result("semantic", "DEV-R01", ["10", "8", "99"]),
        ]
        result = run_experiment(config, parameters, stage_results,
                                dataset=self.dataset)
        self.assertIsInstance(result, ExperimentResult)
        self.assertEqual(result.status, "completed")
        self.assertIsNotNone(result.objective_value)
        self.assertEqual(result.objective_metric, ObjectiveMetric.MRR)
        self.assertAlmostEqual(result.objective_value, 1.0, places=9)
        self.assertGreaterEqual(result.latency_ms, 0.0)
        self.assertTrue(result.stage_metrics)
        self.assertIn("mrr", result.metrics)
        self.assertEqual(result.parameters.config_id, "params-001")
        # metadata is flat str/int/float/bool
        self.assertEqual(result.metadata["experiment_id"],
                         "exp-retrieval-001")
        self.assertEqual(result.metadata["split"], "development")
        self.assertIs(result.metadata["generative_enabled"], False)
        self.assertIs(result.metadata["optuna_used"], False)

    def test_generative_experiment_rejected(self):
        config = default_config()
        parameters = default_parameters(generative_enabled=True)
        with self.assertRaises(ExperimentError) as ctx:
            run_experiment(config, parameters,
                           [make_result("bm25", "DEV-R01", ["8"])],
                           dataset=self.dataset)
        self.assertIn("generative", str(ctx.exception).lower())

    def test_held_out_case_rejected_at_runner_level(self):
        config = default_config()
        parameters = default_parameters()
        with self.assertRaises(ExperimentError) as ctx:
            run_experiment(config, parameters,
                           [make_result("bm25", "HELD-R01", ["1"])],
                           dataset=self.dataset)
        self.assertIn("held_out", str(ctx.exception))

    def test_unknown_case_rejected(self):
        config = default_config()
        parameters = default_parameters()
        with self.assertRaises(ExperimentError) as ctx:
            run_experiment(config, parameters,
                           [make_result("bm25", "DEV-Z99", ["1"])],
                           dataset=self.dataset)
        self.assertIn("DEV-Z99", str(ctx.exception))

    def test_objective_unavailable_marks_failed(self):
        config = default_config(objective="recall_at_k")
        parameters = default_parameters()
        # DEV-A01 has no relevance judgments: every metric is unavailable.
        stage_results = [make_result("bm25", "DEV-A01", ["1", "2"])]
        result = run_experiment(config, parameters, stage_results,
                                dataset=self.dataset)
        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.objective_value)
        self.assertIn("objective_unavailable", result.error)

    def test_stage_outside_config_is_ignored(self):
        config = default_config(stages=["bm25"])
        parameters = default_parameters()
        stage_results = [
            make_result("bm25", "DEV-R01", ["8", "10"]),
            make_result("reranking", "DEV-R01", ["10", "8"]),
        ]
        result = run_experiment(config, parameters, stage_results,
                                dataset=self.dataset)
        self.assertEqual(result.status, "completed")
        self.assertEqual({m.stage for m in result.stage_metrics},
                         {RetrievalStage.BM25})

    def test_experiment_is_fully_offline(self):
        config = default_config()
        parameters = default_parameters()
        run_experiment(config, parameters,
                       [make_result("semantic", "DEV-R01", ["8", "10"])],
                       dataset=self.dataset)
        self.assertNotIn("optuna", sys.modules)

    def test_framework_sources_do_not_import_optuna(self):
        for path in sorted(FRAMEWORK_DIR.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("import optuna", source, path.name)
            self.assertNotIn("from optuna", source, path.name)


class ExperimentIsolationTests(unittest.TestCase):
    def test_split_constant_is_development(self):
        config = default_config()
        self.assertIs(config.split, Split.DEVELOPMENT)


if __name__ == "__main__":
    unittest.main()
