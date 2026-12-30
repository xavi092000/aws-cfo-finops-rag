"""Offline Evaluation Framework v2 for the FinOps AI Operator.

Public surface is assembled incrementally across the framework modules:
``contracts`` (Pydantic v2 contracts), ``validation`` (schema validation),
``scoring`` (deterministic financial scoring), ``retrieval`` (stage
metrics), ``judge`` (optional LLM-as-a-Judge, disabled by default),
``evaluation`` (case/report assembly), ``extraction`` (conservative
claim extraction that never fabricates bindings), ``fixtures``
(adversarial / judge fixtures) and ``experiment`` (Optuna-ready
experiment interface with stage-level telemetry).

No module in this package performs network calls, AWS operations or paid
API calls, and none of them imports the legacy pipeline.
"""
from __future__ import annotations

from evaluation_framework.contracts import FRAMEWORK_VERSION

__all__ = ["FRAMEWORK_VERSION"]
