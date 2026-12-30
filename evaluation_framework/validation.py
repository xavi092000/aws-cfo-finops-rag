"""Schema validation and frozen-integrity checks for Evaluation
Framework v2.

Two independent layers:

* **Schema validation** — a dataset file must parse under the v2
  Pydantic contracts (``GoldenDataset``) with all cross-field checks.
  This says nothing about factual correctness, which is the scoring
  layer's job.
* **Integrity validation** — byte-level SHA-256 of the frozen dataset
  files and the canonical held-out case hash must match the constants
  recorded in DECISION_LOG / calculate_ground_truth.

The canonicalization implemented here mirrors
``evaluations.calculate_ground_truth.canonical_cases_sha256`` exactly
(sort_keys + compact separators) without importing the legacy module, so
the package stays free of legacy imports; the backward-compatibility
tests assert both implementations agree.

Offline by construction: no network, no AWS, no paid API calls.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Union

from evaluation_framework.contracts import GoldenDataset

PathLike = Union[str, Path]

#: Frozen byte hashes of the dataset files (never regenerate silently).
V1_0_FILE_SHA256 = (
    "da5034795607bf468a501f862cbfae5475617c826f362e1a251a1164931c5de1")
V1_1_FILE_SHA256 = (
    "48fcdf262c4bce3fd66fdeed2a33644c732803e0950a6b65eb0cc436e88723c9")

#: Frozen canonical hash of the held-out split (identical in both
#: dataset versions; mirrors HELD_OUT_V1_0_CANONICAL_SHA256).
HELD_OUT_CANONICAL_SHA256 = (
    "4ded0a3949d5d62f56e01ff3eb80fc11492f5d099efbdc53d2a9a7e2bcc7f534")

FROZEN_FILE_HASHES: dict[str, str] = {
    "golden_dataset_v1.json": V1_0_FILE_SHA256,
    "golden_dataset_v1_1.json": V1_1_FILE_SHA256,
}


def file_sha256(path: PathLike) -> str:
    """Byte-level SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_cases_sha256(cases: list[dict[str, Any]]) -> str:
    """Canonical hash of raw case dicts (sort_keys, compact separators,
    UTF-8) — identical algorithm to evaluations.calculate_ground_truth."""
    canonical = json.dumps(cases, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_dataset(path: PathLike) -> GoldenDataset:
    """Parse and validate a Golden Dataset file under the v2 contracts.

    Raises ``pydantic.ValidationError`` when the schema (including all
    cross-field checks) does not hold.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return GoldenDataset.model_validate(payload)


def held_out_canonical_sha256(path: PathLike) -> str | None:
    """Canonical hash of the held-out cases of a dataset file, or
    ``None`` when the file has no held-out cases."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    held_out = [case for case in payload.get("cases", [])
                if case.get("split") == "held_out"]
    if not held_out:
        return None
    return canonical_cases_sha256(held_out)


def validate_dataset_integrity(
        path: PathLike,
        *,
        expected_file_sha256: str | None = None,
        expected_held_out_sha256: str | None = HELD_OUT_CANONICAL_SHA256
        ) -> dict[str, Any]:
    """Validate one dataset file: schema first, then frozen hashes.

    Returns a flat report dict. ``file_hash_matches`` compares against
    ``expected_file_sha256`` when given, otherwise against the frozen
    constant registered for this file name (if any). Hash mismatches are
    reported, never raised, so both checks always run; schema errors do
    raise because there is nothing left to report on.
    """
    path = Path(path)
    dataset = load_dataset(path)  # raises on schema violations

    digest = file_sha256(path)
    expected_file = expected_file_sha256
    if expected_file is None:
        expected_file = FROZEN_FILE_HASHES.get(path.name)
    file_hash_matches = expected_file is None or digest == expected_file

    held_digest = held_out_canonical_sha256(path)
    held_out_hash_matches = (
        expected_held_out_sha256 is None
        or held_digest is None
        or held_digest == expected_held_out_sha256)

    report: dict[str, Any] = {
        "path": str(path),
        "schema_valid": True,
        "dataset_version": dataset.dataset_version,
        "case_count": len(dataset.cases),
        "file_sha256": digest,
        "expected_file_sha256": expected_file,
        "file_hash_matches": file_hash_matches,
        "held_out_canonical_sha256": held_digest,
        "held_out_hash_matches": held_out_hash_matches,
    }
    report["all_passed"] = bool(file_hash_matches and held_out_hash_matches)
    return report


__all__ = [
    "FROZEN_FILE_HASHES",
    "HELD_OUT_CANONICAL_SHA256",
    "V1_0_FILE_SHA256",
    "V1_1_FILE_SHA256",
    "canonical_cases_sha256",
    "file_sha256",
    "held_out_canonical_sha256",
    "load_dataset",
    "validate_dataset_integrity",
]
