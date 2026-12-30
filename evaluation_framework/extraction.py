"""Conservative claim extraction from real runtime answer text (R9).

Policy: extraction reads *only* what the text literally contains. Every
contextual binding (``fact_id``, entity, metric, scope, period, rank,
sign) stays ``None`` unless the text itself states it — and this module
never tries to infer any. The scoring layer then classifies each
extracted claim honestly:

* a value that matches ground truth within tolerance links as
  ``incomplete_binding`` (verifiable, never credited as correct, never
  flagged as fabrication);
* a value that matches no expected fact stays unlinked and becomes an
  ``unsupported_value_claim`` (fabrication).

Deterministic and offline: regex over the provided text only — no
network, no LLM, no AWS, no access to the dataset.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Union

from evaluation_framework.contracts import AnswerClaim, Unit

_USD_AMOUNT_RE = re.compile(
    r"\$\s*(\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?"
    r"|\(?-?\d+(?:\.\d+)?\)?)")
_USD_WORD_RE = re.compile(
    r"(?<![\w$])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"
    r"\s*(?:USD|usd)\b")
_PERCENT_RE = re.compile(r"(?<![\w.%])(-?\d+(?:\.\d+)?)\s*%")


def _to_number(raw: str) -> Decimal | None:
    text = raw.replace(",", "").strip()
    negative_paren = text.startswith("(") and text.endswith(")")
    if negative_paren:
        text = text[1:-1]
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if negative_paren:
        value = -value
    return value if value.is_finite() else None


def extract_claims(text: str,
                   *,
                   case_id: str,
                   prefix: str = "ext") -> list[AnswerClaim]:
    """Extract literal USD/percent values from ``text`` as claims with
    **value + unit only**.

    Guarantees (test-enforced):

    * never sets ``fact_id`` or any contextual binding;
    * deterministic — same text yields byte-identical claims;
    * deduplicated on (value, unit) so repeated mentions cannot occupy
      the same expected fact twice;
    * only claims the text literally contains.
    """
    if not text or not text.strip():
        return []

    seen: set[tuple[str, str]] = set()
    claims: list[AnswerClaim] = []

    def add(value: Decimal, unit: Unit) -> None:
        key = (str(value), unit.value)
        if key in seen:
            return
        seen.add(key)
        claims.append(AnswerClaim.model_validate({
            "claim_id": f"{prefix}-{len(claims) + 1}",
            "value": value,
            "unit": unit.value,
        }))

    for match in _USD_AMOUNT_RE.finditer(text):
        number = _to_number(match.group(1))
        if number is not None:
            add(number, Unit.USD)
    for match in _USD_WORD_RE.finditer(text):
        number = _to_number(match.group(1))
        if number is not None:
            add(number, Unit.USD)
    for match in _PERCENT_RE.finditer(text):
        number = _to_number(match.group(1))
        if number is not None:
            add(number, Unit.PERCENT)

    return claims


__all__ = ["extract_claims"]
