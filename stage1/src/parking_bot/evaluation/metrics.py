"""Evaluation metrics (pure functions, no dependencies): retrieval, answers, tools, rates."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence


def dedupe_ranked(doc_ids: Iterable[str]) -> list[str]:
    """Collapse chunk-level results to a document ranking, keeping first occurrence."""
    seen: set[str] = set()
    ranked: list[str] = []
    for doc_id in doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ranked.append(doc_id)
    return ranked


def _validate_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be >= 1")


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of relevant documents found in the top ``k``."""
    _validate_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        raise ValueError("recall is undefined without relevant documents")
    return len(relevant_set & set(ranked[:k])) / len(relevant_set)


def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of the top ``k`` slots occupied by relevant documents (denominator ``k``)."""
    _validate_k(k)
    relevant_set = set(relevant)
    return sum(1 for doc in ranked[:k] if doc in relevant_set) / k


def hit_rate_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    _validate_k(k)
    return 1.0 if set(relevant) & set(ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    relevant_set = set(relevant)
    for position, doc in enumerate(ranked, start=1):
        if doc in relevant_set:
            return 1.0 / position
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (same as numpy's default)."""
    if not values:
        return 0.0
    if not 0 <= pct <= 100:
        raise ValueError("pct must be within [0, 100]")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


# ------------------------------------------------------------- answers / tools / rates
def facts_match(answer: str, patterns: Iterable[str]) -> bool:
    """True if every expected fact (case-insensitive regex) occurs in ``answer``."""
    return all(re.search(pattern, answer, re.IGNORECASE) for pattern in patterns)


def _arg_matches(actual: object, expected: object) -> bool:
    if expected is None:  # the argument must be absent / empty
        return actual in (None, "")
    return str(actual).strip().lower() == str(expected).strip().lower()


def tool_call_matches(
    calls: Sequence[Mapping], name: str, expected_args: Mapping | None = None
) -> bool:
    """True if some call has ``name`` and its args contain ``expected_args``.

    An expected value of ``None`` means the argument must be absent or empty (used to
    check that "right now" questions leave the time window to the system).
    """
    for call in calls:
        if call.get("name") != name:
            continue
        args = call.get("args") or {}
        if all(_arg_matches(args.get(k), v) for k, v in (expected_args or {}).items()):
            return True
    return False


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def precision_recall(true_pos: int, false_pos: int, false_neg: int) -> tuple[float, float]:
    """(precision, recall) of a binary detector; 0.0 when undefined."""
    return safe_ratio(true_pos, true_pos + false_pos), safe_ratio(true_pos, true_pos + false_neg)
