"""Statistics utilities for evaluation reports: CIs, reliability, proper scores, paired tests.

Everything here works on aggregate-safe structures (lists of (probability, outcome) pairs, per-case scores) and
flags small cells (n < SMALL_CELL) so reports never present unstable numbers as findings.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from typing import Any

SMALL_CELL = 30
RELIABILITY_EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0000001)
UNLISTED_CLASS = "__unlisted__"


def wilson_ci(successes: float, n: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def all_class_pairs(records: Iterable[dict[str, Any]], classes: Sequence[str]) -> list[tuple[float, bool]]:
    """One (probability, outcome) pair per case per class, including the explicit unlisted class.

    ``records`` are diagnostic-eval case records (ranked, gold, unlisted_mass). Gold None means the truth is
    outside the catalog. Errors and ambiguous labels are skipped.
    """
    pairs = []
    for record in records:
        if "error" in record or record.get("label_status") == "ambiguous":
            continue
        probabilities = dict(record["ranked"])
        probabilities[UNLISTED_CLASS] = record.get("unlisted_mass") or 0.0
        truth = record["gold"] or UNLISTED_CLASS
        pairs += [(probabilities.get(c, 0.0), c == truth) for c in (*classes, UNLISTED_CLASS)]
    return pairs


def top1_pairs(records: Iterable[dict[str, Any]], in_scope_only: bool = False) -> list[tuple[float, bool]]:
    """(confidence of the leading call, was it right) per case; the leading call may be "not in catalog"."""
    pairs = []
    for record in records:
        if "error" in record or record.get("label_status") == "ambiguous":
            continue
        if in_scope_only and record["gold"] is None:
            continue
        unlisted = record.get("unlisted_mass")
        top = record["ranked"][0] if record["ranked"] else (None, 0.0)
        if unlisted is not None and unlisted >= top[1]:
            pairs.append((unlisted, record["gold"] is None))
        else:
            pairs.append((top[1], top[0] == record["gold"]))
    return pairs


def reliability(pairs: Sequence[tuple[float, bool]], edges: Sequence[float] = RELIABILITY_EDGES) -> list[dict]:
    bins = []
    for low, high in zip(edges[:-1], edges[1:]):
        members = [(p, y) for p, y in pairs if low <= p < high]
        n = len(members)
        observed = sum(y for _, y in members) / n if n else None
        ci = wilson_ci(sum(y for _, y in members), n)
        bins.append({
            "low": low, "high": min(high, 1.0), "n": n,
            "mean_predicted": sum(p for p, _ in members) / n if n else None,
            "observed": observed, "ci_low": ci[0], "ci_high": ci[1], "small_cell": n < SMALL_CELL,
        })
    return bins


def ece(pairs: Sequence[tuple[float, bool]], edges: Sequence[float] = RELIABILITY_EDGES) -> float | None:
    if not pairs:
        return None
    total = len(pairs)
    return sum(
        b["n"] / total * abs(b["mean_predicted"] - b["observed"]) for b in reliability(pairs, edges) if b["n"]
    )


def brier(pairs: Sequence[tuple[float, bool]], n_cases: int) -> float | None:
    """Multiclass Brier per case from all-class pairs (sum over classes, averaged over cases)."""
    return sum((p - y) ** 2 for p, y in pairs) / n_cases if n_cases else None


def bin_gap(pairs: Sequence[tuple[float, bool]], low: float, high: float) -> dict:
    members = [(p, y) for p, y in pairs if low <= p < high]
    n = len(members)
    if not n:
        return {"n": 0, "gap": None}
    predicted = sum(p for p, _ in members) / n
    observed = sum(y for _, y in members) / n
    ci = wilson_ci(sum(y for _, y in members), n)
    return {"n": n, "predicted": predicted, "observed": observed, "gap": predicted - observed,
            "ci_low": ci[0], "ci_high": ci[1], "small_cell": n < SMALL_CELL}


def paired_bootstrap(
    a: Sequence[Any], b: Sequence[Any], statistic: Callable[[Sequence[Any]], float],
    resamples: int = 2000, seed: int = 17,
) -> dict:
    """Paired case-level bootstrap of statistic(b) - statistic(a). ``a`` and ``b`` are aligned per case."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs aligned case lists")
    rng = random.Random(seed)
    n = len(a)
    observed = statistic(b) - statistic(a)
    deltas = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(statistic([b[i] for i in idx]) - statistic([a[i] for i in idx]))
    deltas.sort()
    return {"delta": observed, "ci_low": deltas[int(0.025 * resamples)], "ci_high": deltas[int(0.975 * resamples) - 1]}


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test on paired binary outcomes."""
    b10 = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if x and not y)
    b01 = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if y and not x)
    n = b10 + b01
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(b10, b01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only": b10, "b_only": b01, "p_value": min(1.0, 2 * tail)}
