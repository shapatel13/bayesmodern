"""Value-of-information test-ordering policy for cost-aware sequential diagnosis (T7).

The benchmark scores top-1 accuracy, so a test's value is the expected gain in the top posterior (the expected
drop in Bayes error), not entropy reduction:

    accuracy_gain(post, lik) = E_r[ max_d P(d | e, r) ] - max_d P(d | e)
                             = sum_r max_d post[d] * P(r | d)  -  max_d post[d]

Net value = accuracy_gain - lam * cost, where cost = test price + one clinician round ($300, SDBench convention)
and lam is accuracy traded per dollar (sweeping lam traces the cost curve). Two-step lookahead over the top-k tests
by one-step value captures tests whose value is mostly that they let you skip another (D-dimer before CTPA).

Likelihoods. Catalog LRs are disease-versus-rest, so P(r | d) = LR_d(r) * q_r is an approximation, with
q_r = P(r | other) a per-test reference rate. Absent a sourced rate, q is derived from the catalog itself: for a
binary test, LR+ q + LR- (1 - q) = 1 gives q_d = (1 - LR-) / (LR+ - LR-) per target diagnosis; the median over
targets is used (provenance: ``derived_from_catalog_lrs``). Every disease's sum_r P(r | d) is checked against 1
(tolerance 0.05), renormalized, and reported as a violation.

The posterior after each *real* result comes from the engine (DifferentialEngine with the unlisted class); these
likelihoods are used only to value hypothetical results.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from evidence.pricing import CLINICIAN_VISIT_COST

OTHER = "__other__"
SUM_TOLERANCE = 0.05
Q_BOUNDS = (0.02, 0.98)


@dataclass(frozen=True)
class TestModel:
    slug: str
    cost: float                                   # price + one clinician round
    lik: dict[str, dict[str, float]]              # result -> {class: P(result | class)}
    reference_rate: float                         # q = P(positive | other)
    violations: tuple[str, ...] = field(default=())


def reference_rate(diagnosis_lrs: Mapping[str, object]) -> float:
    rates = []
    for lr in diagnosis_lrs.values():
        pos, neg = lr.positive_lr, lr.negative_lr
        if pos > neg:
            rates.append((1.0 - neg) / (pos - neg))
    if not rates:
        return 0.5
    rates.sort()
    q = rates[len(rates) // 2]
    return min(max(q, Q_BOUNDS[0]), Q_BOUNDS[1])


# Tests whose results the engine applies through catalog findings: value them with those same LR rows, so the
# policy's expected update matches the update the engine will actually make. Two mutually exclusive outcomes each.
RESULT_OUTCOMES: dict[str, tuple[tuple[str, dict[str, bool]], tuple[str, dict[str, bool]]]] = {
    "cta_pe": (("positive", {"ct_pulmonary_embolism": True}), ("negative", {"ct_pulmonary_embolism": False})),
    "d_dimer": (("above_cutoff", {"d_dimer_above_cutoff": True}), ("below_cutoff", {"d_dimer_below_cutoff": True})),
    "bnp": (("ntprobnp_300_plus", {"ntprobnp_300_or_more": True}), ("ntprobnp_below_300", {"ntprobnp_below_300": True})),
    "hs_troponin": (("positive", {"troponin_positive": True}), ("negative", {"troponin_positive": False})),
}


def _outcome_lr(diagnosis: str, outcome: dict[str, bool]) -> float:
    from evidence.lr_catalog import LR_CATALOG

    lr = 1.0
    for row in LR_CATALOG.get(diagnosis, []):
        if row.finding_key in outcome:
            lr *= row.lr.positive_lr if outcome[row.finding_key] else row.lr.negative_lr
    return lr


def _build_from_result_findings(test, classes: Sequence[str], price: float) -> TestModel:
    (first_name, first), (second_name, second) = RESULT_OUTCOMES[test.slug]
    per_class = {cls: (_outcome_lr(cls, first), _outcome_lr(cls, second)) for cls in classes}
    rates = sorted((1.0 - b) / (a - b) for a, b in per_class.values() if abs(a - b) > 1e-9)
    q = min(max(rates[len(rates) // 2], Q_BOUNDS[0]), Q_BOUNDS[1]) if rates else 0.5
    lik: dict[str, dict[str, float]] = {first_name: {}, second_name: {}}
    violations = []
    for cls in (*classes, OTHER):
        a, b = per_class.get(cls, (1.0, 1.0))
        p_first, p_second = a * q, b * (1.0 - q)
        total = p_first + p_second
        if abs(total - 1.0) > SUM_TOLERANCE:
            violations.append(f"{test.slug}:{cls}:{total:.3f}")
        lik[first_name][cls], lik[second_name][cls] = p_first / total, p_second / total
    return TestModel(test.slug, price + CLINICIAN_VISIT_COST, lik, q, tuple(violations))


def build_test_model(test, classes: Sequence[str], price: float) -> TestModel:
    """``test`` is a CandidateTest (slug, diagnosis_lrs). ``classes`` are the named diagnoses in the posterior."""
    if test.slug in RESULT_OUTCOMES:
        return _build_from_result_findings(test, classes, price)
    q = reference_rate(test.diagnosis_lrs)
    lik: dict[str, dict[str, float]] = {"positive": {}, "negative": {}}
    violations = []
    for cls in (*classes, OTHER):
        lr = test.diagnosis_lrs.get(cls) if cls != OTHER else None
        pos_lr, neg_lr = (lr.positive_lr, lr.negative_lr) if lr is not None else (1.0, 1.0)
        p_pos, p_neg = pos_lr * q, neg_lr * (1.0 - q)
        total = p_pos + p_neg
        if abs(total - 1.0) > SUM_TOLERANCE:
            violations.append(f"{test.slug}:{cls}:{total:.3f}")
        lik["positive"][cls] = p_pos / total
        lik["negative"][cls] = p_neg / total
    return TestModel(test.slug, price + CLINICIAN_VISIT_COST, lik, q, tuple(violations))


def top(post: Mapping[str, float]) -> float:
    return max(post.values()) if post else 0.0


def result_probability(post: Mapping[str, float], lik_r: Mapping[str, float]) -> float:
    return sum(p * lik_r.get(d, lik_r.get(OTHER, 1.0)) for d, p in post.items())


def posterior_after(post: Mapping[str, float], lik_r: Mapping[str, float]) -> dict[str, float]:
    joint = {d: p * lik_r.get(d, lik_r.get(OTHER, 1.0)) for d, p in post.items()}
    total = sum(joint.values())
    return {d: v / total for d, v in joint.items()} if total > 0 else dict(post)


def accuracy_gain(post: Mapping[str, float], lik: Mapping[str, Mapping[str, float]]) -> float:
    return sum(max(p * lik_r.get(d, lik_r.get(OTHER, 1.0)) for d, p in post.items()) for lik_r in lik.values()) - top(post)


def entropy(post: Mapping[str, float]) -> float:
    return -sum(p * math.log(p) for p in post.values() if p > 0)


def expected_entropy_reduction(post: Mapping[str, float], lik: Mapping[str, Mapping[str, float]]) -> float:
    expected = sum(result_probability(post, r) * entropy(posterior_after(post, r)) for r in lik.values())
    return entropy(post) - expected


def _value_one(post, model: TestModel, lam: float) -> float:
    return accuracy_gain(post, model.lik) - lam * model.cost


def _best_followup_utility(post, models: Sequence[TestModel], lam: float) -> float:
    """U1(post): commit now, or take the best single further test."""
    best = top(post)
    for model in models:
        best = max(best, sum(result_probability(post, r) * top(posterior_after(post, r)) for r in model.lik.values())
                   - lam * model.cost)
    return best


def _value_two(post, model: TestModel, others: Sequence[TestModel], lam: float) -> float:
    rest = [m for m in others if m.slug != model.slug]
    expected = sum(result_probability(post, r) * _best_followup_utility(posterior_after(post, r), rest, lam)
                   for r in model.lik.values())
    return expected - lam * model.cost - top(post)


def choose(post: Mapping[str, float], models: Sequence[TestModel], lam: float, *, lookahead: int = 2,
           top_k: int = 5, budget_left: float | None = None) -> tuple[str, float]:
    """Return (test slug or "commit", its net value). Ties break by lower cost, then slug."""
    affordable = [m for m in models if budget_left is None or m.cost <= budget_left]
    if not affordable:
        return "commit", 0.0
    one = sorted(((_value_one(post, m, lam), -m.cost, m.slug, m) for m in affordable), key=lambda x: (-x[0], -x[1], x[2]))
    if lookahead >= 2:
        shortlist = [item[3] for item in one[:top_k]]
        scored = sorted(((_value_two(post, m, affordable, lam), m.cost, m.slug) for m in shortlist),
                        key=lambda x: (-x[0], x[1], x[2]))
        value, _, slug = scored[0]
    else:
        value, _, slug, _ = one[0]
    return (slug, value) if value > 1e-12 else ("commit", value)
