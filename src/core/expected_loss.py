"""Expected-loss (Bayes risk) test ordering and treatment decisions (Step 4, 2026-11-28).

The accuracy-gain VOI policy (sequential/policy.py) asks "which test most raises the chance my single top call is
right, per dollar?". This module asks the clinical question: "which test most lowers the expected HARM of what I
will do next, net of what the test costs and risks?". With the joint comorbidity model the decision is a SET of
treatments, not one label: treat COPD and HF together when both are likely enough.

Loss (harm units; dollars convert at ``dollars_per_harm_unit``):

    for each diagnosis d with posterior marginal p_d (from the joint model):
        treat     -> (1 - p_d) * over_d          (harm of treating when absent)
        not treat ->      p_d  * miss_d          (harm of missing it)
    Bayes risk  R(p) = sum_d min(p_d * miss_d, (1 - p_d) * over_d)
    treat d  <=>  p_d > t_d = over_d / (over_d + miss_d)           (Pauker-Kassirer treatment threshold)

    value of test T = R(p) - E_r[ R(p | r) ]                       (expected harm avoided by seeing the result)
    net value       = value - price_$ / dollars_per_harm_unit - harm(T)
    harm(T)         = sum of the test's risk fields (radiation, contrast nephrotoxicity, invasiveness, bleeding,
                      logistic burden) x per-unit harms

Order the test with the highest positive net value; stop when none is positive. A dearer or riskier test must
avoid more expected harm to be worth ordering: the loss grows with cost, as it should.

The predictive distribution of each result comes from the joint model's exact state posterior, so the value
accounts for comorbidity (a troponin is worth less when demand ischemia already explains it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from core import comorbidity

DATA = Path(__file__).resolve().parents[1] / "evidence" / "data" / "decision_losses.json"
DEFAULT_LOSS = {"miss": 20.0, "over": 3.0}

# Tests whose result is a specific finding in the joint model; others use their test-level LRs.
TEST_FINDINGS: dict[str, str] = {
    "hs_troponin": "troponin_positive",
    "bnp": "natriuretic_high",
    "cta_pe": "ct_pulmonary_embolism",
    "d_dimer": "d_dimer_above_cutoff",
    "lipase": "lipase_elevated",
    "ct_head": "neuroimaging_stroke",
    "cta_aorta": "ct_aortic_dissection",
    "ruq_ultrasound": "us_cholecystitis",
    "blood_gas": "hypercapnia",
}


@lru_cache(maxsize=1)
def config() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def losses(slug: str) -> tuple[float, float]:
    row = config()["losses"].get(slug, DEFAULT_LOSS)
    return float(row["miss"]), float(row["over"])


def treatment_threshold(slug: str) -> float:
    miss, over = losses(slug)
    return over / (over + miss)


@dataclass(frozen=True)
class RiskBreakdown:
    total: float
    per_disease: dict[str, float]     # harm units at stake for each diagnosis under the best decision
    treat: list[str]                  # diagnoses above their treatment threshold
    thresholds: dict[str, float]


def bayes_risk(marginals: dict[str, float], diseases: list[str]) -> RiskBreakdown:
    per, treat, thresholds = {}, [], {}
    for d in diseases:
        p = marginals[d]
        miss, over = losses(d)
        per[d] = min(p * miss, (1 - p) * over)
        thresholds[d] = over / (over + miss)
        if p > thresholds[d]:
            treat.append(d)
    return RiskBreakdown(sum(per.values()), per, sorted(treat, key=lambda d: -marginals[d]), thresholds)


def _risk_vector(post_states: np.ndarray, weights: np.ndarray, states: np.ndarray, index: dict, diseases: list[str]) -> float:
    joint = post_states * weights
    total = joint.sum()
    if total <= 0:
        return 0.0
    marg = {d: float(joint @ states[:, index[d]]) / total for d in diseases}
    return bayes_risk(marg, diseases).total


def test_harm_units(test) -> float:
    unit = config()["test_harm_units"]
    return sum(float(getattr(test, field, 0.0) or 0.0) * w for field, w in unit.items())


def positive_likelihood(test, states: np.ndarray, index: dict) -> np.ndarray | None:
    """P(result positive | state) for each joint state; None when the test touches no node in the model."""
    nodes = set(index)
    key = TEST_FINDINGS.get(test.slug)
    model = comorbidity.finding_model(key, nodes) if key else None
    if model is None:
        from evidence.catalog_expansion import TEST_LRS

        pairs = {d: (lr.positive_lr, lr.negative_lr) for d, lr in test.diagnosis_lrs.items()}
        for d, pair in TEST_LRS.get(test.slug, {}).items():  # new diagnoses; used here only, not by the main engine
            pairs.setdefault(d, pair)
        sens_spec = {}
        for d, (lr_pos, lr_neg) in pairs.items():
            if d in nodes:
                ss = comorbidity._sens_spec(lr_pos, lr_neg)
                if ss is not None:
                    sens_spec[d] = ss
        if not sens_spec:
            return None
        leak = float(np.clip(np.median([1 - s for _, s in sens_spec.values()]), *comorbidity.LEAK_BOUNDS))
        model = ({d: float(np.clip(1 - (1 - se) / (1 - leak), 0, comorbidity.ACTIVATION_CAP))
                  for d, (se, _) in sens_spec.items()}, leak)
    activations, leak = model
    off = np.full(len(states), 1 - leak)
    for parent, w in activations.items():
        off = off * np.where(states[:, index[parent]], 1 - w, 1.0)
    return 1 - off


@dataclass(frozen=True)
class TestValue:
    slug: str
    name: str
    price: float
    p_positive: float
    risk_now: float
    risk_if_positive: float
    risk_if_negative: float
    value: float          # expected harm avoided (harm units)
    cost_units: float     # price converted to harm units
    harm_units: float     # the test's own risks
    net: float


def value_tests(findings, candidates: dict[str, float], complaint: str | None, tests, *,
                dollars_per_unit: float | None = None, completed: set[str] = frozenset()) -> tuple[list[TestValue], comorbidity.JointResult, RiskBreakdown]:
    """Expected-loss value of each test, plus the joint result and the current risk breakdown."""
    from evidence.pricing import CLINICIAN_VISIT_COST

    per_unit = dollars_per_unit or float(config()["dollars_per_harm_unit"])
    cache: dict = {}
    joint = comorbidity.infer(findings, candidates, complaint, _cache=cache)
    states, post, index, diseases = cache["states"], cache["post"], cache["index"], cache["diseases"]
    now = bayes_risk(joint.marginals, diseases)
    values = []
    for test in tests:
        if test.slug in completed:
            continue
        pos = positive_likelihood(test, states, index)
        if pos is None:
            continue
        p_pos = float(post @ pos)
        r_pos = _risk_vector(post, pos, states, index, diseases)
        r_neg = _risk_vector(post, 1 - pos, states, index, diseases)
        value = now.total - (p_pos * r_pos + (1 - p_pos) * r_neg)
        cost_units = (test.direct_cost + CLINICIAN_VISIT_COST) / per_unit
        harm = test_harm_units(test)
        values.append(TestValue(test.slug, test.name, float(test.direct_cost), p_pos, now.total, r_pos, r_neg,
                                value, cost_units, harm, value - cost_units - harm))
    values.sort(key=lambda v: -v.net)
    return values, joint, now


def choose(findings, candidates, complaint, tests, *, dollars_per_unit: float | None = None,
           completed: set[str] = frozenset(), budget_left: float | None = None) -> tuple[str, float]:
    """(test slug or "commit", its net value in harm units)."""
    values, _, _ = value_tests(findings, candidates, complaint, tests, dollars_per_unit=dollars_per_unit,
                               completed=completed)
    affordable = [v for v in values if budget_left is None or v.price <= budget_left]
    if not affordable or affordable[0].net <= 0:
        return "commit", affordable[0].net if affordable else 0.0
    return affordable[0].slug, affordable[0].net
