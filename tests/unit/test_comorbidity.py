"""Joint comorbidity model and expected-loss policy (synthetic findings only)."""

from __future__ import annotations

from core import comorbidity
from core.expected_loss import bayes_risk, losses, treatment_threshold, value_tests
from core.models import CandidateTest, ClinicalFinding, LikelihoodRatioRange
from evidence.comorbidity_dag import MECHANISMS, all_edges, topological_order


def f(key: str, present: bool = True) -> ClinicalFinding:
    return ClinicalFinding(key=key, label=key, present=present)


CARDIOPULM = {"heart_failure": 0.3, "copd_exacerbation": 0.3, "pneumonia": 0.2, "pe": 0.1, "acs": 0.1}


def test_full_dag_is_acyclic():
    nodes = {e.parent for e in all_edges()} | {e.child for e in all_edges()}
    order = topological_order(nodes)
    assert len(order) == len(nodes)
    position = {n: i for i, n in enumerate(order)}
    assert all(position[e.parent] < position[e.child] for e in all_edges())


def test_marginals_are_probabilities_and_configurations_are_a_distribution():
    result = comorbidity.infer([f("dyspnea"), f("wheeze")], CARDIOPULM, "dyspnea")
    assert all(0.0 <= p <= 1.0 for p in result.marginals.values())
    assert sum(p for _, p in result.configurations) <= 1.0 + 1e-9
    assert set(result.mechanisms) <= set(MECHANISMS)


def test_both_conditions_can_be_likely_at_once():
    """COPD flare and HF together: the multinomial must split one unit of mass; the joint model need not."""
    findings = [f("copd_history"), f("wheeze"), f("prolonged_expiration"), f("crackles"), f("natriuretic_high"),
                f("cxr_pulmonary_edema"), f("dyspnea")]
    result = comorbidity.infer(findings, CARDIOPULM, "dyspnea")
    assert result.marginals["copd_exacerbation"] > 0.6
    assert result.marginals["heart_failure"] > 0.6
    top_set = result.configurations[0][0]
    assert {"copd_exacerbation", "heart_failure"} <= set(top_set)


def test_congestion_explains_crackles_away_from_pneumonia():
    crackles_only = comorbidity.infer([f("crackles")], CARDIOPULM, "dyspnea")
    with_congestion = comorbidity.infer([f("crackles"), f("natriuretic_high"), f("cxr_pulmonary_edema")],
                                        CARDIOPULM, "dyspnea")
    assert with_congestion.marginals["pneumonia"] < crackles_only.marginals["pneumonia"]
    shares = dict(with_congestion.explained_by["crackles"])
    assert shares["m_congestion"] > shares.get("pneumonia", 0.0)


def test_work_of_breathing_chain_raises_demand_ischemia():
    """COPD flare -> work of breathing -> demand ischemia: a troponin rise without ACS features."""
    base = comorbidity.infer([f("copd_history"), f("wheeze")], CARDIOPULM, "dyspnea")
    troponin = comorbidity.infer([f("copd_history"), f("wheeze"), f("increased_work_of_breathing"),
                                  f("troponin_positive")], CARDIOPULM, "dyspnea")
    assert "demand_ischemia" in troponin.diseases
    assert troponin.marginals["demand_ischemia"] > base.marginals["demand_ischemia"]


def test_absent_findings_lower_probability():
    present = comorbidity.infer([f("wheeze")], CARDIOPULM, "dyspnea")
    absent = comorbidity.infer([f("wheeze", False)], CARDIOPULM, "dyspnea")
    assert absent.marginals["copd_exacerbation"] < present.marginals["copd_exacerbation"]


def test_treatment_threshold_and_bayes_risk():
    miss, over = losses("pe")
    assert treatment_threshold("pe") == over / (over + miss)
    low = bayes_risk({"pe": 0.01}, ["pe"])
    high = bayes_risk({"pe": 0.5}, ["pe"])
    assert low.treat == [] and high.treat == ["pe"]
    assert low.total < high.total
    certain = bayes_risk({"pe": 1.0}, ["pe"])
    assert certain.total == 0.0


def _test(slug: str, price: float, lr_pos: float = 10.0, lr_neg: float = 0.1, radiation: float = 0.0) -> CandidateTest:
    return CandidateTest(slug=slug, name=slug, target_diagnoses=["heart_failure"],
                         diagnosis_lrs={"heart_failure": LikelihoodRatioRange(positive_lr=lr_pos, negative_lr=lr_neg)},
                         direct_cost=price, radiation=radiation)


def test_dearer_or_riskier_tests_have_lower_net_value():
    findings = [f("dyspnea"), f("crackles")]
    tests = [_test("cheap", 50), _test("dear", 2000), _test("irradiating", 50, radiation=1.0)]
    values, _, _ = value_tests(findings, CARDIOPULM, "dyspnea", tests)
    by = {v.slug: v for v in values}
    assert abs(by["cheap"].value - by["dear"].value) < 1e-9          # same information
    assert by["cheap"].net > by["dear"].net                          # cost raises the loss
    assert by["cheap"].net > by["irradiating"].net                   # harm raises the loss
    assert all(v.value >= -1e-9 for v in values)                     # information never hurts in expectation
