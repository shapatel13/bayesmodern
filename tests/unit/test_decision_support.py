from __future__ import annotations

from core.decision_support import DecisionSupportEngine
from core.models import (
    ClinicalDecisionContext,
    ClinicalFinding,
    MechanismStateEstimate,
    MechanismStateResult,
    TestRecommendation as RecommendationModel,
    TriageAssessment,
)
from core.ontology import build_priorix_ontology
from core.thresholds import ThresholdDecision


def _context() -> ClinicalDecisionContext:
    return ClinicalDecisionContext(
        case_id="decision-demo",
        findings=[
            ClinicalFinding(key="elevated_jvp", label="Elevated JVP", present=True),
            ClinicalFinding(key="crackles", label="Crackles", present=True),
            ClinicalFinding(key="hemodynamic_instability", label="Hemodynamic instability", present=True),
        ],
        renal_impairment=True,
        hemodynamic_instability=True,
    )


def _mechanisms() -> MechanismStateResult:
    return MechanismStateResult(
        ranked=[
            MechanismStateEstimate(
                slug="venous_congestion",
                name="Venous Congestion",
                category="cardiorenal",
                prior=0.2,
                posterior=0.88,
                interval_low=0.82,
                interval_high=0.93,
                evidence_for=[],
                evidence_against=[],
                confidence_state="confident",
            ),
            MechanismStateEstimate(
                slug="fluid_intolerance",
                name="Fluid Intolerance",
                category="hemodynamics",
                prior=0.2,
                posterior=0.74,
                interval_low=0.68,
                interval_high=0.8,
                evidence_for=[],
                evidence_against=[],
                confidence_state="moderately_uncertain",
            ),
            MechanismStateEstimate(
                slug="low_effective_arterial_volume",
                name="Low Effective Arterial Volume",
                category="hemodynamics",
                prior=0.2,
                posterior=0.32,
                interval_low=0.24,
                interval_high=0.4,
                evidence_for=[],
                evidence_against=[],
                confidence_state="moderately_uncertain",
            ),
        ],
        active_states=["venous_congestion", "fluid_intolerance"],
        mixed_physiology=True,
        summary="Congestion-heavy mixed physiology.",
    )


def test_decision_support_favors_diuresis_and_flags_fluids_as_risky() -> None:
    engine = DecisionSupportEngine(build_priorix_ontology())
    recommendations, tradeoffs = engine.rank(
        current_differential={"heart_failure": 0.52, "pe": 0.22, "pneumonia": 0.16},
        context=_context(),
        mechanism_result=_mechanisms(),
        next_best_tests=[
            RecommendationModel(
                slug="bedside_echo",
                name="Bedside echocardiography",
                score=0.4,
                expected_information_gain=0.2,
                expected_posterior_movement=0.2,
                mechanistic_information_gain=0.2,
                expected_value_of_information=0.2,
                stewardship_score=0.2,
                total_burden_score=0.4,
                value_per_burden=0.5,
                cost_fit="high_value_low_burden",
                cost_summary="demo",
                disposition="worth_it_now",
                discriminates_between=["heart_failure", "pe"],
                rationale="demo",
                lr_plus=2.0,
                lr_minus=0.5,
            )
        ],
        triage=TriageAssessment(
            urgency="emergent",
            reasons=["shock"],
            admit_threshold_crossed=True,
            icu_threshold_crossed=True,
        ),
        threshold_decision=ThresholdDecision(
            action="icu_consider",
            clinician_language="demo",
            plain_language="demo",
        ),
    )

    recommendation_map = {recommendation.slug: recommendation for recommendation in recommendations}
    assert recommendation_map["gentle_diuresis"].disposition in {"do_now", "reasonable_next_step"}
    assert recommendation_map["cautious_iv_fluids"].disposition in {"low_value_right_now", "potentially_harmful"}
    assert any(tradeoff.slug == "gentle_diuresis" for tradeoff in tradeoffs)


def test_decision_support_derives_action_for_unmapped_high_value_test() -> None:
    engine = DecisionSupportEngine(build_priorix_ontology())
    recommendations, _ = engine.rank(
        current_differential={"bacterial_meningitis": 0.58},
        context=ClinicalDecisionContext(
            case_id="decision-demo-2",
            findings=[
                ClinicalFinding(key="fever", label="Fever", present=True),
                ClinicalFinding(key="neck_stiffness", label="Neck stiffness", present=True),
            ],
            critical_values_present=True,
        ),
        mechanism_result=MechanismStateResult(
            ranked=[
                MechanismStateEstimate(
                    slug="distributive_physiology",
                    name="Distributive Physiology",
                    category="infectious",
                    prior=0.2,
                    posterior=0.62,
                    interval_low=0.52,
                    interval_high=0.72,
                    evidence_for=[],
                    evidence_against=[],
                    confidence_state="moderately_uncertain",
                )
            ],
            active_states=["distributive_physiology"],
            mixed_physiology=False,
            summary="Infectious physiology remains active.",
        ),
        next_best_tests=[
            RecommendationModel(
                slug="lumbar_puncture",
                name="Lumbar puncture",
                score=0.74,
                expected_information_gain=0.48,
                expected_posterior_movement=0.32,
                mechanistic_information_gain=0.18,
                expected_value_of_information=0.46,
                stewardship_score=0.12,
                total_burden_score=0.34,
                value_per_burden=1.35,
                cost_fit="reasonable_step_up",
                cost_summary="High-yield despite moderate burden.",
                disposition="worth_it_now",
                discriminates_between=["bacterial_meningitis"],
                rationale="Best next diagnostic clarifier for suspected meningitis.",
                lr_plus=4.2,
                lr_minus=0.2,
                direct_cost=280,
                downstream_cost=120,
            )
        ],
        triage=TriageAssessment(
            urgency="urgent",
            reasons=["possible CNS infection"],
            admit_threshold_crossed=True,
            icu_threshold_crossed=False,
        ),
        threshold_decision=ThresholdDecision(
            action="test",
            clinician_language="demo",
            plain_language="demo",
        ),
    )

    recommendation_map = {recommendation.slug: recommendation for recommendation in recommendations}
    assert "perform_lumbar_puncture" in recommendation_map
    assert recommendation_map["perform_lumbar_puncture"].disposition in {"do_now", "reasonable_next_step"}
    assert any(
        "clarification" in reason.lower() or "clarifies" in reason.lower()
        for reason in recommendation_map["perform_lumbar_puncture"].favored_because
    )
