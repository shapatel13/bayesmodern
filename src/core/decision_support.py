from __future__ import annotations

from collections.abc import Mapping

from core.action_catalog import default_action_catalog
from core.models import (
    ActionRecommendation,
    ActionTradeoff,
    CandidateAction,
    ClinicalDecisionContext,
    MechanismStateResult,
    TestRecommendation,
    TriageAssessment,
)
from core.ontology import PRIORIXOntology
from core.thresholds import ThresholdDecision


_TEST_TO_ACTION = {
    "bedside_echo": "comprehensive_bedside_echo",
    "plr_lvot_vti": "cautious_iv_fluids",
    "cta_pe": "ct_imaging_escalation",
    "repeat_hemoglobin": "anticoagulation_workup_escalation",
    "pt_inr": "anticoagulation_workup_escalation",
    "basic_metabolic_panel": "electrolyte_stabilization_review",
    "renal_bladder_ultrasound": "urinary_decompression_review",
}


def _mechanism_map(mechanism_result: MechanismStateResult) -> dict[str, float]:
    return {estimate.slug: estimate.posterior for estimate in mechanism_result.ranked}


def _top_diagnosis_probability(
    current_differential: Mapping[str, float],
    action: CandidateAction,
) -> float:
    return max((current_differential.get(slug, 0.0) for slug in action.target_diagnoses), default=0.0)


def _top_support_reasons(
    action: CandidateAction,
    mechanism_map: Mapping[str, float],
) -> list[str]:
    reasons: list[tuple[float, str]] = []
    for state_slug, weight in action.helps_states.items():
        posterior = mechanism_map.get(state_slug, 0.0)
        if posterior <= 0.2:
            continue
        reasons.append(
            (
                posterior * weight,
                f"it directly addresses {state_slug.replace('_', ' ')}",
            )
        )
    for state_slug, weight in action.info_states.items():
        posterior = mechanism_map.get(state_slug, 0.0)
        if posterior <= 0.2:
            continue
        reasons.append(
            (
                posterior * weight * 0.85,
                f"it clarifies whether {state_slug.replace('_', ' ')} is driving the picture",
            )
        )
    reasons.sort(key=lambda item: item[0], reverse=True)
    return [reason for _, reason in reasons[:2]]


def _top_harm_reasons(
    action: CandidateAction,
    mechanism_map: Mapping[str, float],
    context: ClinicalDecisionContext,
) -> list[str]:
    reasons: list[tuple[float, str]] = []
    for state_slug, weight in action.harms_states.items():
        posterior = mechanism_map.get(state_slug, 0.0)
        if posterior <= 0.2:
            continue
        reasons.append(
            (
                posterior * weight,
                f"it can worsen {state_slug.replace('_', ' ')}",
            )
        )
    if context.renal_impairment and action.slug == "ct_imaging_escalation":
        reasons.append((0.55, "kidney reserve is already reduced"))
    if context.hemodynamic_instability and action.slug == "gentle_diuresis":
        reasons.append((0.38, "blood pressure is already fragile"))
    reasons.sort(key=lambda item: item[0], reverse=True)
    return [reason for _, reason in reasons[:2]]


def _estimate_test_action_burden(recommendation: TestRecommendation) -> float:
    cost_pressure = min((recommendation.direct_cost + recommendation.downstream_cost) / 1500.0, 0.45)
    burden = 0.12 + (recommendation.total_burden_score * 0.45) + (recommendation.risk_penalty * 0.2) + cost_pressure
    return max(0.08, min(burden, 0.92))


def _derived_test_action(recommendation: TestRecommendation) -> CandidateAction | None:
    if recommendation.slug in _TEST_TO_ACTION:
        return None
    if recommendation.disposition in {"already_answered", "unnecessary"}:
        return None

    info_states = {
        state_slug: max(0.32, min(0.88, 0.28 + recommendation.mechanistic_information_gain))
        for state_slug in recommendation.target_states
    }
    target_diagnoses = list(dict.fromkeys(recommendation.discriminates_between))
    if not target_diagnoses and not info_states:
        return None

    urgency_modifier = 1.12 if recommendation.disposition == "worth_it_now" else 0.96
    return CandidateAction(
        slug=f"perform_{recommendation.slug}",
        name=f"Perform {recommendation.name}",
        kind="diagnostic_action",
        category="diagnostic_clarification",
        target_diagnoses=target_diagnoses,
        target_states=list(info_states),
        info_states=info_states,
        direct_cost=recommendation.direct_cost,
        burden=_estimate_test_action_burden(recommendation),
        urgency_modifier=urgency_modifier,
        bedside=recommendation.direct_cost <= 150 and recommendation.risk_penalty <= 0.2,
        note=(
            f"Derived from the current ranked test list. {recommendation.rationale}"
            if recommendation.rationale
            else "Derived from the current ranked test list."
        ),
        provenance_refs=["decision:derived_from_test_ranking"],
        source_type="evidence_registry",
    )


def _derived_context_actions(
    context: ClinicalDecisionContext,
    mechanism_map: Mapping[str, float],
) -> list[CandidateAction]:
    actions: list[CandidateAction] = []
    active_states = [state_slug for state_slug, posterior in mechanism_map.items() if posterior >= 0.2]

    if context.hemodynamic_instability or context.critical_values_present or len(active_states) >= 2:
        actions.append(
            CandidateAction(
                slug="repeat_focused_reassessment",
                name="Repeat focused reassessment and closer monitoring",
                kind="escalation_step",
                category="care_escalation",
                target_states=active_states[:4],
                info_states={
                    state_slug: max(0.28, min(0.72, posterior * 0.7))
                    for state_slug, posterior in mechanism_map.items()
                    if posterior >= 0.18
                },
                direct_cost=0.0,
                burden=0.12,
                urgency_modifier=1.22,
                escalation=context.hemodynamic_instability,
                bedside=True,
                note="Useful when the physiology is unstable or mixed and the main value is seeing how the patient responds to early steps.",
                provenance_refs=["decision:derived_context_action"],
                source_type="evidence_registry",
            )
        )

    has_creatinine_signal = any(
        finding.present and (
            "creatinine" in finding.key
            or "aki" in finding.key
            or "kidney" in finding.key
        )
        for finding in context.findings
    )
    medication_toxicity_posterior = mechanism_map.get("medication_toxicity_effect", 0.0)
    if context.renal_impairment or has_creatinine_signal or medication_toxicity_posterior >= 0.22:
        actions.append(
            CandidateAction(
                slug="medication_nephrotoxin_review",
                name="Medication and nephrotoxin review",
                kind="supportive_action",
                category="medication_safety",
                target_states=["medication_toxicity_effect", "low_effective_arterial_volume"],
                helps_states={
                    "medication_toxicity_effect": 0.8,
                    "low_effective_arterial_volume": 0.18,
                },
                direct_cost=0.0,
                burden=0.08,
                urgency_modifier=1.08,
                bedside=True,
                note="Broadly useful when kidney reserve is reduced or medication toxicity may be amplifying the current physiology.",
                provenance_refs=["decision:derived_context_action"],
                source_type="evidence_registry",
            )
        )

    return actions


def _runtime_action_catalog(
    next_best_tests: list[TestRecommendation],
    context: ClinicalDecisionContext,
    mechanism_map: Mapping[str, float],
) -> list[CandidateAction]:
    merged: dict[str, CandidateAction] = {
        action.slug: action
        for action in default_action_catalog()
    }
    for action in _derived_context_actions(context, mechanism_map):
        merged.setdefault(action.slug, action)
    for recommendation in next_best_tests:
        action = _derived_test_action(recommendation)
        if action is None:
            continue
        merged.setdefault(action.slug, action)
    return list(merged.values())


def build_runtime_action_catalog(
    context: ClinicalDecisionContext,
    mechanism_result: MechanismStateResult,
    next_best_tests: list[TestRecommendation],
) -> list[CandidateAction]:
    """Expose the dynamic action catalog so ontology tracing can mirror the same runtime action set."""

    return _runtime_action_catalog(next_best_tests, context, _mechanism_map(mechanism_result))


class DecisionSupportEngine:
    """Rank structured next actions without pretending to deliver autonomous treatment recommendations."""

    def __init__(self, ontology: PRIORIXOntology | None = None) -> None:
        self.ontology = ontology

    def rank(
        self,
        current_differential: Mapping[str, float],
        context: ClinicalDecisionContext,
        mechanism_result: MechanismStateResult,
        next_best_tests: list[TestRecommendation],
        triage: TriageAssessment,
        threshold_decision: ThresholdDecision,
    ) -> tuple[list[ActionRecommendation], list[ActionTradeoff]]:
        mechanism_map = _mechanism_map(mechanism_result)
        top_test_slug = next_best_tests[0].slug if next_best_tests else None
        recommendations: list[ActionRecommendation] = []
        action_catalog = _runtime_action_catalog(next_best_tests, context, mechanism_map)

        for action in action_catalog:
            benefit_signal = sum(
                mechanism_map.get(state_slug, 0.0) * weight
                for state_slug, weight in action.helps_states.items()
            )
            harm_signal = sum(
                mechanism_map.get(state_slug, 0.0) * weight
                for state_slug, weight in action.harms_states.items()
            )
            information_value = sum(
                mechanism_map.get(state_slug, 0.0) * weight
                for state_slug, weight in action.info_states.items()
            )
            disease_support = _top_diagnosis_probability(current_differential, action)

            score = (benefit_signal * 0.55) + (disease_support * 0.25) + (information_value * 0.3)
            if triage.urgency in {"urgent", "emergent"} and action.kind in {"supportive_action", "escalation_step"}:
                score += 0.12
            if context.hemodynamic_instability and action.kind == "escalation_step":
                score += 0.18
            if threshold_decision.action == "icu_consider" and action.slug == "icu_transfer_monitoring":
                score += 0.18
            if top_test_slug and _TEST_TO_ACTION.get(top_test_slug) == action.slug:
                score += 0.12
            if "decision:derived_from_test_ranking" in action.provenance_refs:
                information_value = max(information_value, (disease_support * 0.4) + 0.2)
                if top_test_slug and action.slug == f"perform_{top_test_slug}":
                    score += 0.24
                else:
                    score += 0.08
            if context.renal_impairment and action.slug == "ct_imaging_escalation":
                harm_signal += 0.32
            if context.hemodynamic_instability and action.slug == "cautious_iv_fluids":
                harm_signal += mechanism_map.get("venous_congestion", 0.0) * 0.22
            if context.hemodynamic_instability and action.slug == "gentle_diuresis":
                harm_signal += mechanism_map.get("low_effective_arterial_volume", 0.0) * 0.18
            if action.slug == "medication_nephrotoxin_review" and context.renal_impairment:
                score += 0.14
            if action.slug == "repeat_focused_reassessment" and (context.hemodynamic_instability or mechanism_result.mixed_physiology):
                score += 0.12
            if action.slug == "bronchodilator_trial" and not any(
                finding.present and "wheez" in (finding.note or "").lower() for finding in context.findings
            ):
                score *= 0.72

            normalized_score = max(0.0, min(score - (harm_signal * 0.5) - (action.burden * 0.18), 1.0))
            support_reasons = _top_support_reasons(action, mechanism_map)
            harm_reasons = _top_harm_reasons(action, mechanism_map, context)
            if not support_reasons and action.kind == "diagnostic_action" and action.target_diagnoses and disease_support >= 0.15:
                focus = ", ".join(action.target_diagnoses[:2]).replace("_", " ")
                support_reasons = [f"it clarifies the live diagnostic branch around {focus}"]

            if harm_signal >= max(0.38, benefit_signal + 0.12):
                disposition = "potentially_harmful"
            elif normalized_score >= 0.56 or (
                triage.urgency in {"urgent", "emergent"} and benefit_signal >= 0.45 and action.kind != "diagnostic_action"
            ):
                disposition = "do_now"
            elif normalized_score >= 0.38:
                disposition = "reasonable_next_step"
            elif normalized_score >= 0.22 or information_value >= 0.24:
                disposition = "consider_if_condition_worsens"
            else:
                disposition = "low_value_right_now"
            if (
                "decision:derived_from_test_ranking" in action.provenance_refs
                and top_test_slug
                and action.slug == f"perform_{top_test_slug}"
                and disease_support >= 0.25
                and disposition in {"consider_if_condition_worsens", "low_value_right_now"}
            ):
                disposition = "reasonable_next_step"

            rationale_bits: list[str] = []
            if support_reasons:
                rationale_bits.append(f"Favored because {support_reasons[0]}")
            if harm_reasons:
                rationale_bits.append(f"Main caution: {harm_reasons[0]}")
            if action.kind == "diagnostic_action" and information_value >= 0.24:
                rationale_bits.append("This action is valuable mainly as clarification rather than immediate treatment.")
            if not rationale_bits:
                rationale_bits.append(action.note or "No dominant supportive or harmful signal stands out.")

            recommendations.append(
                ActionRecommendation(
                    slug=action.slug,
                    name=action.name,
                    kind=action.kind,
                    category=action.category,
                    disposition=disposition,
                    score=normalized_score,
                    expected_benefit=round(benefit_signal + disease_support, 3),
                    expected_harm=round(harm_signal, 3),
                    information_value=round(information_value, 3),
                    burden=action.burden,
                    target_diagnoses=action.target_diagnoses,
                    target_states=sorted(set(action.target_states) | set(action.helps_states) | set(action.info_states)),
                    favored_because=support_reasons,
                    disfavored_because=harm_reasons,
                    rationale=" ".join(rationale_bits),
                    provenance_badges=[f"source:{action.source_type.replace('_', '-')}", *action.provenance_refs],
                )
            )

        order = {
            "do_now": 0,
            "reasonable_next_step": 1,
            "consider_if_condition_worsens": 2,
            "low_value_right_now": 3,
            "potentially_harmful": 4,
        }
        recommendations.sort(key=lambda item: (order[item.disposition], -item.score))
        selected = recommendations[:6]
        if not any(item.disposition == "potentially_harmful" for item in selected):
            harmful_candidate = next(
                (item for item in recommendations if item.disposition == "potentially_harmful"),
                None,
            )
            if harmful_candidate is not None:
                selected = [*selected[:5], harmful_candidate]

        tradeoffs = [
            ActionTradeoff(
                slug=recommendation.slug,
                name=recommendation.name,
                role=recommendation.kind.replace("_", " "),
                benefit_summary=recommendation.favored_because[0] if recommendation.favored_because else "No dominant benefit signal.",
                harm_summary=recommendation.disfavored_because[0] if recommendation.disfavored_because else "No dominant harm signal.",
            )
            for recommendation in selected[:4]
        ]
        return selected, tradeoffs
