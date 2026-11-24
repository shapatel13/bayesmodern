from __future__ import annotations

from dataclasses import dataclass

from core.bayes import bayes_update, shannon_entropy
from core.models import CandidateTest, ClinicalDecisionContext, MechanismStateResult, TestRecommendation
from core.policy import ReasoningPolicy, get_reasoning_policy
from core.risk import compute_test_risk_penalty
from core.thresholds import DecisionThresholds


@dataclass
class _TestScoreSnapshot:
    test: CandidateTest
    info_gain: float
    entropy_gain: float
    threshold_gain: float
    mechanistic_info_gain: float
    discrimination_gain: float
    evidence_value: float
    stewardship_score: float
    score: float
    average_lr_plus: float
    average_lr_minus: float
    target_diagnosis_posterior: float
    risk_penalty_total: float
    risk_penalty_reasons: list[str]
    economic_burden: float
    total_burden: float
    high_urgency_override: bool
    expected_posterior_movement: float
    dominated_by: str | None = None


def _contextual_test_multiplier(test: CandidateTest, context: ClinicalDecisionContext) -> float:
    present_keys = {finding.key for finding in context.findings if finding.present}
    medications = {item.strip().lower() for item in context.medications}
    acs_supportive_context = bool(
        present_keys & {"pressure_chest_pain", "pain_radiation", "diaphoresis", "troponin_positive", "ecg_ischemia"}
    )
    high_acuity_context = context.hemodynamic_instability or context.critical_values_present
    mechanism_clarifier = test.slug in {"bedside_echo", "plr_lvot_vti"} or len(test.target_states) >= 3
    bleeding_supportive_context = bool(
        present_keys & {"anticoagulated", "active_gi_bleeding", "melena", "symptomatic_anemia"}
    ) or bool(
        {event.strip().lower() for event in context.adverse_events} & {"gi bleed", "melena", "symptomatic anemia"}
    ) or bool(
        medications & {"warfarin", "heparin", "apixaban", "rivaroxaban", "dabigatran", "enoxaparin"}
    )
    neuro_specific_findings = present_keys & {
        "temporal_lobe_mri_pattern",
        "hsv_pcr_negative_timed",
        "repeat_hsv_pcr_negative_dependent",
        "no_csf_pleocytosis",
        "eeg_without_classic_temporal_features",
        "neck_stiffness",
        "photophobia",
        "seizure",
        "focal_neurologic_finding",
    }
    # Altered mental status alone is non-specific (shock, uremia, hyponatremia, hypoxemia all cause it);
    # it signals CNS infection only alongside fever or a neuro-specific finding.
    neuroinfectious_context = bool(neuro_specific_findings) or (
        "altered_mental_status" in present_keys and "fever" in present_keys
    )
    renal_urinary_context = bool(
        present_keys
        & {
            "dysuria",
            "flank_pain",
            "pyuria",
            "nitrite_positive",
            "suprapubic_fullness",
            "anuria",
            "oliguria",
            "creatinine_elevated",
        }
    )
    metabolic_context = bool(
        present_keys
        & {
            "hyponatremia",
            "hyperkalemia",
            "metabolic_acidosis_signal",
            "hypoosmolar_state",
            "hyperosmolar_state",
            "altered_mental_status",
        }
    )
    neuroinfectious_targets = {
        diagnosis
        for diagnosis in test.target_diagnoses
        if any(token in diagnosis for token in ("meningitis", "encephalitis"))
    }
    if neuroinfectious_context:
        if test.slug in {"csf_autoimmune_panel", "lumbar_puncture"} or neuroinfectious_targets:
            if test.slug == "lumbar_puncture":
                return 4.25
            if present_keys & {"hsv_pcr_negative_timed", "repeat_hsv_pcr_negative_dependent"}:
                return 4.4
            return 3.1
        if test.slug == "repeat_creatinine":
            return 1.8
        if test.slug == "repeat_hsv_pcr_csf":
            return 1.25
        if not (context.hemodynamic_instability or context.critical_values_present):
            if test.slug in {"bedside_echo", "cta_pe", "cxr", "d_dimer", "ecg", "hs_troponin", "pt_inr", "plr_lvot_vti", "repeat_hemoglobin", "bnp"}:
                return 0.03
            return 0.05
        if set(test.target_diagnoses) & {"pe", "pneumonia", "heart_failure", "acs", "upper_gi_bleed"}:
            return 0.2 if not mechanism_clarifier else 0.3
    if renal_urinary_context:
        if test.slug in {"urinalysis", "renal_bladder_ultrasound", "repeat_creatinine", "basic_metabolic_panel"}:
            if test.slug == "renal_bladder_ultrasound" and present_keys & {"suprapubic_fullness", "anuria"}:
                return 3.4
            if test.slug == "urinalysis" and present_keys & {"dysuria", "flank_pain", "pyuria", "nitrite_positive"}:
                return 2.9
            return 1.8
        # Instability alone is not evidence of urinary infection (hemorrhagic or cardiogenic shock
        # also trips the renal context via oliguria / rising creatinine); require an infection signal.
        if test.slug in {"blood_cultures"} and present_keys & {
            "fever", "leukocytosis", "pyuria", "nitrite_positive", "dysuria", "flank_pain"
        }:
            return 1.75
    if metabolic_context:
        if test.slug in {"basic_metabolic_panel", "repeat_creatinine"}:
            return 2.4
        if test.slug == "lumbar_puncture" and not neuroinfectious_context:
            return 0.25
        if not (context.hemodynamic_instability or context.critical_values_present) and test.slug in {"cta_pe", "d_dimer", "bedside_echo"}:
            return 0.35 if mechanism_clarifier else 0.18
    if test.slug == "repeat_creatinine" and not (
        "acyclovir" in medications or "acyclovir_associated_aki" in present_keys
    ):
        return 0.45
    if "acs" in test.target_diagnoses:
        if bleeding_supportive_context and not acs_supportive_context:
            return 0.85 if mechanism_clarifier else 0.35
        if acs_supportive_context:
            return 1.35
        return 0.82 if high_acuity_context else 0.7
    if "upper_gi_bleed" in test.target_diagnoses:
        return 1.45 if bleeding_supportive_context else 0.8
    if acs_supportive_context and not bleeding_supportive_context and set(test.target_diagnoses) & {"pe", "pneumonia"}:
        return 0.45
    if bleeding_supportive_context and set(test.target_diagnoses) & {"pe", "pneumonia", "heart_failure", "acs"}:
        return 0.9 if mechanism_clarifier else 0.45
    return 1.0


def _expected_posterior_movement(current_probability: float, lr_plus: float, lr_minus: float) -> float:
    positive_shift = abs(bayes_update(current_probability, lr_plus) - current_probability)
    negative_shift = abs(bayes_update(current_probability, lr_minus) - current_probability)
    return (positive_shift + negative_shift) / 2.0


def _entropy_gain(current_probability: float, lr_plus: float, lr_minus: float) -> float:
    current_entropy = shannon_entropy({"target": current_probability, "other": max(1.0 - current_probability, 1e-6)})
    positive_entropy = shannon_entropy(
        {
            "target": bayes_update(current_probability, lr_plus),
            "other": max(1.0 - bayes_update(current_probability, lr_plus), 1e-6),
        }
    )
    negative_entropy = shannon_entropy(
        {
            "target": bayes_update(current_probability, lr_minus),
            "other": max(1.0 - bayes_update(current_probability, lr_minus), 1e-6),
        }
    )
    return max(0.0, current_entropy - ((positive_entropy + negative_entropy) / 2.0))


def _threshold_crossing_gain(
    current_probability: float,
    lr_plus: float,
    lr_minus: float,
    thresholds: DecisionThresholds | None,
) -> float:
    if thresholds is None:
        return 0.0
    positive_probability = bayes_update(current_probability, lr_plus)
    negative_probability = bayes_update(current_probability, lr_minus)
    thresholds_to_check = (
        thresholds.test_threshold,
        thresholds.admit_threshold,
        thresholds.treatment_threshold,
        thresholds.icu_threshold,
    )
    gain = 0.0
    for threshold in thresholds_to_check:
        current_side = current_probability >= threshold
        if (positive_probability >= threshold) != current_side:
            gain += 0.5
        if (negative_probability >= threshold) != current_side:
            gain += 0.5
    return gain


def _discrimination_gain(current_differential: dict[str, float], test: CandidateTest) -> float:
    if len(test.target_diagnoses) < 2:
        return 0.0
    ranked_targets = sorted(
        ((diagnosis, current_differential.get(diagnosis, 0.0)) for diagnosis in test.target_diagnoses),
        key=lambda item: item[1],
        reverse=True,
    )
    top_targets = ranked_targets[:2]
    if len(top_targets) < 2:
        return 0.0
    first_lr = test.diagnosis_lrs.get(top_targets[0][0])
    second_lr = test.diagnosis_lrs.get(top_targets[1][0])
    if first_lr is None or second_lr is None:
        return 0.0
    return abs(first_lr.positive_lr - second_lr.positive_lr) + abs(first_lr.negative_lr - second_lr.negative_lr)


def _economic_burden_penalty(test: CandidateTest) -> float:
    direct_component = test.direct_cost / 550.0
    downstream_component = test.downstream_cost / 700.0
    bedside_discount = 0.85 if test.bedside else 1.0
    return (direct_component + downstream_component) * bedside_discount


def _is_high_burden_test(test: CandidateTest) -> bool:
    return bool(
        test.direct_cost >= 500
        or test.downstream_cost >= 250
        or test.invasiveness >= 0.4
        or test.radiation >= 0.4
        or test.logistic_burden >= 0.35
        or test.nephrotoxicity >= 0.25
    )


def _cost_conscious_step_up_multiplier(
    test: CandidateTest,
    context: ClinicalDecisionContext,
    *,
    target_diagnosis_posterior: float,
    threshold_gain: float,
    evidence_value: float,
) -> float:
    if not _is_high_burden_test(test):
        if test.bedside and test.direct_cost <= 100 and evidence_value >= 0.05:
            return 1.08
        if test.direct_cost <= 50 and evidence_value >= 0.04:
            return 1.04
        return 1.0

    if (
        (context.hemodynamic_instability or context.critical_values_present)
        and test.actionability >= 0.9
        and (target_diagnosis_posterior >= 0.18 or threshold_gain >= 0.12)
    ):
        return 1.0
    if target_diagnosis_posterior >= 0.3 and threshold_gain >= 0.1:
        return 1.0
    if evidence_value < 0.18 and threshold_gain < 0.12:
        return 0.68
    return 0.82


CANT_MISS_URGENCY = 0.9
CANT_MISS_POSTERIOR = 0.18
CANT_MISS_ESTABLISHED = 0.9  # above this the diagnosis is established; the decisive test no longer needs protecting


def _cant_miss_cost_exemptions(
    current_differential: dict[str, float],
    candidates: list[CandidateTest],
    context: ClinicalDecisionContext,
    urgency_weights: dict[str, float],
    thresholds: DecisionThresholds | None = None,
) -> set[str]:
    """Slugs of the most discriminating available high-burden test for each can't-miss diagnosis in the testing band.

    Cheap tests are never suppressed by price, so they need no exemption; above the treatment threshold the
    diagnostic question is answered and the exemption no longer applies.
    """
    exempt: set[str] = set()
    # Not the treatment threshold: for can't-miss diagnoses the decisive test changes management even after
    # treatment has started (e.g. CSF results in suspected bacterial meningitis), so protection lasts until the
    # diagnosis is essentially established.
    upper = CANT_MISS_ESTABLISHED
    available = [
        t for t in candidates
        if not t.already_done and t.slug not in context.completed_tests and _is_high_burden_test(t)
    ]
    for diagnosis, posterior in current_differential.items():
        if urgency_weights.get(diagnosis, 0.0) < CANT_MISS_URGENCY:
            continue
        if not CANT_MISS_POSTERIOR <= posterior < upper:
            continue
        best, best_power = None, 1.0
        for test in available:
            lr = test.diagnosis_lrs.get(diagnosis)
            if lr is None:
                continue
            power = max(lr.positive_lr, 1.0 / max(lr.negative_lr, 1e-6))
            if power > best_power:
                best, best_power = test.slug, power
        if best is not None:
            exempt.add(best)
    return exempt


# Estimated for can't-miss diagnoses in general. Anchor (verified): average CTPA testing threshold 1.4% for suspected
# PE (Lessler et al., Ann Emerg Med 2010, PMID 20061065); set lower because missed meningitis/HSV are worse.
CANT_MISS_TEST_THRESHOLD = 0.01


def _cant_miss_rule_out_tests(
    current_differential: dict[str, float],
    candidates: list[CandidateTest],
    context: ClinicalDecisionContext,
    urgency_weights: dict[str, float],
    floor: float | None,
) -> dict[str, float]:
    """Rule-out band (open-world mode): for each can't-miss diagnosis with floor <= p < CANT_MISS_POSTERIOR,
    the most sensitive available test (largest 1/LR-) -> priority p x urgency.

    At low pretest probability the job is to rule out, which is what a sensitive test does (e.g. D-dimer for PE);
    once the disease is plausible (>= CANT_MISS_POSTERIOR) the most discriminating test takes over via
    _cant_miss_cost_exemptions. ``floor`` None disables the band (closed-world legacy behaviour).
    """
    if floor is None:
        return {}
    available = [t for t in candidates if not t.already_done and t.slug not in context.completed_tests]
    chosen: dict[str, float] = {}
    for diagnosis, posterior in current_differential.items():
        urgency = urgency_weights.get(diagnosis, 0.0)
        if urgency < CANT_MISS_URGENCY or not floor <= posterior < CANT_MISS_POSTERIOR:
            continue
        best, best_key = None, None
        for test in available:
            lr = test.diagnosis_lrs.get(diagnosis)
            if lr is None or lr.negative_lr >= 1.0:
                continue
            key = (1.0 / max(lr.negative_lr, 1e-6), -test.direct_cost, test.slug)
            if best_key is None or key > best_key:
                best, best_key = test.slug, key
        if best is not None:
            chosen[best] = max(chosen.get(best, 0.0), posterior * urgency)
    return chosen


def _shares_clinical_targets(left: CandidateTest, right: CandidateTest) -> bool:
    return bool(
        set(left.target_diagnoses) & set(right.target_diagnoses)
        or set(left.target_states) & set(right.target_states)
    )


def _find_dominating_option(
    candidate: _TestScoreSnapshot,
    peers: list[_TestScoreSnapshot],
) -> _TestScoreSnapshot | None:
    dominating_options = [
        other
        for other in peers
        if other.test.slug != candidate.test.slug
        and _shares_clinical_targets(candidate.test, other.test)
        and other.evidence_value >= candidate.evidence_value * 0.75
        and other.score >= candidate.score * 0.85
        and other.total_burden <= candidate.total_burden * 0.6
        and other.test.direct_cost <= max(candidate.test.direct_cost * 0.6, 25.0)
    ]
    if not dominating_options:
        return None
    return sorted(dominating_options, key=lambda item: (item.total_burden, -item.score))[0]


def _cost_fit_and_summary(
    snapshot: _TestScoreSnapshot,
    context: ClinicalDecisionContext,
) -> tuple[str, str]:
    test = snapshot.test
    if snapshot.dominated_by is not None:
        return (
            "poor_value_for_now",
            f"Lower-burden option ({snapshot.dominated_by}) is likely to give similar clarification first.",
        )
    if snapshot.evidence_value <= 0.05 and snapshot.total_burden >= 1.2:
        return (
            "poor_value_for_now",
            "Current expected payoff looks small relative to the cost and safety burden.",
        )
    if not _is_high_burden_test(test) and snapshot.evidence_value >= 0.06 and snapshot.total_burden <= 0.7:
        return (
            "high_value_low_burden",
            "Low-burden clarifier with good expected decision value.",
        )
    if _is_high_burden_test(test):
        if snapshot.high_urgency_override or snapshot.threshold_gain >= 0.18 or snapshot.evidence_value >= 0.24:
            return (
                "expensive_but_justified",
                "Higher-burden test, but the expected payoff appears large enough to justify it now.",
            )
        return (
            "poor_value_for_now",
            "Higher-burden test that is better reserved until cheaper clarifiers are exhausted or the clinical threshold changes.",
        )
    if context.hemodynamic_instability or context.critical_values_present:
        return (
            "reasonable_step_up",
            "Reasonable step-up test because instability increases the value of clarification.",
        )
    return (
        "reasonable_step_up",
        "Reasonable next step if uncertainty remains after lower-burden clarification.",
    )


def _mechanistic_clarifier_multiplier(
    test: CandidateTest,
    context: ClinicalDecisionContext,
    mechanism_map: dict[str, float],
    target_diagnosis_posterior: float,
) -> float:
    medications = {item.strip().lower() for item in context.medications}
    present_keys = {finding.key for finding in context.findings if finding.present}
    hemorrhage_signal = mechanism_map.get("hemorrhagic_tendency_active_blood_loss", 0.0)
    low_eav_signal = mechanism_map.get("low_effective_arterial_volume", 0.0)
    congestion_signal = mechanism_map.get("venous_congestion", 0.0)
    cardiogenic_signal = mechanism_map.get("impaired_contractility", 0.0)
    fluid_intolerance_signal = mechanism_map.get("fluid_intolerance", 0.0)
    ischemic_signal = mechanism_map.get("thrombotic_ischemic_tendency", 0.0)
    anticoagulated = bool(
        {"warfarin", "heparin", "apixaban", "rivaroxaban", "dabigatran", "enoxaparin"} & medications
    ) or "anticoagulated" in present_keys
    mixed_cardiorenal_bleeding = (
        hemorrhage_signal >= 0.7
        and congestion_signal >= 0.7
        and (cardiogenic_signal >= 0.5 or fluid_intolerance_signal >= 0.45)
    )

    multiplier = 1.0
    if test.slug == "repeat_hemoglobin" and hemorrhage_signal >= 0.7 and low_eav_signal >= 0.65:
        multiplier *= 2.35
        if context.hemodynamic_instability or "severe_anemia" in present_keys:
            multiplier *= 1.2
    if test.slug == "type_screen" and hemorrhage_signal >= 0.82 and context.hemodynamic_instability:
        multiplier *= 1.2
    if test.slug == "bedside_echo" and congestion_signal >= 0.68 and cardiogenic_signal >= 0.5:
        multiplier *= 2.1 if context.hemodynamic_instability else 1.45
    if mixed_cardiorenal_bleeding and test.slug == "bedside_echo":
        multiplier *= 0.82
    if test.slug == "plr_lvot_vti" and congestion_signal >= 0.62 and low_eav_signal >= 0.55:
        multiplier *= 1.4
    if mixed_cardiorenal_bleeding and test.slug == "pt_inr" and anticoagulated:
        multiplier *= 0.52
    if test.slug == "repeat_creatinine":
        if "acyclovir" in medications or "acyclovir_associated_aki" in present_keys:
            if mechanism_map.get("medication_toxicity_effect", 0.0) >= 0.55:
                multiplier *= 1.55
        else:
            multiplier *= 0.45
    if test.slug in {"ecg", "hs_troponin"} and target_diagnosis_posterior < 0.12 and ischemic_signal < 0.45:
        multiplier *= 0.55
    return multiplier


class NextBestTestEngine:
    def rank(
        self,
        current_differential: dict[str, float],
        candidates: list[CandidateTest],
        context: ClinicalDecisionContext,
        mechanism_result: MechanismStateResult | None = None,
        thresholds: DecisionThresholds | None = None,
        policy: ReasoningPolicy | str | None = None,
        urgency_weights: dict[str, float] | None = None,
        cant_miss_floor: float | None = None,
    ) -> list[TestRecommendation]:
        """Rank candidate tests.

        ``urgency_weights`` (diagnosis slug -> urgency) enables the can't-miss exemption: for every diagnosis with
        urgency >= CANT_MISS_URGENCY that is plausible but not established (CANT_MISS_POSTERIOR <= p <
        CANT_MISS_ESTABLISHED), the most discriminating high-burden test still available for it is not penalized
        for price (procedural risk still counts). Cost-awareness never outranks the decisive test for a dangerous
        diagnosis that is still in question.
        """
        resolved_policy = get_reasoning_policy(policy) if isinstance(policy, str) or policy is None else policy
        recommendations: list[TestRecommendation] = []
        top_diagnosis_slug = max(current_differential, key=current_differential.get) if current_differential else None
        top_diagnosis_posterior = current_differential.get(top_diagnosis_slug, 0.0) if top_diagnosis_slug else 0.0
        structured_signal_count = sum(1 for finding in context.findings if finding.present)
        low_signal_multiplier = (
            0.22
            if structured_signal_count < 2 and not (context.hemodynamic_instability or context.critical_values_present)
            else 1.0
        )
        mechanism_map = {
            estimate.slug: estimate.posterior
            for estimate in (mechanism_result.ranked if mechanism_result is not None else [])
        }
        cost_exempt = _cant_miss_cost_exemptions(
            current_differential, candidates, context, urgency_weights or {}, thresholds
        )
        rule_out = _cant_miss_rule_out_tests(
            current_differential, candidates, context, urgency_weights or {}, cant_miss_floor
        )
        cost_exempt |= set(rule_out)
        scored_snapshots: list[_TestScoreSnapshot] = []
        for test in candidates:
            note_prefix = f"{test.evidence_note} " if test.evidence_note else ""
            mechanism_prefix = f"{test.mechanistic_note} " if test.mechanistic_note else ""
            if test.already_done or test.slug in context.completed_tests:
                recommendations.append(
                    TestRecommendation(
                        slug=test.slug,
                        name=test.name,
                        score=0.0,
                        expected_information_gain=0.0,
                        expected_posterior_movement=0.0,
                        mechanistic_information_gain=0.0,
                        expected_value_of_information=0.0,
                        stewardship_score=0.0,
                        total_burden_score=1.0,
                        value_per_burden=0.0,
                        cost_fit="poor_value_for_now",
                        cost_summary="Already completed, so repeating it adds cost and burden without new value.",
                        dominated_by=None,
                        disposition="already_answered",
                        discriminates_between=test.target_diagnoses,
                        target_states=test.target_states,
                        rationale=f"{note_prefix}This test is already documented as completed.".strip(),
                        lr_plus=1.0,
                        lr_minus=1.0,
                        direct_cost=test.direct_cost,
                        downstream_cost=test.downstream_cost,
                        risk_penalty=1.0,
                        provenance_badges=[f"source:{test.source_type.replace('_', '-')}", *test.provenance_refs],
                    )
                )
                continue

            movements: list[float] = []
            entropy_gains: list[float] = []
            threshold_gains: list[float] = []
            target_lrs_plus: list[float] = []
            target_lrs_minus: list[float] = []
            mechanistic_movements: list[float] = []
            mechanistic_entropy_gains: list[float] = []
            mechanistic_uncertainty_signals: list[float] = []
            for diagnosis in test.target_diagnoses:
                probability = current_differential.get(diagnosis, 0.0)
                lr = test.diagnosis_lrs.get(diagnosis)
                if probability <= 0 or lr is None:
                    continue
                movements.append(_expected_posterior_movement(probability, lr.positive_lr, lr.negative_lr))
                entropy_gains.append(_entropy_gain(probability, lr.positive_lr, lr.negative_lr))
                threshold_gains.append(_threshold_crossing_gain(probability, lr.positive_lr, lr.negative_lr, thresholds))
                target_lrs_plus.append(lr.positive_lr)
                target_lrs_minus.append(lr.negative_lr)
            for state_slug in test.target_states:
                probability = mechanism_map.get(state_slug, 0.0)
                lr = test.state_lrs.get(state_slug)
                if probability <= 0 or lr is None:
                    continue
                mechanistic_movements.append(_expected_posterior_movement(probability, lr.positive_lr, lr.negative_lr))
                mechanistic_entropy_gains.append(_entropy_gain(probability, lr.positive_lr, lr.negative_lr))
                mechanistic_uncertainty_signals.append(1.0 - min(abs(probability - 0.5) / 0.5, 1.0))

            info_gain = sum(movements) / max(len(movements), 1)
            entropy_gain = sum(entropy_gains) / max(len(entropy_gains), 1)
            threshold_gain = sum(threshold_gains) / max(len(threshold_gains), 1)
            mechanistic_info_gain = (
                (sum(mechanistic_movements) / max(len(mechanistic_movements), 1))
                + (sum(mechanistic_entropy_gains) / max(len(mechanistic_entropy_gains), 1))
            ) / 2.0
            discrimination_gain = _discrimination_gain(current_differential, test)
            average_lr_plus = sum(target_lrs_plus) / max(len(target_lrs_plus), 1)
            average_lr_minus = sum(target_lrs_minus) / max(len(target_lrs_minus), 1)
            risk_penalty = compute_test_risk_penalty(test, context)
            urgency_bonus = 1.0 + (
                resolved_policy.next_test.urgency_bonus_weight
                if context.hemodynamic_instability or context.critical_values_present
                else 0.0
            )
            diagnosis_focus_multiplier = 1.0
            if (
                top_diagnosis_slug
                and top_diagnosis_slug in test.target_diagnoses
                and top_diagnosis_posterior >= 0.3
                and test.source_type == "llm_inferred"
            ):
                diagnosis_focus_multiplier = 1.4
            target_diagnosis_posterior = max(
                (current_differential.get(diagnosis, 0.0) for diagnosis in test.target_diagnoses),
                default=0.0,
            )
            weighted_threshold_gain = threshold_gain * max(target_diagnosis_posterior, 0.12)
            diagnosis_alignment_multiplier = 0.7 + min(target_diagnosis_posterior, 0.6)
            mechanism_alignment_multiplier = 1.0
            if mechanistic_uncertainty_signals:
                mechanism_alignment_multiplier += 0.45 * (
                    sum(mechanistic_uncertainty_signals) / len(mechanistic_uncertainty_signals)
                )
            mechanistic_clarifier_multiplier = _mechanistic_clarifier_multiplier(
                test,
                context,
                mechanism_map,
                target_diagnosis_posterior,
            )
            evidence_value = (
                (info_gain * resolved_policy.next_test.movement_weight)
                + (entropy_gain * resolved_policy.next_test.entropy_weight)
                + (discrimination_gain * 0.05 * resolved_policy.next_test.discrimination_weight)
                + (weighted_threshold_gain * 0.1 * resolved_policy.next_test.threshold_weight)
                + (mechanistic_info_gain * 0.85)
            )
            step_up_multiplier = _cost_conscious_step_up_multiplier(
                test,
                context,
                target_diagnosis_posterior=target_diagnosis_posterior,
                threshold_gain=weighted_threshold_gain,
                evidence_value=evidence_value,
            )
            if test.slug in cost_exempt:
                step_up_multiplier = max(step_up_multiplier, 1.0)
            economic_burden = 0.0 if test.slug in cost_exempt else _economic_burden_penalty(test)
            total_burden = (
                1.0
                + (resolved_policy.next_test.cost_weight * economic_burden)
                + (resolved_policy.next_test.risk_weight * risk_penalty.total_penalty)
            )
            high_urgency_override = test.slug in cost_exempt or bool(
                _is_high_burden_test(test)
                and (context.hemodynamic_instability or context.critical_values_present)
                and test.actionability >= 0.9
                and (target_diagnosis_posterior >= 0.18 or weighted_threshold_gain >= 0.12)
            )
            stewardship_score = max(
                0.0,
                (
                    evidence_value
                    * max(test.actionability, 0.1) ** resolved_policy.next_test.actionability_weight
                    * urgency_bonus
                    * diagnosis_focus_multiplier
                    * diagnosis_alignment_multiplier
                    * mechanism_alignment_multiplier
                    * mechanistic_clarifier_multiplier
                    * step_up_multiplier
                    * _contextual_test_multiplier(test, context)
                    * low_signal_multiplier
                )
                / total_burden,
            )
            score = stewardship_score * test.urgency_modifier
            scored_snapshots.append(
                _TestScoreSnapshot(
                    test=test,
                    info_gain=info_gain,
                    entropy_gain=entropy_gain,
                    threshold_gain=weighted_threshold_gain,
                    mechanistic_info_gain=mechanistic_info_gain,
                    discrimination_gain=discrimination_gain,
                    evidence_value=evidence_value,
                    stewardship_score=stewardship_score,
                    score=score,
                    average_lr_plus=average_lr_plus,
                    average_lr_minus=average_lr_minus,
                    target_diagnosis_posterior=target_diagnosis_posterior,
                    risk_penalty_total=risk_penalty.total_penalty,
                    risk_penalty_reasons=risk_penalty.reasons,
                    economic_burden=economic_burden,
                    total_burden=total_burden,
                    high_urgency_override=high_urgency_override,
                    expected_posterior_movement=max(movements) if movements else 0.0,
                )
            )

        for snapshot in scored_snapshots:
            dominating_option = _find_dominating_option(snapshot, scored_snapshots)
            if dominating_option is not None and not snapshot.high_urgency_override:
                snapshot.dominated_by = dominating_option.test.name
                snapshot.stewardship_score *= 0.72
                snapshot.score = snapshot.stewardship_score * snapshot.test.urgency_modifier

            cost_fit, cost_summary = _cost_fit_and_summary(snapshot, context)
            if snapshot.score >= resolved_policy.next_test.worth_it_threshold:
                disposition = "worth_it_now"
            elif snapshot.score >= resolved_policy.next_test.defer_threshold:
                disposition = "defer"
            else:
                disposition = "unnecessary"
            if (
                low_signal_multiplier < 1.0
                and disposition == "worth_it_now"
                and snapshot.score < (resolved_policy.next_test.worth_it_threshold * 2.5)
            ):
                disposition = "defer"
            if cost_fit == "poor_value_for_now" and disposition == "worth_it_now" and not snapshot.high_urgency_override:
                disposition = "defer"
            if cost_fit == "expensive_but_justified" and disposition == "defer" and snapshot.high_urgency_override:
                disposition = "worth_it_now"
            if cost_fit == "expensive_but_justified" and disposition in {"defer", "unnecessary"} and not snapshot.high_urgency_override:
                cost_fit = "poor_value_for_now"
                cost_summary = "Higher-burden test, but the current expected payoff still does not justify doing it now."

            note_prefix = f"{snapshot.test.evidence_note} " if snapshot.test.evidence_note else ""
            mechanism_prefix = f"{snapshot.test.mechanistic_note} " if snapshot.test.mechanistic_note else ""
            value_per_burden = snapshot.evidence_value / max(snapshot.total_burden, 1.0)

            recommendations.append(
                TestRecommendation(
                    slug=snapshot.test.slug,
                    name=snapshot.test.name,
                    score=snapshot.score,
                    expected_information_gain=snapshot.info_gain,
                    expected_posterior_movement=snapshot.expected_posterior_movement,
                    mechanistic_information_gain=snapshot.mechanistic_info_gain,
                    expected_value_of_information=snapshot.evidence_value,
                    stewardship_score=snapshot.stewardship_score,
                    total_burden_score=snapshot.total_burden,
                    value_per_burden=value_per_burden,
                    cost_fit=cost_fit,
                    cost_summary=cost_summary,
                    dominated_by=snapshot.dominated_by,
                    disposition=disposition,
                    discriminates_between=snapshot.test.target_diagnoses,
                    target_states=snapshot.test.target_states,
                    rationale=(
                        f"{note_prefix}{mechanism_prefix}Expected movement {snapshot.info_gain:.3f}; entropy gain {snapshot.entropy_gain:.3f}; "
                        f"mechanistic gain {snapshot.mechanistic_info_gain:.3f}; threshold gain {snapshot.threshold_gain:.3f}; "
                        f"discrimination gain {snapshot.discrimination_gain:.3f}. Expected decision value {snapshot.evidence_value:.3f}; "
                        f"burden score {snapshot.total_burden:.3f}; value per burden {value_per_burden:.3f}. "
                        f"Cost-conscious view: {cost_summary} "
                        f"{'Low-signal case: recommendation confidence is reduced. ' if low_signal_multiplier < 1.0 else ''}"
                        f"Risk penalties: {', '.join(snapshot.risk_penalty_reasons) if snapshot.risk_penalty_reasons else 'low.'}"
                    ).strip(),
                    lr_plus=snapshot.average_lr_plus,
                    lr_minus=snapshot.average_lr_minus,
                    direct_cost=snapshot.test.direct_cost,
                    downstream_cost=snapshot.test.downstream_cost,
                    risk_penalty=snapshot.risk_penalty_total,
                    provenance_badges=[f"source:{snapshot.test.source_type.replace('_', '-')}", *snapshot.test.provenance_refs],
                )
            )

        # Rule-out tests are guaranteed a recommendation (cost-exempt, "worth it now") but keep their score order:
        # a can't-miss rule-out must not displace the key test for an already-leading diagnosis (ECG in ACS).
        recommendations.sort(key=lambda item: item.score, reverse=True)
        if rule_out:
            recommendations = [
                item.model_copy(update={"rationale": f"Rule-out test for a can't-miss diagnosis above its testing "
                                                     f"threshold. {item.rationale}"})
                if item.slug in rule_out else item
                for item in recommendations
            ]
        return recommendations
