from __future__ import annotations

from core.models import TriageAssessment


def assess_triage(
    dangerous_posterior_mass: float,
    hemodynamic_instability: bool,
    critical_values_present: bool,
) -> TriageAssessment:
    reasons: list[str] = []

    if hemodynamic_instability:
        reasons.append("Hemodynamic instability present")
    if critical_values_present:
        reasons.append("Critical values or red-flag findings present")
    if dangerous_posterior_mass >= 0.55:
        reasons.append("High aggregate posterior for dangerous diagnoses")

    if hemodynamic_instability or critical_values_present or dangerous_posterior_mass >= 0.85:
        return TriageAssessment(
            urgency="emergent",
            reasons=reasons or ["Immediate stabilization concern"],
            admit_threshold_crossed=True,
            icu_threshold_crossed=True,
        )
    if dangerous_posterior_mass >= 0.55:
        return TriageAssessment(
            urgency="urgent",
            reasons=reasons or ["Meaningful short-term deterioration risk"],
            admit_threshold_crossed=True,
            icu_threshold_crossed=False,
        )
    if dangerous_posterior_mass >= 0.3:
        return TriageAssessment(
            urgency="expedited",
            reasons=reasons or ["Moderate concern requiring prompt workup"],
            admit_threshold_crossed=False,
            icu_threshold_crossed=False,
        )
    return TriageAssessment(
        urgency="routine",
        reasons=reasons or ["No immediate instability signals detected"],
        admit_threshold_crossed=False,
        icu_threshold_crossed=False,
    )


OPEN_WORLD_URGENT_CANT_MISS = 0.10     # estimated, owner review
OPEN_WORLD_EXPEDITED_CANT_MISS = 0.01  # = CANT_MISS_TEST_THRESHOLD: a rule-out test is indicated


def assess_triage_open_world(
    cant_miss_probability: float,
    hemodynamic_instability: bool,
    critical_values_present: bool,
) -> TriageAssessment:
    """Triage on calibrated absolute probabilities (open-world mode).

    Closed-world triage thresholds a "dangerous mass" that sums to ~1 by construction. With an explicit
    unlisted class, probabilities are absolute, so triage keys on the total probability of can't-miss
    diagnoses (urgency >= 0.9). Instability or critical values remain emergent regardless.
    """
    reasons: list[str] = []
    if hemodynamic_instability:
        reasons.append("Hemodynamic instability present")
    if critical_values_present:
        reasons.append("Critical values or red-flag findings present")
    if hemodynamic_instability or critical_values_present:
        return TriageAssessment(urgency="emergent", reasons=reasons, admit_threshold_crossed=True,
                                icu_threshold_crossed=True)
    if cant_miss_probability >= OPEN_WORLD_URGENT_CANT_MISS:
        return TriageAssessment(urgency="urgent", reasons=[f"Can't-miss diagnoses total {cant_miss_probability:.0%}"],
                                admit_threshold_crossed=True, icu_threshold_crossed=False)
    if cant_miss_probability >= OPEN_WORLD_EXPEDITED_CANT_MISS:
        return TriageAssessment(urgency="expedited",
                                reasons=[f"Can't-miss diagnoses total {cant_miss_probability:.0%}; prompt rule-out"],
                                admit_threshold_crossed=False, icu_threshold_crossed=False)
    return TriageAssessment(urgency="routine", reasons=["No instability; can't-miss probability low"],
                            admit_threshold_crossed=False, icu_threshold_crossed=False)
