"""Physiological families of findings (T1 overconfidence diagnosis, T2 family damping).

Findings in one family read out a shared physiological state (e.g. JVD, edema, crackles and BNP all read out
venous congestion). Multiplying their likelihood ratios as if they were conditionally independent given the
disease double-counts that state. Each catalog finding belongs to exactly one family here. The mapping is a
clinical judgment call, logged in docs/OWNER_REVIEW.md.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

FAMILIES: dict[str, tuple[str, ...]] = {
    "congestion": ("elevated_jvp", "leg_edema", "crackles", "orthopnea", "bnp_elevated", "pleural_effusion",
                   "cardiomegaly", "venous_congestion_signal", "fluid_intolerance_signal", "bnp_below_100",
                   "bnp_100_or_more", "ntprobnp_below_300", "ntprobnp_grey_zone", "ntprobnp_above_age_threshold",
                   "cxr_pulmonary_edema", "lus_b_lines",
                   "cxr_pulmonary_venous_congestion", "cxr_no_cardiomegaly"),
    "low_forward_flow": ("hemodynamic_instability", "tachycardia", "reduced_ef", "oliguria", "anuria",
                         "elevated_lactate", "cool_extremities", "low_preload_signal"),
    "infection_inflammation": ("fever", "leukocytosis", "purulent_sputum", "lung_opacity", "pyuria",
                               "nitrite_positive", "dysuria", "flank_pain", "neck_stiffness", "photophobia",
                               "warm_extremities"),
    "hemorrhage": ("active_gi_bleeding", "melena", "low_hemoglobin", "severe_anemia", "symptomatic_anemia",
                   "bun_creatinine_ratio_gt_30",
                   "supratherapeutic_inr", "anticoagulated"),
    "hypoxemia": ("hypoxemia", "dyspnea"),
    "encephalopathy": ("altered_mental_status", "seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern",
                       "hsv_pcr_negative_timed", "repeat_hsv_pcr_negative_dependent", "no_csf_pleocytosis",
                       "eeg_without_classic_temporal_features"),
    "myocardial_ischemia": ("troponin_positive", "ecg_ischemia", "pressure_chest_pain", "pain_radiation",
                            "diaphoresis"),
    "venous_thromboembolism": ("ct_pulmonary_embolism", "d_dimer_elevated", "d_dimer_below_cutoff",
                               "d_dimer_above_cutoff", "rv_strain", "unilateral_calf_symptoms",
                               "pleuritic_chest_pain", "hemoptysis"),
    "renal_metabolic": ("creatinine_elevated", "hyperkalemia", "hyponatremia", "metabolic_acidosis_signal",
                        "hyperosmolar_state", "hypoosmolar_state", "acyclovir_associated_aki", "suprapubic_fullness"),
    "exposure": ("nephrotoxin_exposure", "ace_inhibitor_exposure", "diuretic_exposure", "diuretic_escalation"),
}

from evidence.catalog_expansion import FINDING_FAMILIES as _EXPANSION_FAMILIES  # noqa: E402

for _family, _keys in _EXPANSION_FAMILIES.items():
    FAMILIES[_family] = tuple(k for k in _keys if not any(k in v for f, v in FAMILIES.items() if f != _family))

FAMILY_OF: dict[str, str] = {finding: family for family, findings in FAMILIES.items() for finding in findings}


def family_of(finding_key: str) -> str:
    return FAMILY_OF.get(finding_key, "other")


def family_counts(findings: Iterable) -> Counter:
    """Count applied findings (present or explicitly absent) per family."""
    return Counter(family_of(f.key) for f in findings if getattr(f, "present", None) is not None)


def max_family_count(findings: Iterable, exclude: tuple[str, ...] = ("other", "exposure")) -> int:
    counts = family_counts(findings)
    return max((n for family, n in counts.items() if family not in exclude), default=0)
