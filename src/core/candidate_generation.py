from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from core.models import ClinicalDecisionContext, DiagnosisHypothesis, FitLabel
from core.ontology import PRIORIXOntology
from utils.config import Settings


SyndromeName = Literal[
    "respiratory",
    "cardiac",
    "infectious",
    "neurologic",
    "gi_bleed",
    "renal",
    "metabolic",
    "tox",
    "multisystem",
    "abdominal",
]


class CandidateAssessment(BaseModel):
    slug: str
    name: str
    category: str
    syndrome_families: list[str] = Field(default_factory=list)
    symptom_match: float = Field(default=0.0, ge=0.0, le=1.0)
    vital_match: float = Field(default=0.0, ge=0.0, le=1.0)
    lab_match: float = Field(default=0.0, ge=0.0, le=1.0)
    imaging_match: float = Field(default=0.0, ge=0.0, le=1.0)
    exam_match: float = Field(default=0.0, ge=0.0, le=1.0)
    syndrome_family_match: float = Field(default=0.0, ge=0.0, le=1.0)
    contradiction_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    fit_label: FitLabel = "weak_fit"
    explanatory_hits: list[str] = Field(default_factory=list)
    why_included: list[str] = Field(default_factory=list)
    support_count: int = 0
    include: bool = True
    prune_reason: str | None = None


class CandidateGenerationResult(BaseModel):
    syndrome_weights: dict[str, float] = Field(default_factory=dict)
    dominant_syndromes: list[str] = Field(default_factory=list)
    proposed: list[CandidateAssessment] = Field(default_factory=list)
    kept: list[CandidateAssessment] = Field(default_factory=list)
    pruned: list[CandidateAssessment] = Field(default_factory=list)
    final_hypotheses: list[DiagnosisHypothesis] = Field(default_factory=list)


class _DiagnosisRule(BaseModel):
    syndrome_families: list[SyndromeName] = Field(default_factory=list)
    explanatory_keys: set[str] = Field(default_factory=set)
    required_any: set[str] = Field(default_factory=set)
    hard_exclude_without_trigger: bool = False


_CHIEF_COMPLAINT_PATTERNS: dict[str, tuple[str, ...]] = {
    "respiratory": ("dyspnea", "shortness of breath", "hypoxemia", "pleuritic", "cough", "sputum", "hemoptysis"),
    "cardiac": ("chest pain", "chest pressure", "orthopnea", "edema", "palpitations"),
    "infectious": ("fever", "rigor", "infect", "sepsis"),
    "neurologic": ("altered mental status", "confusion", "seizure", "weakness", "aphasia", "encephal", "photophobia", "neck stiffness"),
    "gi_bleed": ("melena", "hematemesis", "blood in stool", "black stool", "gi bleed"),
    "renal": ("oliguria", "anuria", "kidney injury", "aki", "uremia", "dysuria", "flank pain", "urinary retention", "suprapubic"),
    "metabolic": ("hyponatremia", "metabolic", "acidosis", "hyperkalemia", "osmolar"),
    "tox": ("overdose", "ingestion", "toxicity", "poisoning"),
}

_SYNDROME_FINDING_WEIGHTS: dict[SyndromeName, dict[str, float]] = {
    "respiratory": {
        "dyspnea": 0.45,
        "hypoxemia": 0.5,
        "pleuritic_chest_pain": 0.28,
        "purulent_sputum": 0.3,
        "hemoptysis": 0.35,
        "lung_opacity": 0.45,
        "pleural_effusion": 0.18,
        "crackles": 0.16,
        "unilateral_calf_symptoms": 0.14,
    },
    "cardiac": {
        "pressure_chest_pain": 0.32,
        "troponin_positive": 0.34,
        "ecg_ischemia": 0.34,
        "orthopnea": 0.38,
        "leg_edema": 0.28,
        "elevated_jvp": 0.38,
        "bnp_elevated": 0.42,
        "reduced_ef": 0.48,
        "cardiomegaly": 0.25,
        "crackles": 0.12,
        "pleural_effusion": 0.12,
    },
    "infectious": {
        "fever": 0.4,
        "purulent_sputum": 0.34,
        "lung_opacity": 0.4,
        "leukocytosis": 0.34,
        "altered_mental_status": 0.16,
        "pleural_effusion": 0.12,
        "dysuria": 0.18,
        "flank_pain": 0.24,
        "pyuria": 0.32,
        "nitrite_positive": 0.24,
    },
    "neurologic": {
        "altered_mental_status": 0.45,
        "seizure": 0.4,
        "focal_neurologic_finding": 0.42,
        "neck_stiffness": 0.42,
        "photophobia": 0.3,
        "temporal_lobe_mri_pattern": 0.5,
        "no_csf_pleocytosis": 0.12,
        "eeg_without_classic_temporal_features": 0.08,
    },
    "gi_bleed": {
        "active_gi_bleeding": 0.48,
        "melena": 0.5,
        "symptomatic_anemia": 0.4,
        "low_hemoglobin": 0.34,
        "severe_anemia": 0.44,
        "bun_elevated": 0.22,
        "anticoagulated": 0.18,
        "hemodynamic_instability": 0.12,
    },
    "renal": {
        "creatinine_elevated": 0.5,
        "oliguria": 0.32,
        "anuria": 0.42,
        "bun_elevated": 0.28,
        "dysuria": 0.18,
        "flank_pain": 0.26,
        "suprapubic_fullness": 0.34,
        "pyuria": 0.36,
        "nitrite_positive": 0.24,
    },
    "metabolic": {
        "hyponatremia": 0.36,
        "elevated_lactate": 0.28,
        "hyperkalemia": 0.34,
        "metabolic_acidosis_signal": 0.34,
        "hypoosmolar_state": 0.26,
        "hyperosmolar_state": 0.28,
        "altered_mental_status": 0.18,
    },
    "tox": {
        "acyclovir_associated_aki": 0.42,
        "anticoagulated": 0.18,
        "nephrotoxin_exposure": 0.3,
        "ace_inhibitor_exposure": 0.2,
        "diuretic_escalation": 0.24,
        "hyperkalemia": 0.16,
        "creatinine_elevated": 0.2,
    },
    "multisystem": {
        "hemodynamic_instability": 0.3,
        "critical_values_present": 0.3,
        "elevated_lactate": 0.16,
    },
}

_DIAGNOSIS_RULES: dict[str, _DiagnosisRule] = {
    "pe": _DiagnosisRule(
        syndrome_families=["respiratory", "cardiac"],
        explanatory_keys={"dyspnea", "hypoxemia", "pleuritic_chest_pain", "tachycardia", "hemoptysis", "unilateral_calf_symptoms", "d_dimer_elevated", "rv_strain"},
        required_any={"pleuritic_chest_pain", "hypoxemia", "tachycardia", "rv_strain", "hemoptysis", "unilateral_calf_symptoms", "d_dimer_elevated"},
    ),
    "pneumonia": _DiagnosisRule(
        syndrome_families=["respiratory", "infectious"],
        explanatory_keys={"dyspnea", "hypoxemia", "fever", "purulent_sputum", "hemoptysis", "lung_opacity", "pleural_effusion", "leukocytosis", "crackles"},
    ),
    "heart_failure": _DiagnosisRule(
        syndrome_families=["cardiac", "respiratory", "renal"],
        explanatory_keys={"dyspnea", "hypoxemia", "orthopnea", "leg_edema", "elevated_jvp", "bnp_elevated", "reduced_ef", "cardiomegaly", "crackles", "pleural_effusion"},
    ),
    "acs": _DiagnosisRule(
        syndrome_families=["cardiac"],
        explanatory_keys={"pressure_chest_pain", "pain_radiation", "diaphoresis", "ecg_ischemia", "troponin_positive", "hemodynamic_instability"},
    ),
    "upper_gi_bleed": _DiagnosisRule(
        syndrome_families=["gi_bleed", "renal"],
        explanatory_keys={"active_gi_bleeding", "melena", "symptomatic_anemia", "low_hemoglobin", "severe_anemia", "bun_elevated", "hemodynamic_instability", "anticoagulated"},
        required_any={"active_gi_bleeding", "melena", "symptomatic_anemia", "low_hemoglobin", "severe_anemia", "anticoagulated"},
        hard_exclude_without_trigger=True,
    ),
    "hsv_encephalitis": _DiagnosisRule(
        syndrome_families=["neurologic", "infectious"],
        explanatory_keys={"altered_mental_status", "seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern", "hsv_pcr_negative_timed", "repeat_hsv_pcr_negative_dependent", "no_csf_pleocytosis", "eeg_without_classic_temporal_features"},
        required_any={"seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern", "hsv_pcr_negative_timed", "repeat_hsv_pcr_negative_dependent"},
        hard_exclude_without_trigger=True,
    ),
    "non_hsv_temporal_encephalitis": _DiagnosisRule(
        syndrome_families=["neurologic", "infectious"],
        explanatory_keys={"altered_mental_status", "seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern", "hsv_pcr_negative_timed", "repeat_hsv_pcr_negative_dependent", "no_csf_pleocytosis", "eeg_without_classic_temporal_features"},
        required_any={"seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern", "hsv_pcr_negative_timed", "repeat_hsv_pcr_negative_dependent"},
        hard_exclude_without_trigger=True,
    ),
    "bacterial_meningitis": _DiagnosisRule(
        syndrome_families=["neurologic", "infectious"],
        explanatory_keys={"altered_mental_status", "fever", "neck_stiffness", "photophobia", "seizure", "focal_neurologic_finding", "leukocytosis", "no_csf_pleocytosis"},
        required_any={"neck_stiffness", "photophobia", "seizure", "focal_neurologic_finding"},
        hard_exclude_without_trigger=True,
    ),
    "pyelonephritis_urosepsis": _DiagnosisRule(
        syndrome_families=["infectious", "renal"],
        explanatory_keys={"fever", "leukocytosis", "dysuria", "flank_pain", "pyuria", "nitrite_positive", "creatinine_elevated", "hemodynamic_instability", "oliguria"},
        required_any={"dysuria", "flank_pain", "pyuria", "nitrite_positive", "suprapubic_fullness"},
        hard_exclude_without_trigger=True,
    ),
    "urinary_obstruction": _DiagnosisRule(
        syndrome_families=["renal"],
        explanatory_keys={"anuria", "oliguria", "suprapubic_fullness", "creatinine_elevated"},
        required_any={"anuria", "suprapubic_fullness"},
        hard_exclude_without_trigger=False,
    ),
    "metabolic_encephalopathy": _DiagnosisRule(
        syndrome_families=["metabolic", "neurologic", "renal"],
        explanatory_keys={"altered_mental_status", "hyponatremia", "hyperkalemia", "metabolic_acidosis_signal", "hypoosmolar_state", "hyperosmolar_state", "creatinine_elevated"},
        required_any={"altered_mental_status", "hyponatremia", "hyperkalemia", "metabolic_acidosis_signal", "hypoosmolar_state", "hyperosmolar_state"},
        hard_exclude_without_trigger=False,
    ),
    "iatrogenic_medication_toxicity": _DiagnosisRule(
        syndrome_families=["tox", "renal", "metabolic"],
        explanatory_keys={"nephrotoxin_exposure", "ace_inhibitor_exposure", "diuretic_escalation", "creatinine_elevated", "hyperkalemia", "acyclovir_associated_aki"},
        required_any={"nephrotoxin_exposure", "ace_inhibitor_exposure", "diuretic_escalation", "acyclovir_associated_aki"},
        hard_exclude_without_trigger=True,
    ),
}

def _merge_expansion() -> None:
    from evidence.catalog_expansion import ABDOMINAL_COMPLAINT_PATTERNS, RULES, SYNDROME_WEIGHTS

    for syndrome, weights in SYNDROME_WEIGHTS.items():
        _SYNDROME_FINDING_WEIGHTS.setdefault(syndrome, {}).update(weights)  # type: ignore[arg-type]
    _CHIEF_COMPLAINT_PATTERNS["abdominal"] = ABDOMINAL_COMPLAINT_PATTERNS
    for slug, (families, explanatory, required) in RULES.items():
        _DIAGNOSIS_RULES[slug] = _DiagnosisRule(syndrome_families=list(families), explanatory_keys=set(explanatory),
                                                required_any=set(required), hard_exclude_without_trigger=True)


_merge_expansion()

_CATEGORY_RULES: tuple[tuple[str, _DiagnosisRule], ...] = (
    ("neuro", _DiagnosisRule(
        syndrome_families=["neurologic"],
        explanatory_keys={"altered_mental_status", "seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern", "neck_stiffness", "photophobia"},
        required_any={"altered_mental_status", "seizure", "focal_neurologic_finding", "temporal_lobe_mri_pattern", "neck_stiffness", "photophobia"},
        hard_exclude_without_trigger=True,
    )),
    ("infectious", _DiagnosisRule(syndrome_families=["infectious"])),
    ("gastro", _DiagnosisRule(
        syndrome_families=["gi_bleed"],
        explanatory_keys={"active_gi_bleeding", "melena", "symptomatic_anemia", "low_hemoglobin", "severe_anemia", "bun_elevated"},
        required_any={"active_gi_bleeding", "melena", "symptomatic_anemia", "low_hemoglobin", "severe_anemia", "bun_elevated"},
        hard_exclude_without_trigger=True,
    )),
    ("cardio", _DiagnosisRule(syndrome_families=["cardiac"])),
    ("vascular", _DiagnosisRule(syndrome_families=["cardiac", "respiratory"])),
    ("renal", _DiagnosisRule(syndrome_families=["renal"])),
    ("metabolic", _DiagnosisRule(syndrome_families=["metabolic"])),
    ("tox", _DiagnosisRule(
        syndrome_families=["tox"],
        explanatory_keys={"acyclovir_associated_aki"},
        required_any={"acyclovir_associated_aki"},
        hard_exclude_without_trigger=True,
    )),
    ("obstetric", _DiagnosisRule(
        syndrome_families=["multisystem"],
        explanatory_keys={"pregnancy_context"},
        required_any={"pregnancy_context"},
        hard_exclude_without_trigger=True,
    )),
)

_VITAL_KEYS = {"tachycardia", "hypoxemia", "fever", "hemodynamic_instability", "critical_values_present"}
_LAB_KEYS = {
    "low_hemoglobin",
    "severe_anemia",
    "supratherapeutic_inr",
    "creatinine_elevated",
    "elevated_lactate",
    "bnp_elevated",
    "troponin_positive",
    "hyponatremia",
    "leukocytosis",
    "d_dimer_elevated",
    "bun_elevated",
    "hyperkalemia",
    "metabolic_acidosis_signal",
    "hypoosmolar_state",
    "hyperosmolar_state",
}
_IMAGING_KEYS = {"lung_opacity", "pleural_effusion", "cardiomegaly", "reduced_ef", "rv_strain", "temporal_lobe_mri_pattern"}
_EXAM_KEYS = {
    "crackles",
    "orthopnea",
    "leg_edema",
    "elevated_jvp",
    "cool_extremities",
    "warm_extremities",
    "oliguria",
    "hemoptysis",
    "unilateral_calf_symptoms",
    "neck_stiffness",
    "photophobia",
    "focal_neurologic_finding",
    "dysuria",
    "flank_pain",
    "suprapubic_fullness",
}
_LAB_KEYS |= {"lipase_elevated", "hyperglycemia_severe", "ketones_positive", "hypercapnia"}
_IMAGING_KEYS |= {"neuroimaging_stroke", "pneumothorax_imaging", "ct_aortic_dissection", "cxr_abnormal_mediastinum",
                  "us_cholecystitis", "ct_pancreatitis", "pericardial_effusion"}
_EXAM_KEYS |= {"wheeze", "prolonged_expiration", "decreased_breath_sounds", "pulse_deficit",
               "facial_droop_arm_drift_speech", "murphy_sign", "ruq_pain", "friction_rub", "tongue_bite",
               "kussmaul_respiration", "increased_work_of_breathing", "epigastric_pain", "atrial_fibrillation_rhythm"}
_CHIEF_COMPLAINT_KEYS = {"dyspnea", "pleuritic_chest_pain", "pressure_chest_pain", "altered_mental_status", "active_gi_bleeding", "melena"}

_CATEGORY_TOKEN_TO_SYNDROME: tuple[tuple[str, SyndromeName], ...] = (
    ("shock", "multisystem"),
    ("mixed", "multisystem"),
    ("hemodynamic", "multisystem"),
    ("critical", "multisystem"),
    ("multisystem", "multisystem"),
    ("cardio", "cardiac"),
    ("heart", "cardiac"),
    ("coronary", "cardiac"),
    ("vascular", "cardiac"),
    ("respir", "respiratory"),
    ("pulm", "respiratory"),
    ("lung", "respiratory"),
    ("infect", "infectious"),
    ("sepsis", "infectious"),
    ("septic", "infectious"),
    ("neuro", "neurologic"),
    ("encephal", "neurologic"),
    ("mening", "neurologic"),
    ("bleed", "gi_bleed"),
    ("gastro", "gi_bleed"),
    ("hemorr", "gi_bleed"),
    ("renal", "renal"),
    ("kidney", "renal"),
    ("aki", "renal"),
    ("metab", "metabolic"),
    ("electrolyte", "metabolic"),
    ("tox", "tox"),
    ("drug", "tox"),
    ("medication", "tox"),
)


def _normalized_note(context: ClinicalDecisionContext) -> str:
    return str(context.symptoms_free_text or "").strip().lower()


def _contains_any(note_text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in note_text for needle in needles)


def _present_keys(context: ClinicalDecisionContext) -> set[str]:
    keys = {finding.key for finding in context.findings if finding.present}
    if context.pregnant:
        keys.add("pregnancy_context")
    return keys


def _major_feature_groups(context: ClinicalDecisionContext) -> dict[str, set[str]]:
    present = _present_keys(context)
    note_text = _normalized_note(context)
    chief_keys = {key for key in present if key in _CHIEF_COMPLAINT_KEYS}
    for syndrome, patterns in _CHIEF_COMPLAINT_PATTERNS.items():
        if _contains_any(note_text, patterns):
            if syndrome == "respiratory":
                chief_keys.add("dyspnea")
            elif syndrome == "cardiac":
                chief_keys.add("pressure_chest_pain")
            elif syndrome == "neurologic":
                chief_keys.add("altered_mental_status")
            elif syndrome == "gi_bleed":
                chief_keys.add("active_gi_bleeding")
    return {
        "chief_complaint": chief_keys,
        "vital": {key for key in present if key in _VITAL_KEYS},
        "lab": {key for key in present if key in _LAB_KEYS},
        "imaging": {key for key in present if key in _IMAGING_KEYS},
        "exam": {key for key in present if key in _EXAM_KEYS},
    }


def classify_syndromes(context: ClinicalDecisionContext) -> tuple[dict[str, float], list[str]]:
    present = _present_keys(context)
    note_text = _normalized_note(context)
    raw_scores: dict[str, float] = defaultdict(float)
    for syndrome, weights in _SYNDROME_FINDING_WEIGHTS.items():
        for key, weight in weights.items():
            if key in present:
                raw_scores[syndrome] += weight
        if syndrome in _CHIEF_COMPLAINT_PATTERNS and _contains_any(note_text, _CHIEF_COMPLAINT_PATTERNS[syndrome]):  # type: ignore[index]
            raw_scores[syndrome] += 0.32
    if context.hemodynamic_instability or context.critical_values_present:
        raw_scores["multisystem"] += 0.3
    active_primary = [score for syndrome, score in raw_scores.items() if syndrome != "multisystem" and score >= 0.55]
    if len(active_primary) >= 2:
        raw_scores["multisystem"] += min(0.7, 0.18 * len(active_primary))
    top_score = max(raw_scores.values(), default=0.0)
    normalized = {
        syndrome: round(min(score / max(top_score, 1e-6), 1.0), 3)
        for syndrome, score in raw_scores.items()
        if score > 0
    }
    dominant = [
        syndrome
        for syndrome, weight in sorted(normalized.items(), key=lambda item: item[1], reverse=True)
        if weight >= max(0.35, top_score and max(normalized.values(), default=0.0) - 0.18)
    ]
    return normalized, dominant


def _syndrome_families_from_category(category: str) -> list[SyndromeName]:
    category_lower = str(category or "").strip().lower()
    if not category_lower:
        return []
    families: list[SyndromeName] = []
    seen: set[SyndromeName] = set()
    for token, syndrome in _CATEGORY_TOKEN_TO_SYNDROME:
        if token in category_lower and syndrome not in seen:
            seen.add(syndrome)
            families.append(syndrome)
    return families


def _rule_for_hypothesis(
    hypothesis: DiagnosisHypothesis,
    knowledge_graph: PRIORIXOntology | None = None,
) -> _DiagnosisRule:
    if hypothesis.slug in _DIAGNOSIS_RULES:
        return _DIAGNOSIS_RULES[hypothesis.slug]
    category_lower = hypothesis.category.lower()
    for token, rule in _CATEGORY_RULES:
        if token in category_lower:
            return rule
    graph_families = knowledge_graph.syndrome_families_for(hypothesis.slug) if knowledge_graph is not None else []
    graph_findings = knowledge_graph.related_findings(hypothesis.slug) if knowledge_graph is not None else set()
    return _DiagnosisRule(
        syndrome_families=graph_families or _syndrome_families_from_category(hypothesis.category),
        explanatory_keys=graph_findings,
    )


def _fit_label(score: float) -> FitLabel:
    if score >= 0.72:
        return "strong_fit"
    if score >= 0.38:
        return "partial_fit"
    return "weak_fit"


def _score_matches(feature_hits: set[str], candidate_keys: set[str]) -> float:
    if not feature_hits:
        return 0.0
    matched = len(feature_hits & candidate_keys)
    if matched == 0:
        return 0.0
    return min(matched / max(len(feature_hits), 1), 1.0)


def _explanation_lines(
    assessment: CandidateAssessment,
    dominant_syndromes: list[str],
    support_labels: list[str],
) -> list[str]:
    lines: list[str] = []
    if assessment.syndrome_family_match > 0 and dominant_syndromes:
        lines.append(f"Matches the dominant {', '.join(dominant_syndromes[:2])} syndrome cluster.")
    if support_labels:
        lines.append(f"Explains key findings such as {', '.join(support_labels[:2])}.")
    elif assessment.explanatory_hits:
        lines.append(f"Explains major features including {', '.join(assessment.explanatory_hits[:2])}.")
    if assessment.contradiction_penalty >= 0.4:
        lines.append("Included with caution because trigger support is limited.")
    return lines or ["Retained as a safety-conscious low-support alternative."]


def generate_candidate_set(
    context: ClinicalDecisionContext,
    hypotheses: list[DiagnosisHypothesis],
    *,
    settings: Settings,
    knowledge_graph: PRIORIXOntology | None = None,
) -> CandidateGenerationResult:
    if not settings.candidate_generation_enabled:
        return CandidateGenerationResult(
            proposed=[
                CandidateAssessment(
                    slug=hypothesis.slug,
                    name=hypothesis.name,
                    category=hypothesis.category,
                    relevance_score=1.0,
                    fit_label="partial_fit",
                    why_included=["Candidate coherence filtering disabled by configuration."],
                )
                for hypothesis in hypotheses
            ],
            kept=[
                CandidateAssessment(
                    slug=hypothesis.slug,
                    name=hypothesis.name,
                    category=hypothesis.category,
                    relevance_score=1.0,
                    fit_label="partial_fit",
                    why_included=["Candidate coherence filtering disabled by configuration."],
                )
                for hypothesis in hypotheses
            ],
            final_hypotheses=hypotheses,
        )

    syndrome_weights, dominant_syndromes = classify_syndromes(context)
    present = _present_keys(context)
    major_groups = _major_feature_groups(context)
    low_signal_case = sum(1 for finding in context.findings if finding.present) < 2

    proposed: list[CandidateAssessment] = []
    kept_hypotheses: list[DiagnosisHypothesis] = []
    kept_assessments: list[CandidateAssessment] = []
    pruned_assessments: list[CandidateAssessment] = []

    for hypothesis in hypotheses:
        rule = _rule_for_hypothesis(hypothesis, knowledge_graph)
        support_keys = {item.finding_key for item in hypothesis.supporting_findings if item.finding_key in present}
        support_labels = [item.label for item in hypothesis.supporting_findings if item.finding_key in support_keys]
        candidate_keys = set(rule.explanatory_keys) | {item.finding_key for item in hypothesis.supporting_findings}
        syndrome_match = max((syndrome_weights.get(family, 0.0) for family in rule.syndrome_families), default=0.0)
        symptom_match = max(
            _score_matches(major_groups["chief_complaint"], candidate_keys),
            1.0 if major_groups["chief_complaint"] and syndrome_match >= 0.55 else 0.0,
        )
        vital_match = _score_matches(major_groups["vital"], candidate_keys)
        lab_match = _score_matches(major_groups["lab"], candidate_keys)
        imaging_match = _score_matches(major_groups["imaging"], candidate_keys)
        exam_match = _score_matches(major_groups["exam"], candidate_keys)
        explanatory_hits = sorted(
            (major_groups["chief_complaint"] & candidate_keys)
            | (major_groups["vital"] & candidate_keys)
            | (major_groups["lab"] & candidate_keys)
            | (major_groups["imaging"] & candidate_keys)
            | (major_groups["exam"] & candidate_keys)
        )

        contradiction_penalty = 0.0
        prune_reason: str | None = None
        if rule.required_any and not (rule.required_any & present or support_keys & rule.required_any):
            contradiction_penalty = 0.85 if rule.hard_exclude_without_trigger else 0.45
            prune_reason = "Required syndrome-specific trigger evidence is absent."

        explicit_support = bool(support_keys)
        family_or_support = syndrome_match >= settings.candidate_generation_cross_cluster_threshold or explicit_support
        explains_major_feature = bool(explanatory_hits) or symptom_match > 0 or any(
            score > 0 for score in (vital_match, lab_match, imaging_match, exam_match)
        )

        relevance_score = (
            (0.22 * symptom_match)
            + (0.14 * vital_match)
            + (0.14 * lab_match)
            + (0.14 * imaging_match)
            + (0.14 * exam_match)
            + (0.22 * syndrome_match)
            - (0.22 * contradiction_penalty)
        )
        relevance_score = max(0.0, min(relevance_score, 1.0))
        fit_label = _fit_label(relevance_score)

        include = True
        if rule.hard_exclude_without_trigger and contradiction_penalty >= 0.8:
            include = False
        elif not family_or_support and relevance_score < settings.candidate_generation_cross_cluster_threshold:
            include = False
            prune_reason = prune_reason or "Diagnosis is outside the dominant syndrome cluster and lacks explicit supporting evidence."
        elif not explains_major_feature and relevance_score < settings.candidate_generation_min_relevance:
            include = False
            prune_reason = prune_reason or "Diagnosis does not explain the chief complaint or any major abnormal finding."
        elif relevance_score < settings.candidate_generation_min_relevance and not (
            hypothesis.dangerous and (explicit_support or syndrome_match >= 0.5)
        ):
            include = False
            prune_reason = prune_reason or "Diagnostic relevance score fell below the configured minimum."

        if low_signal_case and hypothesis.dangerous and (syndrome_match >= 0.35 or explicit_support):
            include = True
            prune_reason = None

        why_included = _explanation_lines(
            CandidateAssessment(
                slug=hypothesis.slug,
                name=hypothesis.name,
                category=hypothesis.category,
                syndrome_families=list(rule.syndrome_families),
                symptom_match=symptom_match,
                vital_match=vital_match,
                lab_match=lab_match,
                imaging_match=imaging_match,
                exam_match=exam_match,
                syndrome_family_match=syndrome_match,
                contradiction_penalty=contradiction_penalty,
                relevance_score=relevance_score,
                fit_label=fit_label,
                explanatory_hits=explanatory_hits,
                support_count=len(support_keys),
                include=include,
                prune_reason=prune_reason,
            ),
            dominant_syndromes,
            support_labels,
        )

        assessment = CandidateAssessment(
            slug=hypothesis.slug,
            name=hypothesis.name,
            category=hypothesis.category,
            syndrome_families=list(rule.syndrome_families),
            symptom_match=symptom_match,
            vital_match=vital_match,
            lab_match=lab_match,
            imaging_match=imaging_match,
            exam_match=exam_match,
            syndrome_family_match=syndrome_match,
            contradiction_penalty=contradiction_penalty,
            relevance_score=relevance_score,
            fit_label=fit_label,
            explanatory_hits=explanatory_hits,
            why_included=why_included,
            support_count=len(support_keys),
            include=include,
            prune_reason=prune_reason,
        )
        proposed.append(assessment)

        if include:
            multiplier = max(0.12, 0.45 + relevance_score - (0.35 * contradiction_penalty))
            kept_hypotheses.append(
                hypothesis.model_copy(
                    update={
                        "candidate_relevance_score": relevance_score,
                        "candidate_weight_multiplier": multiplier,
                        "fit_label": fit_label,
                        "why_included": why_included,
                    }
                )
            )
            kept_assessments.append(assessment)
        else:
            pruned_assessments.append(assessment)

    if not kept_hypotheses:
        fallback = sorted(proposed, key=lambda item: (item.relevance_score, item.support_count), reverse=True)[:3]
        fallback_slugs = {item.slug for item in fallback}
        for hypothesis in hypotheses:
            if hypothesis.slug not in fallback_slugs:
                continue
            assessment = next(item for item in proposed if item.slug == hypothesis.slug)
            kept_assessments.append(assessment.model_copy(update={"include": True, "prune_reason": None}))
            kept_hypotheses.append(
                hypothesis.model_copy(
                    update={
                        "candidate_relevance_score": max(assessment.relevance_score, 0.18),
                        "candidate_weight_multiplier": max(0.3, 0.45 + assessment.relevance_score),
                        "fit_label": assessment.fit_label,
                        "why_included": assessment.why_included,
                    }
                )
            )
        pruned_assessments = [item for item in pruned_assessments if item.slug not in fallback_slugs]

    return CandidateGenerationResult(
        syndrome_weights=syndrome_weights,
        dominant_syndromes=dominant_syndromes,
        proposed=proposed,
        kept=kept_assessments,
        pruned=pruned_assessments,
        final_hypotheses=kept_hypotheses,
    )
