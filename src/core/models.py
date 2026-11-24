from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


SourceType = Literal["hard_coded", "llm_inferred", "user_supplied", "evidence_registry"]
UrgencyLevel = Literal["routine", "expedited", "urgent", "emergent"]
CalibrationState = Literal["confident", "moderately_uncertain", "fragile"]
FitLabel = Literal["strong_fit", "partial_fit", "weak_fit"]
ActionKind = Literal["supportive_action", "diagnostic_action", "escalation_step"]
ActionDisposition = Literal[
    "do_now",
    "reasonable_next_step",
    "consider_if_condition_worsens",
    "low_value_right_now",
    "potentially_harmful",
]


class ClinicalFinding(BaseModel):
    key: str
    label: str
    present: bool | None = None
    value: float | None = None
    units: str | None = None
    note: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_type: SourceType = "user_supplied"


class LikelihoodRatioRange(BaseModel):
    positive_lr: float = Field(gt=0)
    negative_lr: float = Field(gt=0)
    positive_lr_low: float | None = Field(default=None, gt=0)
    positive_lr_high: float | None = Field(default=None, gt=0)
    negative_lr_low: float | None = Field(default=None, gt=0)
    negative_lr_high: float | None = Field(default=None, gt=0)


class FindingContribution(BaseModel):
    finding_key: str
    label: str
    direction: Literal["for", "against", "neutral"]
    applied_lr: float
    rationale: str
    provenance_refs: list[str] = Field(default_factory=list)
    source_type: SourceType = "hard_coded"


class HypothesisEvidence(BaseModel):
    finding_key: str
    label: str
    lr: LikelihoodRatioRange
    rationale: str
    provenance_refs: list[str] = Field(default_factory=list)
    source_type: SourceType = "hard_coded"


class DiagnosisHypothesis(BaseModel):
    slug: str
    name: str
    category: str = "general"
    prior: float = Field(gt=0, lt=1)
    dangerous: bool = False
    urgency_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    supporting_findings: list[HypothesisEvidence] = Field(default_factory=list)
    contradicting_findings: list[HypothesisEvidence] = Field(default_factory=list)
    candidate_relevance_score: float = Field(default=1.0, ge=0.0, le=1.0)
    candidate_weight_multiplier: float = Field(default=1.0, ge=0.0)
    fit_label: FitLabel = "partial_fit"
    why_included: list[str] = Field(default_factory=list)


class DifferentialEntry(BaseModel):
    slug: str
    name: str
    category: str = "general"
    prior: float
    posterior: float
    interval_low: float
    interval_high: float
    evidence_for: list[FindingContribution]
    evidence_against: list[FindingContribution]
    symptom_coverage: float
    relevance_score: float = Field(default=1.0, ge=0.0, le=1.0)
    fit_label: FitLabel = "partial_fit"
    why_included: list[str] = Field(default_factory=list)
    explaining_away: list[str] = Field(default_factory=list)
    calibration_state: CalibrationState
    provenance_badges: list[str] = Field(default_factory=list)


class DifferentialResult(BaseModel):
    ranked: list[DifferentialEntry]
    posterior_mass_top3: float
    posterior_entropy: float = Field(default=0.0, ge=0.0)
    model_note: str
    # Posterior probability that the diagnosis is none of the ranked entries (None = closed-world mode).
    unlisted_mass: float | None = Field(default=None, ge=0.0, le=1.0)
    prior_source: str | None = None


class LatentStateDefinition(BaseModel):
    slug: str
    name: str
    category: str
    prior: float = Field(gt=0, lt=1)
    supporting_findings: list[HypothesisEvidence] = Field(default_factory=list)
    contradicting_findings: list[HypothesisEvidence] = Field(default_factory=list)
    description: str = ""


class MechanismStateEstimate(BaseModel):
    slug: str
    name: str
    category: str
    prior: float
    posterior: float
    interval_low: float
    interval_high: float
    evidence_for: list[FindingContribution]
    evidence_against: list[FindingContribution]
    confidence_state: CalibrationState
    provenance_badges: list[str] = Field(default_factory=list)


class MechanismStateResult(BaseModel):
    ranked: list[MechanismStateEstimate] = Field(default_factory=list)
    active_states: list[str] = Field(default_factory=list)
    mixed_physiology: bool = False
    summary: str = "Mechanism layer unavailable."
    model_note: str = ""


class CandidateTest(BaseModel):
    slug: str
    name: str
    target_diagnoses: list[str]
    diagnosis_lrs: dict[str, LikelihoodRatioRange]
    target_states: list[str] = Field(default_factory=list)
    state_lrs: dict[str, LikelihoodRatioRange] = Field(default_factory=dict)
    direct_cost: float = Field(ge=0)
    downstream_cost: float = Field(ge=0, default=0)
    invasiveness: float = Field(ge=0, le=1, default=0)
    radiation: float = Field(ge=0, le=1, default=0)
    nephrotoxicity: float = Field(ge=0, le=1, default=0)
    bleed_risk: float = Field(ge=0, le=1, default=0)
    logistic_burden: float = Field(ge=0, le=1, default=0)
    actionability: float = Field(ge=0, le=1, default=0.5)
    urgency_modifier: float = Field(ge=0.5, le=2.0, default=1.0)
    bedside: bool = False
    already_done: bool = False
    evidence_note: str | None = None
    mechanistic_note: str | None = None
    provenance_refs: list[str] = Field(default_factory=list)
    source_type: SourceType = "hard_coded"


class TestRecommendation(BaseModel):
    slug: str
    name: str
    score: float
    expected_information_gain: float
    expected_posterior_movement: float
    mechanistic_information_gain: float = 0.0
    expected_value_of_information: float = 0.0
    stewardship_score: float
    total_burden_score: float = 0.0
    value_per_burden: float = 0.0
    cost_fit: Literal[
        "high_value_low_burden",
        "reasonable_step_up",
        "expensive_but_justified",
        "poor_value_for_now",
    ] = "reasonable_step_up"
    cost_summary: str = ""
    dominated_by: str | None = None
    disposition: Literal["worth_it_now", "defer", "unnecessary", "already_answered"]
    discriminates_between: list[str]
    target_states: list[str] = Field(default_factory=list)
    rationale: str
    lr_plus: float
    lr_minus: float
    direct_cost: float = 0.0
    downstream_cost: float = 0.0
    risk_penalty: float = 0.0
    provenance_badges: list[str] = Field(default_factory=list)


class ExplanationBlock(BaseModel):
    title: str = ""
    summary: str = ""
    bullets: list[str] = Field(default_factory=list)


class CandidateAction(BaseModel):
    slug: str
    name: str
    kind: ActionKind
    category: str = "general"
    target_diagnoses: list[str] = Field(default_factory=list)
    target_states: list[str] = Field(default_factory=list)
    helps_states: dict[str, float] = Field(default_factory=dict)
    harms_states: dict[str, float] = Field(default_factory=dict)
    info_states: dict[str, float] = Field(default_factory=dict)
    direct_cost: float = Field(default=0.0, ge=0.0)
    burden: float = Field(default=0.2, ge=0.0, le=1.0)
    urgency_modifier: float = Field(default=1.0, ge=0.5, le=2.0)
    escalation: bool = False
    bedside: bool = False
    note: str = ""
    provenance_refs: list[str] = Field(default_factory=list)
    source_type: SourceType = "hard_coded"


class ActionRecommendation(BaseModel):
    slug: str
    name: str
    kind: ActionKind
    category: str = "general"
    disposition: ActionDisposition
    score: float = 0.0
    expected_benefit: float = 0.0
    expected_harm: float = 0.0
    information_value: float = 0.0
    burden: float = 0.0
    target_diagnoses: list[str] = Field(default_factory=list)
    target_states: list[str] = Field(default_factory=list)
    favored_because: list[str] = Field(default_factory=list)
    disfavored_because: list[str] = Field(default_factory=list)
    rationale: str = ""
    provenance_badges: list[str] = Field(default_factory=list)


class ActionTradeoff(BaseModel):
    slug: str
    name: str
    role: str
    benefit_summary: str
    harm_summary: str


class OntologyTrace(BaseModel):
    highlighted_nodes: list[str] = Field(default_factory=list)
    highlighted_edges: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ReassessmentDelta(BaseModel):
    available: bool = False
    from_label: str = "T0"
    to_label: str = "T1"
    summary: str = "No reassessment delta available."
    differential_shift: list[str] = Field(default_factory=list)
    mechanism_shift: list[str] = Field(default_factory=list)
    decision_shift: list[str] = Field(default_factory=list)
    action_shift: list[str] = Field(default_factory=list)
    tests_no_longer_needed: list[str] = Field(default_factory=list)
    new_tests_now_worthwhile: list[str] = Field(default_factory=list)


class ClinicalDecisionContext(BaseModel):
    case_id: str
    specialty: str = "general_internal_medicine"
    findings: list[ClinicalFinding] = Field(default_factory=list)
    completed_tests: list[str] = Field(default_factory=list)
    comorbidities: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    adverse_events: list[str] = Field(default_factory=list)
    symptoms_free_text: str | None = None
    age_years: int | None = Field(default=None, ge=0)
    pregnant: bool = False
    renal_impairment: bool = False
    hemodynamic_instability: bool = False
    critical_values_present: bool = False
    safety_mode: str = "conservative"


class ProbabilityInterval(BaseModel):
    mean: float
    low: float
    high: float


class TriageAssessment(BaseModel):
    urgency: UrgencyLevel
    reasons: list[str]
    admit_threshold_crossed: bool
    icu_threshold_crossed: bool


class TestRiskPenalty(BaseModel):
    total_penalty: float
    reasons: list[str]
