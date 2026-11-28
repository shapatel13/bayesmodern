from __future__ import annotations

from pydantic import BaseModel

from core.models import ClinicalDecisionContext
from core.models import DiagnosisHypothesis
from evidence.integration import enrich_hypothesis_evidence
from evidence.lr_catalog import LR_CATALOG
from evidence.registry_loader import LREntry


class DiseaseProfile(BaseModel):
    slug: str
    name: str
    category: str
    prior: float
    dangerous: bool
    urgency_weight: float
    description: str

    def to_hypothesis(
        self,
        *,
        context: ClinicalDecisionContext | None = None,
        registry_entries: list[LREntry] | None = None,
    ) -> DiagnosisHypothesis:
        evidence_items = enrich_hypothesis_evidence(
            self.slug,
            LR_CATALOG.get(self.slug, []),
            context=context,
            registry_entries=registry_entries,
        )
        supporting = [item for item in evidence_items if item.lr.positive_lr >= 1.0]
        contradicting = [item for item in evidence_items if item.lr.positive_lr < 1.0]
        return DiagnosisHypothesis(
            slug=self.slug,
            name=self.name,
            category=self.category,
            prior=self.prior,
            dangerous=self.dangerous,
            urgency_weight=self.urgency_weight,
            supporting_findings=supporting,
            contradicting_findings=contradicting,
        )


DISEASE_PROFILES: dict[str, DiseaseProfile] = {
    "pe": DiseaseProfile(
        slug="pe",
        name="Pulmonary Embolism",
        category="vascular",
        prior=0.18,
        dangerous=True,
        urgency_weight=0.95,
        description="Acute thromboembolic disease with moderate-to-high short-term harm if missed.",
    ),
    "pneumonia": DiseaseProfile(
        slug="pneumonia",
        name="Community-Acquired Pneumonia",
        category="infectious",
        prior=0.24,
        dangerous=True,
        urgency_weight=0.55,
        description="Infectious parenchymal lung disease with urgency tied to oxygenation and sepsis context.",
    ),
    "heart_failure": DiseaseProfile(
        slug="heart_failure",
        name="Acute Decompensated Heart Failure",
        category="cardiovascular",
        prior=0.22,
        dangerous=True,
        urgency_weight=0.65,
        description="Cardiogenic congestion syndrome with meaningful resource and escalation implications.",
    ),
    "acs": DiseaseProfile(
        slug="acs",
        name="Acute Coronary Syndrome",
        category="cardiovascular",
        prior=0.16,
        dangerous=True,
        urgency_weight=0.9,
        description="Ischemic chest pain syndrome requiring prompt triage and serial reassessment.",
    ),
    "upper_gi_bleed": DiseaseProfile(
        slug="upper_gi_bleed",
        name="Upper Gastrointestinal Bleeding / Anticoagulant-Associated Hemorrhage",
        category="gastrointestinal",
        prior=0.09,
        dangerous=True,
        urgency_weight=0.95,
        description="Hemorrhagic gastrointestinal syndrome with anticoagulation-sensitive escalation and transfusion implications.",
    ),
    "hsv_encephalitis": DiseaseProfile(
        slug="hsv_encephalitis",
        name="HSV Encephalitis",
        category="neuroinfectious",
        prior=0.06,
        dangerous=True,
        urgency_weight=0.92,
        description="Temporal-lobe encephalitis where delayed treatment is harmful, but repeated appropriately timed negative PCR testing can rapidly lower posterior probability.",
    ),
    "non_hsv_temporal_encephalitis": DiseaseProfile(
        slug="non_hsv_temporal_encephalitis",
        name="Non-HSV Temporal-Lobe Encephalitis / Autoimmune Limbic Pattern",
        category="neurologic",
        prior=0.05,
        dangerous=True,
        urgency_weight=0.8,
        description="Temporal-lobe encephalitic syndrome where MRI may remain supportive but repeated negative HSV PCRs shift belief toward non-HSV etiologies.",
    ),
    "bacterial_meningitis": DiseaseProfile(
        slug="bacterial_meningitis",
        name="Bacterial Meningitis",
        category="neuroinfectious",
        prior=0.05,
        dangerous=True,
        urgency_weight=0.98,
        description="Acute CNS infection syndrome where fever, meningeal signs, neurologic change, and LP clarification can rapidly change management urgency.",
    ),
    "pyelonephritis_urosepsis": DiseaseProfile(
        slug="pyelonephritis_urosepsis",
        name="Pyelonephritis / Urosepsis",
        category="infectious_renal",
        prior=0.08,
        dangerous=True,
        urgency_weight=0.9,
        description="Urinary-tract source infection with renal involvement or distributive physiology, especially important in older or unstable patients.",
    ),
    "urinary_obstruction": DiseaseProfile(
        slug="urinary_obstruction",
        name="Post-renal Urinary Obstruction",
        category="renal",
        prior=0.06,
        dangerous=True,
        urgency_weight=0.72,
        description="Mechanical urinary outflow obstruction causing oliguria or AKI, often clarified by bladder or renal imaging.",
    ),
    "metabolic_encephalopathy": DiseaseProfile(
        slug="metabolic_encephalopathy",
        name="Metabolic / Electrolyte Encephalopathy",
        category="metabolic",
        prior=0.09,
        dangerous=True,
        urgency_weight=0.78,
        description="Diffuse encephalopathic syndrome driven by sodium, potassium, acid-base, osmolar, or renal metabolic disturbance rather than a focal structural lesion.",
    ),
    "iatrogenic_medication_toxicity": DiseaseProfile(
        slug="iatrogenic_medication_toxicity",
        name="Iatrogenic Medication / Toxicity Syndrome",
        category="tox",
        prior=0.05,
        dangerous=True,
        urgency_weight=0.7,
        description="Medication-related physiology such as nephrotoxin injury, ACEi/NSAID/diuretic interactions, or treatment toxicity materially contributing to the presentation.",
    ),
}


def _expansion_profiles() -> dict[str, DiseaseProfile]:
    from evidence.catalog_expansion import COMORBIDITY_ONLY, PROFILES

    return {
        slug: DiseaseProfile(slug=slug, name=name, category=category, prior=prior, dangerous=dangerous,
                             urgency_weight=urgency, description=description)
        for slug, (name, category, prior, dangerous, urgency, description) in PROFILES.items()
        if slug not in COMORBIDITY_ONLY
    }


DISEASE_PROFILES.update(_expansion_profiles())

# Development-only ablation hook: PRIORI_EXCLUDE_DX="slug1,slug2" drops diagnoses (used for leave-one-out on dev).
import os as _os  # noqa: E402

for _slug in filter(None, _os.getenv("PRIORI_EXCLUDE_DX", "").split(",")):
    DISEASE_PROFILES.pop(_slug.strip(), None)


def default_hypotheses(
    *,
    context: ClinicalDecisionContext | None = None,
    registry_entries: list[LREntry] | None = None,
) -> list[DiagnosisHypothesis]:
    return [
        profile.to_hypothesis(context=context, registry_entries=registry_entries)
        for profile in DISEASE_PROFILES.values()
    ]
