from __future__ import annotations

from core.models import CandidateTest, ClinicalDecisionContext, LikelihoodRatioRange
from evidence.integration import enrich_candidate_test
from evidence.registry_loader import LREntry


TEST_CATALOG: dict[str, CandidateTest] = {
    "ecg": CandidateTest(
        slug="ecg",
        name="12-lead ECG",
        target_diagnoses=["acs"],
        diagnosis_lrs={"acs": LikelihoodRatioRange(positive_lr=3.4, negative_lr=0.5)},
        target_states=["thrombotic_ischemic_tendency", "impaired_contractility"],
        state_lrs={
            "thrombotic_ischemic_tendency": LikelihoodRatioRange(positive_lr=2.8, negative_lr=0.72),
            "impaired_contractility": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.88),
        },
        direct_cost=15,
        downstream_cost=0,
        actionability=1.0,
        urgency_modifier=1.4,
        bedside=True,
        mechanistic_note="Helps distinguish ischemic injury and low-forward-flow cardiogenic physiology.",
        provenance_refs=["registry:acs_symptom_profile", "cost:starter_us_hospital"],
    ),
    "hs_troponin": CandidateTest(
        slug="hs_troponin",
        name="High-sensitivity troponin",
        target_diagnoses=["acs"],
        diagnosis_lrs={"acs": LikelihoodRatioRange(positive_lr=4.5, negative_lr=0.4)},
        target_states=["thrombotic_ischemic_tendency", "impaired_contractility"],
        state_lrs={
            "thrombotic_ischemic_tendency": LikelihoodRatioRange(positive_lr=3.3, negative_lr=0.7),
            "impaired_contractility": LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.82),
        },
        direct_cost=45,
        downstream_cost=120,
        actionability=0.95,
        bedside=True,
        mechanistic_note="Troponin delta refines ischemic injury and secondary pump-failure hypotheses.",
        provenance_refs=["registry:acs_symptom_profile", "cost:starter_us_hospital"],
    ),
    "d_dimer": CandidateTest(
        slug="d_dimer",
        name="D-dimer",
        target_diagnoses=["pe"],
        diagnosis_lrs={"pe": LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.2)},
        target_states=["thrombotic_ischemic_tendency", "obstructive_physiology"],
        state_lrs={
            "thrombotic_ischemic_tendency": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.76),
            "obstructive_physiology": LikelihoodRatioRange(positive_lr=1.55, negative_lr=0.82),
        },
        direct_cost=40,
        downstream_cost=0,
        actionability=0.7,
        bedside=True,
        mechanistic_note="Useful when thrombotic or obstructive physiology is plausible and bleeding risk is low.",
        provenance_refs=["study:d_dimer_pe", "cost:starter_us_hospital"],
    ),
    "cta_pe": CandidateTest(
        slug="cta_pe",
        name="CT Pulmonary Angiography",
        target_diagnoses=["pe"],
        diagnosis_lrs={"pe": LikelihoodRatioRange(positive_lr=8.0, negative_lr=0.1)},
        target_states=["obstructive_physiology", "thrombotic_ischemic_tendency"],
        state_lrs={
            "obstructive_physiology": LikelihoodRatioRange(positive_lr=4.8, negative_lr=0.45),
            "thrombotic_ischemic_tendency": LikelihoodRatioRange(positive_lr=2.5, negative_lr=0.7),
        },
        direct_cost=850,
        downstream_cost=300,
        radiation=0.6,
        nephrotoxicity=0.35,
        actionability=0.95,
        mechanistic_note="High-yield structural clarification for obstructive pulmonary vascular physiology.",
        provenance_refs=["study:cta_pe", "cost:starter_us_hospital", "risk:contrast_ckd"],
    ),
    "cxr": CandidateTest(
        slug="cxr",
        name="Chest Radiograph",
        target_diagnoses=["pneumonia", "heart_failure"],
        diagnosis_lrs={
            "pneumonia": LikelihoodRatioRange(positive_lr=3.0, negative_lr=0.4),
            "heart_failure": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.7),
        },
        target_states=["venous_congestion", "distributive_physiology"],
        state_lrs={
            "venous_congestion": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.78),
            "distributive_physiology": LikelihoodRatioRange(positive_lr=1.4, negative_lr=0.88),
        },
        direct_cost=120,
        downstream_cost=0,
        radiation=0.15,
        actionability=0.75,
        mechanistic_note="Helps separate edema/congestion from focal infectious or inflammatory lung involvement.",
        provenance_refs=["study:cxr_pneumonia", "cost:starter_us_hospital"],
    ),
    "bnp": CandidateTest(
        slug="bnp",
        name="BNP",
        target_diagnoses=["heart_failure"],
        diagnosis_lrs={"heart_failure": LikelihoodRatioRange(positive_lr=3.1, negative_lr=0.3)},
        target_states=["venous_congestion", "fluid_intolerance", "impaired_contractility"],
        state_lrs={
            "venous_congestion": LikelihoodRatioRange(positive_lr=2.5, negative_lr=0.62),
            "fluid_intolerance": LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.7),
            "impaired_contractility": LikelihoodRatioRange(positive_lr=1.6, negative_lr=0.84),
        },
        direct_cost=90,
        downstream_cost=0,
        actionability=0.8,
        bedside=True,
        mechanistic_note="Improves confidence in congestion-dominant and fluid-intolerant physiology.",
        provenance_refs=["study:bnp_hf", "cost:starter_us_hospital"],
    ),
    "cbc": CandidateTest(
        slug="cbc",
        name="Complete blood count",
        target_diagnoses=["upper_gi_bleed"],
        diagnosis_lrs={"upper_gi_bleed": LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.75)},
        target_states=["hemorrhagic_tendency_active_blood_loss", "low_effective_arterial_volume"],
        state_lrs={
            "hemorrhagic_tendency_active_blood_loss": LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.82),
            "low_effective_arterial_volume": LikelihoodRatioRange(positive_lr=1.55, negative_lr=0.9),
        },
        direct_cost=20,
        downstream_cost=40,
        actionability=1.0,
        urgency_modifier=1.55,
        bedside=True,
        mechanistic_note="Hemoglobin trajectory helps quantify active blood loss and preload depletion.",
        provenance_refs=["study:cbc_gi_bleed", "cost:starter_us_hospital"],
    ),
    "pt_inr": CandidateTest(
        slug="pt_inr",
        name="PT/INR",
        target_diagnoses=["upper_gi_bleed"],
        diagnosis_lrs={"upper_gi_bleed": LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.82)},
        target_states=["hemorrhagic_tendency_active_blood_loss", "medication_toxicity_effect"],
        state_lrs={
            "hemorrhagic_tendency_active_blood_loss": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.9),
            "medication_toxicity_effect": LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.8),
        },
        direct_cost=18,
        downstream_cost=60,
        actionability=1.0,
        urgency_modifier=1.6,
        bedside=True,
        mechanistic_note="Clarifies whether anticoagulation toxicity is amplifying hemorrhagic physiology.",
        provenance_refs=["study:warfarin_bleeding", "cost:starter_us_hospital"],
    ),
    "type_screen": CandidateTest(
        slug="type_screen",
        name="Type and screen",
        target_diagnoses=["upper_gi_bleed"],
        diagnosis_lrs={"upper_gi_bleed": LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.95)},
        target_states=["hemorrhagic_tendency_active_blood_loss"],
        state_lrs={"hemorrhagic_tendency_active_blood_loss": LikelihoodRatioRange(positive_lr=1.45, negative_lr=0.98)},
        direct_cost=85,
        downstream_cost=120,
        actionability=1.0,
        urgency_modifier=1.7,
        bedside=True,
        mechanistic_note="Actionability is high when blood-loss physiology may require transfusion support.",
        provenance_refs=["study:warfarin_bleeding", "cost:starter_us_hospital"],
    ),
    "upper_endoscopy": CandidateTest(
        slug="upper_endoscopy",
        name="Upper endoscopy",
        target_diagnoses=["upper_gi_bleed"],
        diagnosis_lrs={"upper_gi_bleed": LikelihoodRatioRange(positive_lr=6.5, negative_lr=0.28)},
        target_states=["hemorrhagic_tendency_active_blood_loss", "medication_toxicity_effect"],
        state_lrs={
            "hemorrhagic_tendency_active_blood_loss": LikelihoodRatioRange(positive_lr=3.8, negative_lr=0.55),
            "medication_toxicity_effect": LikelihoodRatioRange(positive_lr=1.35, negative_lr=0.95),
        },
        direct_cost=2200,
        downstream_cost=450,
        invasiveness=0.45,
        bleed_risk=0.2,
        logistic_burden=0.35,
        actionability=1.0,
        urgency_modifier=1.45,
        mechanistic_note="Definitive structural clarification for active upper GI bleeding physiology.",
        provenance_refs=["registry:upper_gi_bleed_profile", "cost:starter_us_hospital"],
    ),
    "bedside_echo": CandidateTest(
        slug="bedside_echo",
        name="Bedside echocardiography",
        target_diagnoses=["heart_failure", "acs", "pe"],
        diagnosis_lrs={
            "heart_failure": LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.62),
            "acs": LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.9),
            "pe": LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.88),
        },
        target_states=["impaired_contractility", "venous_congestion", "obstructive_physiology", "fluid_intolerance"],
        state_lrs={
            "impaired_contractility": LikelihoodRatioRange(positive_lr=3.1, negative_lr=0.64),
            "venous_congestion": LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.82),
            "obstructive_physiology": LikelihoodRatioRange(positive_lr=2.3, negative_lr=0.8),
            "fluid_intolerance": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.86),
        },
        direct_cost=240,
        downstream_cost=80,
        actionability=0.95,
        urgency_modifier=1.35,
        bedside=True,
        mechanistic_note="High-yield bedside clarification of pump failure, congestion, and obstructive physiology.",
        provenance_refs=["mechanism:starter_registry", "cost:starter_us_hospital"],
    ),
    "plr_lvot_vti": CandidateTest(
        slug="plr_lvot_vti",
        name="PLR with LVOT VTI assessment",
        target_diagnoses=[],
        diagnosis_lrs={},
        target_states=["fluid_responsiveness", "fluid_intolerance", "low_effective_arterial_volume", "venous_congestion"],
        state_lrs={
            "fluid_responsiveness": LikelihoodRatioRange(positive_lr=3.0, negative_lr=0.58),
            "fluid_intolerance": LikelihoodRatioRange(positive_lr=0.58, negative_lr=1.45),
            "low_effective_arterial_volume": LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.74),
            "venous_congestion": LikelihoodRatioRange(positive_lr=0.72, negative_lr=1.18),
        },
        direct_cost=85,
        downstream_cost=20,
        actionability=0.92,
        urgency_modifier=1.25,
        bedside=True,
        mechanistic_note="Clarifies whether preload augmentation is likely to help or harm.",
        provenance_refs=["mechanism:starter_registry", "cost:starter_us_hospital"],
    ),
    "repeat_hemoglobin": CandidateTest(
        slug="repeat_hemoglobin",
        name="Repeat hemoglobin trend",
        target_diagnoses=["upper_gi_bleed"],
        diagnosis_lrs={"upper_gi_bleed": LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.85)},
        target_states=["hemorrhagic_tendency_active_blood_loss", "low_effective_arterial_volume"],
        state_lrs={
            "hemorrhagic_tendency_active_blood_loss": LikelihoodRatioRange(positive_lr=2.5, negative_lr=0.78),
            "low_effective_arterial_volume": LikelihoodRatioRange(positive_lr=1.65, negative_lr=0.9),
        },
        direct_cost=18,
        downstream_cost=30,
        actionability=0.92,
        urgency_modifier=1.4,
        bedside=True,
        mechanistic_note="Dynamic hemoglobin change is useful when ongoing blood loss remains uncertain.",
        provenance_refs=["mechanism:starter_registry", "cost:starter_us_hospital"],
    ),
    "repeat_hsv_pcr_csf": CandidateTest(
        slug="repeat_hsv_pcr_csf",
        name="Repeat CSF HSV PCR",
        target_diagnoses=["hsv_encephalitis"],
        diagnosis_lrs={"hsv_encephalitis": LikelihoodRatioRange(positive_lr=10.0, negative_lr=0.25)},
        direct_cost=210,
        downstream_cost=120,
        invasiveness=0.4,
        logistic_burden=0.25,
        actionability=0.88,
        urgency_modifier=1.2,
        mechanistic_note="A repeat CSF HSV PCR is most useful when timing or early sampling limits confidence in a prior negative result.",
        provenance_refs=["estimate:hsv_repeat_pcr_partial_dependence", "cost:starter_us_hospital"],
    ),
    "csf_autoimmune_panel": CandidateTest(
        slug="csf_autoimmune_panel",
        name="CSF autoimmune encephalitis panel",
        target_diagnoses=["non_hsv_temporal_encephalitis"],
        diagnosis_lrs={"non_hsv_temporal_encephalitis": LikelihoodRatioRange(positive_lr=3.0, negative_lr=0.78)},
        direct_cost=640,
        downstream_cost=240,
        logistic_burden=0.45,
        actionability=0.7,
        urgency_modifier=1.05,
        mechanistic_note="Useful when a temporal-limbic syndrome persists while HSV-specific evidence weakens.",
        provenance_refs=["estimate:non_hsv_temporal_mri_support", "cost:starter_us_hospital"],
    ),
    "repeat_creatinine": CandidateTest(
        slug="repeat_creatinine",
        name="Repeat creatinine / renal toxicity reassessment",
        target_diagnoses=[],
        diagnosis_lrs={},
        target_states=["medication_toxicity_effect"],
        state_lrs={"medication_toxicity_effect": LikelihoodRatioRange(positive_lr=2.4, negative_lr=0.84)},
        direct_cost=18,
        downstream_cost=40,
        actionability=0.95,
        urgency_modifier=1.15,
        bedside=True,
        mechanistic_note="Renal trend monitoring is high-value when treatment toxicity may now outweigh residual benefit.",
        provenance_refs=["mechanism:starter_registry", "cost:starter_us_hospital"],
    ),
    "lumbar_puncture": CandidateTest(
        slug="lumbar_puncture",
        name="Lumbar puncture",
        target_diagnoses=["bacterial_meningitis", "hsv_encephalitis", "non_hsv_temporal_encephalitis"],
        diagnosis_lrs={
            "bacterial_meningitis": LikelihoodRatioRange(positive_lr=4.5, negative_lr=0.22),
            "hsv_encephalitis": LikelihoodRatioRange(positive_lr=2.4, negative_lr=0.55),
            "non_hsv_temporal_encephalitis": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.72),
        },
        direct_cost=280,
        downstream_cost=140,
        invasiveness=0.35,
        logistic_burden=0.22,
        bleed_risk=0.18,
        actionability=0.95,
        urgency_modifier=1.35,
        mechanistic_note="High-yield CNS infectious and inflammatory clarification when neurologic triggers are present.",
        provenance_refs=["estimate:bacterial_meningitis_meningeal_signs", "cost:starter_us_hospital"],
    ),
    "blood_cultures": CandidateTest(
        slug="blood_cultures",
        name="Blood cultures",
        target_diagnoses=["pneumonia", "pyelonephritis_urosepsis", "bacterial_meningitis"],
        diagnosis_lrs={
            "pneumonia": LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.92),
            "pyelonephritis_urosepsis": LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.85),
            "bacterial_meningitis": LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.9),
        },
        target_states=["distributive_physiology"],
        state_lrs={"distributive_physiology": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.9)},
        direct_cost=55,
        downstream_cost=40,
        actionability=0.88,
        urgency_modifier=1.18,
        bedside=True,
        mechanistic_note="Helps confirm a high-acuity infectious branch and improve pathogen-directed management.",
        provenance_refs=["cost:starter_us_hospital"],
    ),
    "urinalysis": CandidateTest(
        slug="urinalysis",
        name="Urinalysis with microscopy",
        target_diagnoses=["pyelonephritis_urosepsis", "urinary_obstruction"],
        diagnosis_lrs={
            "pyelonephritis_urosepsis": LikelihoodRatioRange(positive_lr=3.2, negative_lr=0.38),
            "urinary_obstruction": LikelihoodRatioRange(positive_lr=1.3, negative_lr=0.92),
        },
        target_states=["post_renal_obstruction"],
        state_lrs={"post_renal_obstruction": LikelihoodRatioRange(positive_lr=1.4, negative_lr=0.9)},
        direct_cost=22,
        downstream_cost=30,
        actionability=0.92,
        urgency_modifier=1.08,
        bedside=True,
        mechanistic_note="Low-cost urinary clarification for infection, sediment, and retention-related renal injury.",
        provenance_refs=["cost:starter_us_hospital"],
    ),
    "renal_bladder_ultrasound": CandidateTest(
        slug="renal_bladder_ultrasound",
        name="Renal / bladder ultrasound",
        target_diagnoses=["urinary_obstruction"],
        diagnosis_lrs={"urinary_obstruction": LikelihoodRatioRange(positive_lr=4.0, negative_lr=0.3)},
        target_states=["post_renal_obstruction"],
        state_lrs={"post_renal_obstruction": LikelihoodRatioRange(positive_lr=3.4, negative_lr=0.45)},
        direct_cost=180,
        downstream_cost=40,
        actionability=0.9,
        urgency_modifier=1.18,
        bedside=True,
        mechanistic_note="Best structural clarifier when retention or post-renal obstruction is plausible.",
        provenance_refs=["cost:starter_us_hospital"],
    ),
    "basic_metabolic_panel": CandidateTest(
        slug="basic_metabolic_panel",
        name="Repeat basic metabolic panel",
        target_diagnoses=["metabolic_encephalopathy", "iatrogenic_medication_toxicity"],
        diagnosis_lrs={
            "metabolic_encephalopathy": LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.7),
            "iatrogenic_medication_toxicity": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.84),
        },
        target_states=["metabolic_derangement", "medication_toxicity_effect"],
        state_lrs={
            "metabolic_derangement": LikelihoodRatioRange(positive_lr=2.5, negative_lr=0.68),
            "medication_toxicity_effect": LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.88),
        },
        direct_cost=18,
        downstream_cost=20,
        actionability=0.95,
        urgency_modifier=1.15,
        bedside=True,
        mechanistic_note="Trend electrolytes, bicarbonate, and renal function when metabolic or medication-driven physiology is active.",
        provenance_refs=["cost:starter_us_hospital"],
    ),
}



def _apply_chargemaster_prices(catalog: dict[str, CandidateTest]) -> dict[str, CandidateTest]:
    """Replace hand-entered direct costs with chargemaster prices (median gross charge per CPT, as SDBench bills).

    The engine then optimizes against the same prices it is evaluated on. Falls back to the hand-entered costs
    if the committed price snapshot is missing.
    """
    try:
        from evidence.pricing import default_price_snapshot

        snapshot = default_price_snapshot()
    except (FileNotFoundError, KeyError, ValueError):
        return catalog
    priced = {}
    for slug, test in catalog.items():
        price = snapshot.priorix_test_cost(slug)
        if price is None:
            priced[slug] = test
            continue
        refs = [ref for ref in test.provenance_refs if ref != "cost:starter_us_hospital"]
        priced[slug] = test.model_copy(
            update={"direct_cost": round(price, 2), "provenance_refs": [*refs, "cost:kp_wa_chargemaster_gross"]}
        )
    return priced


TEST_CATALOG = _apply_chargemaster_prices(TEST_CATALOG)


def _apply_sourced_test_lrs(catalog: dict[str, CandidateTest]) -> dict[str, CandidateTest]:
    """Test-level LRs from published sensitivity / specificity (evidence/lr_sources.py)."""
    from core.models import LikelihoodRatioRange
    from evidence.lr_sources import SOURCED_LRS

    for src in SOURCED_LRS:
        if not src.finding_key.startswith("test:"):
            continue
        slug = src.finding_key.split(":", 1)[1]
        test = catalog.get(slug)
        if test is None:
            continue
        lr_pos, lr_neg = src.lrs()
        old = test.diagnosis_lrs.get(src.diagnosis)
        lrs = dict(test.diagnosis_lrs)
        lrs[src.diagnosis] = LikelihoodRatioRange(
            positive_lr=round(lr_pos if lr_pos is not None else old.positive_lr, 4),
            negative_lr=round(lr_neg if lr_neg is not None else old.negative_lr, 4),
            positive_lr_low=(src.lr_pos_ci or (None, None))[0], positive_lr_high=(src.lr_pos_ci or (None, None))[1],
            negative_lr_low=(src.lr_neg_ci or (None, None))[0], negative_lr_high=(src.lr_neg_ci or (None, None))[1],
        )
        catalog[slug] = test.model_copy(update={
            "diagnosis_lrs": lrs, "provenance_refs": [*test.provenance_refs, f"sourced:pmid:{src.pmid}"]})
    return catalog


TEST_CATALOG = _apply_sourced_test_lrs(TEST_CATALOG)


def default_test_catalog(
    *,
    context: ClinicalDecisionContext | None = None,
    registry_entries: list[LREntry] | None = None,
) -> list[CandidateTest]:
    return [
        enrich_candidate_test(candidate, context=context, registry_entries=registry_entries)
        for candidate in TEST_CATALOG.values()
    ]
