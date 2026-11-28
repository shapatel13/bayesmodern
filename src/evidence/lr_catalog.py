from __future__ import annotations

from core.models import HypothesisEvidence, LikelihoodRatioRange


LR_CATALOG: dict[str, list[HypothesisEvidence]] = {
    "pe": [
        HypothesisEvidence(
            finding_key="dyspnea",
            label="Dyspnea",
            lr=LikelihoodRatioRange(positive_lr=1.4, negative_lr=0.88, positive_lr_low=1.1, positive_lr_high=1.8),
            rationale="Dyspnea is common but non-specific support for clinically meaningful PE.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="pleuritic_chest_pain",
            label="Pleuritic chest pain",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.8, positive_lr_low=1.2, positive_lr_high=2.4),
            rationale="Pleuritic pain increases suspicion for thromboembolic pleural irritation.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="tachycardia",
            label="Tachycardia",
            lr=LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.7, positive_lr_low=1.1, positive_lr_high=2.3),
            rationale="Tachycardia is supportive but non-specific in PE suspicion.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="hypoxemia",
            label="Hypoxemia",
            lr=LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.6, positive_lr_low=1.3, positive_lr_high=2.8),
            rationale="Gas exchange impairment supports clinically meaningful PE.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="hemoptysis",
            label="Hemoptysis",
            lr=LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.88, positive_lr_low=1.3, positive_lr_high=2.8),
            rationale="Hemoptysis modestly increases suspicion for pulmonary embolism in the right clinical context.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="unilateral_calf_symptoms",
            label="Unilateral calf symptoms",
            lr=LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.76, positive_lr_low=1.8, positive_lr_high=3.5),
            rationale="Unilateral calf swelling or tenderness supports a venous thromboembolic source.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="d_dimer_elevated",
            label="Elevated D-dimer",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.7, positive_lr_low=1.2, positive_lr_high=2.4),
            rationale="Markedly elevated D-dimer supports thromboembolic disease but remains non-specific.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="rv_strain",
            label="RV strain",
            lr=LikelihoodRatioRange(positive_lr=3.2, negative_lr=0.65, positive_lr_low=2.2, positive_lr_high=4.3),
            rationale="RV strain materially supports an acute pulmonary vascular obstructive process.",
            provenance_refs=["rule:wells_pe", "mechanism:starter_registry"],
        ),
        HypothesisEvidence(
            finding_key="ct_pulmonary_embolism",
            label="CT pulmonary angiogram positive for PE",
            # PIOPED II (Stein PD et al., NEJM 2006;354:2317-27), CTA alone: sensitivity 83%, specificity 96%.
            # LR+ = 0.83/0.04 ~ 21, LR- = 0.17/0.96 ~ 0.18; ranges span the reported sensitivity/specificity CIs.
            lr=LikelihoodRatioRange(
                positive_lr=20.8,
                negative_lr=0.18,
                positive_lr_low=11.0,
                positive_lr_high=30.0,
                negative_lr_low=0.11,
                negative_lr_high=0.26,
            ),
            rationale="A CT pulmonary angiogram showing filling defects is the reference imaging test for PE; a "
            "negative CTPA substantially lowers, but does not exclude, PE.",
            provenance_refs=["sourced:pmid:16738268"],  # PIOPED II, CTA alone: sens 83%, spec 96% (verified)
        ),
        HypothesisEvidence(
            finding_key="hemodynamic_instability",
            label="Hemodynamic instability",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.82, positive_lr_low=1.2, positive_lr_high=2.5),
            rationale="Instability raises concern for high-risk PE when paired with compatible symptoms.",
            provenance_refs=["rule:wells_pe"],
        ),
        HypothesisEvidence(
            finding_key="fever",
            label="Fever",
            lr=LikelihoodRatioRange(positive_lr=0.7, negative_lr=1.1, positive_lr_low=0.5, positive_lr_high=0.9),
            rationale="Fever modestly lowers PE likelihood relative to infectious alternatives.",
            provenance_refs=["rule:wells_pe"],
        ),
    ],
    "pneumonia": [
        HypothesisEvidence(
            finding_key="dyspnea",
            label="Dyspnea",
            lr=LikelihoodRatioRange(positive_lr=1.4, negative_lr=0.92, positive_lr_low=1.1, positive_lr_high=1.8),
            rationale="Dyspnea provides modest support for clinically significant pneumonia.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="fever",
            label="Fever",
            lr=LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.5, positive_lr_low=1.5, positive_lr_high=2.8),
            rationale="Fever materially increases the likelihood of lower respiratory infection.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="crackles",
            label="Focal crackles",
            lr=LikelihoodRatioRange(positive_lr=2.5, negative_lr=0.7, positive_lr_low=1.8, positive_lr_high=3.3),
            rationale="Focal auscultatory findings support parenchymal involvement.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="purulent_sputum",
            label="Purulent sputum",
            lr=LikelihoodRatioRange(positive_lr=1.9, negative_lr=0.8, positive_lr_low=1.3, positive_lr_high=2.6),
            rationale="Purulent sputum increases the likelihood of bacterial pneumonia.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="lung_opacity",
            label="Lung opacity or consolidation",
            lr=LikelihoodRatioRange(positive_lr=3.8, negative_lr=0.52, positive_lr_low=2.8, positive_lr_high=5.0),
            rationale="A new focal opacity or consolidation is strong supportive evidence for pneumonia.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="pleural_effusion",
            label="Pleural effusion",
            lr=LikelihoodRatioRange(positive_lr=1.3, negative_lr=0.96, positive_lr_low=1.0, positive_lr_high=1.7),
            rationale="A small pleural effusion can accompany pneumonia but is only weakly supportive.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="leukocytosis",
            label="Leukocytosis",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.82, positive_lr_low=1.3, positive_lr_high=2.3),
            rationale="Leukocytosis adds moderate infectious support for pneumonia.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
        HypothesisEvidence(
            finding_key="hypoxemia",
            label="Hypoxemia",
            lr=LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.82, positive_lr_low=1.1, positive_lr_high=2.0),
            rationale="Hypoxemia supports clinically significant lower respiratory infection.",
            provenance_refs=["study:cxr_pneumonia"],
        ),
    ],
    "heart_failure": [
        HypothesisEvidence(
            finding_key="dyspnea",
            label="Dyspnea",
            lr=LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.86, positive_lr_low=1.2, positive_lr_high=1.9),
            rationale="Dyspnea is supportive but not specific for acute decompensated heart failure.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="orthopnea",
            label="Orthopnea",
            lr=LikelihoodRatioRange(positive_lr=2.7, negative_lr=0.5, positive_lr_low=1.9, positive_lr_high=3.6),
            rationale="Orthopnea favors cardiogenic pulmonary congestion.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="crackles",
            label="Diffuse crackles",
            lr=LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.7, positive_lr_low=1.3, positive_lr_high=2.8),
            rationale="Pulmonary edema physiology often presents with crackles.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="leg_edema",
            label="Leg edema",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.8, positive_lr_low=1.2, positive_lr_high=2.5),
            rationale="Peripheral edema adds support for systemic congestion.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="elevated_jvp",
            label="Elevated JVP",
            lr=LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.68, positive_lr_low=1.8, positive_lr_high=3.5),
            rationale="Elevated JVP strongly supports venous congestion from heart failure physiology.",
            provenance_refs=["study:bnp_hf", "mechanism:starter_registry"],
        ),
        HypothesisEvidence(
            finding_key="bnp_elevated",
            label="Elevated BNP/NT-proBNP",
            lr=LikelihoodRatioRange(positive_lr=3.2, negative_lr=0.45, positive_lr_low=2.2, positive_lr_high=4.4),
            rationale="Elevated natriuretic peptides support congestion and heart failure physiology.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="pleural_effusion",
            label="Pleural effusion",
            lr=LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.86, positive_lr_low=1.2, positive_lr_high=2.2),
            rationale="Pleural effusions are supportive of volume overload in the right cardiopulmonary context.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="cardiomegaly",
            label="Cardiomegaly",
            lr=LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.82, positive_lr_low=1.6, positive_lr_high=2.9),
            rationale="Cardiomegaly adds support for chronic or acute heart failure physiology.",
            provenance_refs=["study:bnp_hf"],
        ),
        HypothesisEvidence(
            finding_key="reduced_ef",
            label="Reduced ejection fraction",
            lr=LikelihoodRatioRange(positive_lr=3.8, negative_lr=0.6, positive_lr_low=2.6, positive_lr_high=5.0),
            rationale="Reduced EF materially supports a heart failure syndrome driven by impaired contractility.",
            provenance_refs=["mechanism:starter_registry"],
        ),
    ],
    "acs": [
        HypothesisEvidence(
            finding_key="pressure_chest_pain",
            label="Pressure-like chest pain",
            lr=LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.7, positive_lr_low=1.5, positive_lr_high=2.9),
            rationale="Pressure-like chest discomfort supports ischemic chest pain.",
            provenance_refs=["registry:acs_symptom_profile"],
        ),
        HypothesisEvidence(
            finding_key="diaphoresis",
            label="Diaphoresis",
            lr=LikelihoodRatioRange(positive_lr=1.9, negative_lr=0.8, positive_lr_low=1.3, positive_lr_high=2.5),
            rationale="Diaphoresis increases concern for high-risk ischemic chest pain in the right context.",
            provenance_refs=["registry:acs_symptom_profile"],
        ),
        HypothesisEvidence(
            finding_key="pain_radiation",
            label="Radiation to arm or jaw",
            lr=LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.8, positive_lr_low=1.4, positive_lr_high=2.8),
            rationale="Pain radiation to arm or jaw favors ischemic chest pain over pulmonary causes.",
            provenance_refs=["registry:acs_symptom_profile"],
        ),
        HypothesisEvidence(
            finding_key="troponin_positive",
            label="Positive troponin",
            lr=LikelihoodRatioRange(positive_lr=4.5, negative_lr=0.4, positive_lr_low=3.0, positive_lr_high=6.0),
            rationale="Troponin elevation strongly supports myocardial injury etiologies.",
            provenance_refs=["registry:acs_symptom_profile"],
        ),
        HypothesisEvidence(
            finding_key="ecg_ischemia",
            label="Ischemic ECG changes",
            lr=LikelihoodRatioRange(positive_lr=3.6, negative_lr=0.55, positive_lr_low=2.4, positive_lr_high=4.8),
            rationale="Ischemic ECG changes materially increase the likelihood of ACS.",
            provenance_refs=["registry:acs_symptom_profile"],
        ),
        HypothesisEvidence(
            finding_key="hemodynamic_instability",
            label="Hemodynamic instability",
            lr=LikelihoodRatioRange(positive_lr=1.75, negative_lr=0.86, positive_lr_low=1.2, positive_lr_high=2.3),
            rationale="Instability raises concern for high-acuity ACS in the right symptom context.",
            provenance_refs=["registry:acs_symptom_profile"],
        ),
    ],
    "upper_gi_bleed": [
        HypothesisEvidence(
            finding_key="active_gi_bleeding",
            label="Active gastrointestinal bleeding",
            lr=LikelihoodRatioRange(positive_lr=4.0, negative_lr=0.6, positive_lr_low=2.8, positive_lr_high=5.6),
            rationale="Explicit gastrointestinal bleeding language strongly supports an active GI hemorrhage pathway.",
            provenance_refs=["registry:upper_gi_bleed_profile"],
        ),
        HypothesisEvidence(
            finding_key="melena",
            label="Melena",
            lr=LikelihoodRatioRange(positive_lr=5.5, negative_lr=0.55, positive_lr_low=3.8, positive_lr_high=7.2),
            rationale="Melena is a high-yield supportive finding for upper gastrointestinal bleeding.",
            provenance_refs=["registry:upper_gi_bleed_profile"],
        ),
        HypothesisEvidence(
            finding_key="symptomatic_anemia",
            label="Symptomatic anemia",
            lr=LikelihoodRatioRange(positive_lr=2.4, negative_lr=0.75, positive_lr_low=1.6, positive_lr_high=3.1),
            rationale="Symptomatic anemia increases concern for clinically significant blood loss and severity.",
            provenance_refs=["study:cbc_gi_bleed"],
        ),
        HypothesisEvidence(
            finding_key="low_hemoglobin",
            label="Low hemoglobin",
            lr=LikelihoodRatioRange(positive_lr=2.0, negative_lr=0.82, positive_lr_low=1.4, positive_lr_high=2.6),
            rationale="Measured low hemoglobin supports clinically relevant blood loss.",
            provenance_refs=["study:cbc_gi_bleed"],
        ),
        HypothesisEvidence(
            finding_key="severe_anemia",
            label="Severe anemia",
            lr=LikelihoodRatioRange(positive_lr=2.8, negative_lr=0.74, positive_lr_low=2.0, positive_lr_high=3.6),
            rationale="Severe anemia strongly supports significant hemorrhagic burden.",
            provenance_refs=["study:cbc_gi_bleed"],
        ),
        HypothesisEvidence(
            finding_key="anticoagulated",
            label="On anticoagulation",
            lr=LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.8, positive_lr_low=1.4, positive_lr_high=2.8),
            rationale="Active anticoagulation raises the likelihood that ongoing bleeding reflects anticoagulant-associated hemorrhage.",
            provenance_refs=["study:warfarin_bleeding"],
        ),
        HypothesisEvidence(
            finding_key="supratherapeutic_inr",
            label="Supratherapeutic INR",
            lr=LikelihoodRatioRange(positive_lr=2.7, negative_lr=0.82, positive_lr_low=1.8, positive_lr_high=3.6),
            rationale="Supratherapeutic INR increases concern for anticoagulant-amplified hemorrhage.",
            provenance_refs=["study:warfarin_bleeding"],
        ),
        HypothesisEvidence(
            finding_key="pressure_chest_pain",
            label="Pressure-like chest pain",
            lr=LikelihoodRatioRange(positive_lr=0.55, negative_lr=1.05, positive_lr_low=0.35, positive_lr_high=0.8),
            rationale="Primary ischemic chest pain symptoms make GI bleeding a less likely lead explanation.",
            provenance_refs=["registry:upper_gi_bleed_profile"],
        ),
        HypothesisEvidence(
            finding_key="pleuritic_chest_pain",
            label="Pleuritic chest pain",
            lr=LikelihoodRatioRange(positive_lr=0.6, negative_lr=1.02, positive_lr_low=0.4, positive_lr_high=0.85),
            rationale="Pleuritic pain shifts attention toward pulmonary causes over GI hemorrhage.",
            provenance_refs=["registry:upper_gi_bleed_profile"],
        ),
    ],
    "hsv_encephalitis": [
        HypothesisEvidence(
            finding_key="altered_mental_status",
            label="Altered mental status",
            lr=LikelihoodRatioRange(positive_lr=1.4, negative_lr=0.96, positive_lr_low=1.1, positive_lr_high=1.8),
            rationale="Altered mental status supports an encephalitic process but is not HSV-specific.",
            provenance_refs=["estimate:hsv_encephalitis_mental_status"],
        ),
        HypothesisEvidence(
            finding_key="temporal_lobe_mri_pattern",
            label="Temporal-lobe MRI encephalitis pattern",
            lr=LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.86, positive_lr_low=2.0, positive_lr_high=3.2),
            rationale="Mesial temporal MRI signal provides moderate positive support for HSV encephalitis, but the pattern is not specific enough to be definitive.",
            provenance_refs=["estimate:hsv_temporal_mri_moderate_support"],
        ),
        HypothesisEvidence(
            finding_key="no_csf_pleocytosis",
            label="No CSF pleocytosis",
            lr=LikelihoodRatioRange(positive_lr=0.93, negative_lr=1.02, positive_lr_low=0.85, positive_lr_high=1.0),
            rationale="Absence of pleocytosis is treated as only weakly negative because HSV encephalitis can lack pleocytosis early or initially.",
            provenance_refs=["estimate:hsv_no_pleocytosis_weak_negative"],
        ),
        HypothesisEvidence(
            finding_key="eeg_without_classic_temporal_features",
            label="EEG without classic temporal HSV features",
            lr=LikelihoodRatioRange(positive_lr=0.87, negative_lr=1.02, positive_lr_low=0.8, positive_lr_high=0.95),
            rationale="Nonclassic EEG findings are only weakly negative because absence of classic temporal features does not reliably exclude HSV.",
            provenance_refs=["estimate:hsv_eeg_weak_negative"],
        ),
        HypothesisEvidence(
            finding_key="hsv_pcr_negative_timed",
            label="Timed negative CSF HSV PCR",
            lr=LikelihoodRatioRange(positive_lr=0.04, negative_lr=1.08, positive_lr_low=0.02, positive_lr_high=0.08),
            rationale="An appropriately timed negative CSF HSV PCR is dominant negative evidence against HSV encephalitis in this model.",
            provenance_refs=["estimate:hsv_pcr_timed_negative_dominant"],
        ),
        HypothesisEvidence(
            finding_key="repeat_hsv_pcr_negative_dependent",
            label="Repeat negative CSF HSV PCR with partial dependence",
            lr=LikelihoodRatioRange(positive_lr=0.25, negative_lr=1.04, positive_lr_low=0.2, positive_lr_high=0.3),
            rationale="A second negative CSF HSV PCR adds further negative evidence, but the effect is damped to model partial dependence rather than full independence.",
            provenance_refs=["estimate:hsv_repeat_pcr_partial_dependence"],
        ),
    ],
    "non_hsv_temporal_encephalitis": [
        HypothesisEvidence(
            finding_key="altered_mental_status",
            label="Altered mental status",
            lr=LikelihoodRatioRange(positive_lr=1.35, negative_lr=0.98, positive_lr_low=1.1, positive_lr_high=1.7),
            rationale="Altered mental status supports an encephalitic syndrome even when HSV-specific evidence weakens.",
            provenance_refs=["estimate:non_hsv_temporal_encephalitis_general_support"],
        ),
        HypothesisEvidence(
            finding_key="temporal_lobe_mri_pattern",
            label="Temporal-lobe MRI encephalitis pattern",
            lr=LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.9, positive_lr_low=1.7, positive_lr_high=2.8),
            rationale="Temporal-lobe MRI abnormalities support a temporal-limbic encephalitis pattern but are not specific for HSV.",
            provenance_refs=["estimate:non_hsv_temporal_mri_support"],
        ),
        HypothesisEvidence(
            finding_key="no_csf_pleocytosis",
            label="No CSF pleocytosis",
            lr=LikelihoodRatioRange(positive_lr=1.03, negative_lr=0.99, positive_lr_low=0.95, positive_lr_high=1.1),
            rationale="Absent pleocytosis is essentially neutral to slightly supportive for non-HSV alternatives once HSV-specific evidence weakens.",
            provenance_refs=["estimate:non_hsv_no_pleocytosis_near_neutral"],
        ),
        HypothesisEvidence(
            finding_key="eeg_without_classic_temporal_features",
            label="EEG without classic temporal HSV features",
            lr=LikelihoodRatioRange(positive_lr=1.05, negative_lr=0.98, positive_lr_low=0.96, positive_lr_high=1.15),
            rationale="A nonclassic EEG pattern is treated as near-neutral to mildly supportive of non-HSV alternatives.",
            provenance_refs=["estimate:non_hsv_eeg_near_neutral"],
        ),
        HypothesisEvidence(
            finding_key="hsv_pcr_negative_timed",
            label="Timed negative CSF HSV PCR",
            lr=LikelihoodRatioRange(positive_lr=1.6, negative_lr=0.96, positive_lr_low=1.3, positive_lr_high=1.9),
            rationale="Once the temporal-lobe syndrome is established, a timed negative HSV PCR shifts belief toward non-HSV explanations.",
            provenance_refs=["estimate:non_hsv_shift_after_negative_pcr"],
        ),
        HypothesisEvidence(
            finding_key="repeat_hsv_pcr_negative_dependent",
            label="Repeat negative CSF HSV PCR with partial dependence",
            lr=LikelihoodRatioRange(positive_lr=1.45, negative_lr=0.98, positive_lr_low=1.2, positive_lr_high=1.7),
            rationale="A second negative HSV PCR adds incremental support for non-HSV etiologies without assuming full independence.",
            provenance_refs=["estimate:non_hsv_shift_after_repeat_negative_pcr"],
        ),
    ],
    "bacterial_meningitis": [
        HypothesisEvidence(
            finding_key="altered_mental_status",
            label="Altered mental status",
            lr=LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.86, positive_lr_low=1.2, positive_lr_high=2.2),
            rationale="Encephalopathic presentation supports a CNS infectious process when paired with meningeal or inflammatory clues.",
            provenance_refs=["estimate:bacterial_meningitis_general_support"],
        ),
        HypothesisEvidence(
            finding_key="fever",
            label="Fever",
            lr=LikelihoodRatioRange(positive_lr=2.3, negative_lr=0.62, positive_lr_low=1.6, positive_lr_high=3.0),
            rationale="Fever materially increases the likelihood of bacterial meningitis in the right neurologic context.",
            provenance_refs=["estimate:bacterial_meningitis_general_support"],
        ),
        HypothesisEvidence(
            finding_key="neck_stiffness",
            label="Neck stiffness",
            lr=LikelihoodRatioRange(positive_lr=3.6, negative_lr=0.55, positive_lr_low=2.4, positive_lr_high=4.8),
            rationale="Meningeal signs strongly support a meningitic process.",
            provenance_refs=["estimate:bacterial_meningitis_meningeal_signs"],
        ),
        HypothesisEvidence(
            finding_key="photophobia",
            label="Photophobia",
            lr=LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.82, positive_lr_low=1.5, positive_lr_high=2.8),
            rationale="Photophobia modestly strengthens meningitic concern when neurologic symptoms are present.",
            provenance_refs=["estimate:bacterial_meningitis_meningeal_signs"],
        ),
        HypothesisEvidence(
            finding_key="seizure",
            label="Seizure",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.9, positive_lr_low=1.2, positive_lr_high=2.5),
            rationale="Seizure can reflect severe CNS infectious irritation or inflammation.",
            provenance_refs=["estimate:bacterial_meningitis_general_support"],
        ),
        HypothesisEvidence(
            finding_key="focal_neurologic_finding",
            label="Focal neurologic finding",
            lr=LikelihoodRatioRange(positive_lr=1.6, negative_lr=0.92, positive_lr_low=1.1, positive_lr_high=2.2),
            rationale="Focal neurologic deficits can accompany complicated or advanced CNS infection.",
            provenance_refs=["estimate:bacterial_meningitis_general_support"],
        ),
        HypothesisEvidence(
            finding_key="leukocytosis",
            label="Leukocytosis",
            lr=LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.9, positive_lr_low=1.1, positive_lr_high=2.0),
            rationale="Systemic inflammatory response modestly supports bacterial meningitis over noninfectious mimics.",
            provenance_refs=["estimate:bacterial_meningitis_general_support"],
        ),
        HypothesisEvidence(
            finding_key="no_csf_pleocytosis",
            label="No CSF pleocytosis",
            lr=LikelihoodRatioRange(positive_lr=0.58, negative_lr=1.08, positive_lr_low=0.4, positive_lr_high=0.8),
            rationale="Absent pleocytosis meaningfully weakens bacterial meningitis once CSF is appropriately sampled.",
            provenance_refs=["estimate:bacterial_meningitis_csf_contradiction"],
        ),
    ],
    "pyelonephritis_urosepsis": [
        HypothesisEvidence(
            finding_key="fever",
            label="Fever",
            lr=LikelihoodRatioRange(positive_lr=2.2, negative_lr=0.64, positive_lr_low=1.6, positive_lr_high=2.9),
            rationale="Fever materially supports an infectious urinary source when urinary or renal clues are present.",
            provenance_refs=["estimate:pyelo_urosepsis_support"],
        ),
        HypothesisEvidence(
            finding_key="leukocytosis",
            label="Leukocytosis",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.82, positive_lr_low=1.3, positive_lr_high=2.3),
            rationale="Leukocytosis adds support for clinically meaningful urinary infection or urosepsis.",
            provenance_refs=["estimate:pyelo_urosepsis_support"],
        ),
        HypothesisEvidence(
            finding_key="dysuria",
            label="Dysuria",
            lr=LikelihoodRatioRange(positive_lr=2.6, negative_lr=0.74, positive_lr_low=1.8, positive_lr_high=3.4),
            rationale="Lower urinary symptoms strongly support a urinary infectious source.",
            provenance_refs=["estimate:pyelo_urosepsis_urinary_trigger"],
        ),
        HypothesisEvidence(
            finding_key="flank_pain",
            label="Flank pain / CVA tenderness",
            lr=LikelihoodRatioRange(positive_lr=3.1, negative_lr=0.7, positive_lr_low=2.1, positive_lr_high=4.0),
            rationale="Flank pain or CVA tenderness strongly supports upper urinary-tract infection.",
            provenance_refs=["estimate:pyelo_urosepsis_urinary_trigger"],
        ),
        HypothesisEvidence(
            finding_key="pyuria",
            label="Pyuria",
            lr=LikelihoodRatioRange(positive_lr=3.0, negative_lr=0.68, positive_lr_low=2.0, positive_lr_high=4.0),
            rationale="Inflammatory urine sediment strongly supports a urinary source.",
            provenance_refs=["estimate:pyelo_urosepsis_urinary_trigger"],
        ),
        HypothesisEvidence(
            finding_key="nitrite_positive",
            label="Nitrite-positive urine",
            lr=LikelihoodRatioRange(positive_lr=2.4, negative_lr=0.8, positive_lr_low=1.6, positive_lr_high=3.2),
            rationale="Nitrite-positive urine adds support for bacterial urinary infection.",
            provenance_refs=["estimate:pyelo_urosepsis_urinary_trigger"],
        ),
        HypothesisEvidence(
            finding_key="hemodynamic_instability",
            label="Hemodynamic instability",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.88, positive_lr_low=1.2, positive_lr_high=2.5),
            rationale="Instability raises concern that the urinary infection has progressed to urosepsis.",
            provenance_refs=["estimate:pyelo_urosepsis_support"],
        ),
        HypothesisEvidence(
            finding_key="creatinine_elevated",
            label="Elevated creatinine",
            lr=LikelihoodRatioRange(positive_lr=1.45, negative_lr=0.94, positive_lr_low=1.1, positive_lr_high=1.9),
            rationale="AKI modestly supports renal involvement or sepsis-related kidney injury in the right urinary context.",
            provenance_refs=["estimate:pyelo_urosepsis_support"],
        ),
    ],
    "urinary_obstruction": [
        HypothesisEvidence(
            finding_key="oliguria",
            label="Oliguria",
            lr=LikelihoodRatioRange(positive_lr=1.9, negative_lr=0.82, positive_lr_low=1.3, positive_lr_high=2.6),
            rationale="Low urine output supports a post-renal obstructive process when mechanical clues are present.",
            provenance_refs=["estimate:urinary_obstruction_support"],
        ),
        HypothesisEvidence(
            finding_key="anuria",
            label="Anuria",
            lr=LikelihoodRatioRange(positive_lr=3.1, negative_lr=0.68, positive_lr_low=2.1, positive_lr_high=4.1),
            rationale="Anuria is a strong trigger for mechanical urinary obstruction or severe post-renal physiology.",
            provenance_refs=["estimate:urinary_obstruction_support"],
        ),
        HypothesisEvidence(
            finding_key="suprapubic_fullness",
            label="Suprapubic fullness",
            lr=LikelihoodRatioRange(positive_lr=3.6, negative_lr=0.64, positive_lr_low=2.4, positive_lr_high=4.8),
            rationale="Suprapubic fullness strongly supports bladder outlet obstruction or retention.",
            provenance_refs=["estimate:urinary_obstruction_support"],
        ),
        HypothesisEvidence(
            finding_key="creatinine_elevated",
            label="Elevated creatinine",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.86, positive_lr_low=1.3, positive_lr_high=2.4),
            rationale="Rising creatinine supports physiologically important urinary obstruction when urine output is reduced.",
            provenance_refs=["estimate:urinary_obstruction_support"],
        ),
        HypothesisEvidence(
            finding_key="fever",
            label="Fever",
            lr=LikelihoodRatioRange(positive_lr=0.8, negative_lr=1.02, positive_lr_low=0.6, positive_lr_high=1.0),
            rationale="Fever shifts attention toward infectious rather than purely mechanical renal pathology.",
            provenance_refs=["estimate:urinary_obstruction_contradiction"],
        ),
    ],
    "metabolic_encephalopathy": [
        HypothesisEvidence(
            finding_key="altered_mental_status",
            label="Altered mental status",
            lr=LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.72, positive_lr_low=1.5, positive_lr_high=2.8),
            rationale="Diffuse mental-status change strongly supports a metabolic encephalopathic process when biochemical disturbances are present.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
        HypothesisEvidence(
            finding_key="hyponatremia",
            label="Hyponatremia",
            lr=LikelihoodRatioRange(positive_lr=2.5, negative_lr=0.78, positive_lr_low=1.8, positive_lr_high=3.2),
            rationale="Meaningful hyponatremia increases the likelihood that metabolic disturbance is contributing to encephalopathy.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
        HypothesisEvidence(
            finding_key="hyperkalemia",
            label="Hyperkalemia",
            lr=LikelihoodRatioRange(positive_lr=1.7, negative_lr=0.9, positive_lr_low=1.2, positive_lr_high=2.2),
            rationale="Marked potassium abnormality supports a clinically meaningful metabolic derangement.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
        HypothesisEvidence(
            finding_key="metabolic_acidosis_signal",
            label="Low bicarbonate / metabolic acidosis signal",
            lr=LikelihoodRatioRange(positive_lr=1.9, negative_lr=0.88, positive_lr_low=1.3, positive_lr_high=2.5),
            rationale="Acid-base derangement supports a metabolic explanation for diffuse illness or encephalopathy.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
        HypothesisEvidence(
            finding_key="hypoosmolar_state",
            label="Hypo-osmolar state",
            lr=LikelihoodRatioRange(positive_lr=2.1, negative_lr=0.84, positive_lr_low=1.5, positive_lr_high=2.8),
            rationale="Low serum osmolality reinforces a true biochemical disturbance driving symptoms.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
        HypothesisEvidence(
            finding_key="hyperosmolar_state",
            label="Hyperosmolar state",
            lr=LikelihoodRatioRange(positive_lr=2.4, negative_lr=0.82, positive_lr_low=1.7, positive_lr_high=3.1),
            rationale="High serum osmolality strongly supports a metabolic cause for encephalopathy.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
        HypothesisEvidence(
            finding_key="creatinine_elevated",
            label="Elevated creatinine",
            lr=LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.94, positive_lr_low=1.1, positive_lr_high=2.0),
            rationale="Renal dysfunction can amplify metabolic encephalopathy and electrolyte disturbance.",
            provenance_refs=["estimate:metabolic_encephalopathy_support"],
        ),
    ],
    "iatrogenic_medication_toxicity": [
        HypothesisEvidence(
            finding_key="nephrotoxin_exposure",
            label="Nephrotoxin exposure",
            lr=LikelihoodRatioRange(positive_lr=2.4, negative_lr=0.84, positive_lr_low=1.7, positive_lr_high=3.1),
            rationale="Direct nephrotoxin exposure materially increases the likelihood of iatrogenic medication toxicity.",
            provenance_refs=["estimate:medication_toxicity_support"],
        ),
        HypothesisEvidence(
            finding_key="ace_inhibitor_exposure",
            label="ACE inhibitor exposure",
            lr=LikelihoodRatioRange(positive_lr=1.5, negative_lr=0.96, positive_lr_low=1.1, positive_lr_high=2.0),
            rationale="ACE inhibition can contribute to AKI or hyperkalemia in the right hemodynamic setting.",
            provenance_refs=["estimate:medication_toxicity_support"],
        ),
        HypothesisEvidence(
            finding_key="diuretic_escalation",
            label="Recent diuretic escalation",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.92, positive_lr_low=1.3, positive_lr_high=2.4),
            rationale="Recent diuretic escalation raises concern for iatrogenic volume or renal stress contribution.",
            provenance_refs=["estimate:medication_toxicity_support"],
        ),
        HypothesisEvidence(
            finding_key="creatinine_elevated",
            label="Elevated creatinine",
            lr=LikelihoodRatioRange(positive_lr=1.9, negative_lr=0.88, positive_lr_low=1.4, positive_lr_high=2.5),
            rationale="Acute kidney injury supports medication-related toxicity when nephrotoxic exposure is present.",
            provenance_refs=["estimate:medication_toxicity_support"],
        ),
        HypothesisEvidence(
            finding_key="hyperkalemia",
            label="Hyperkalemia",
            lr=LikelihoodRatioRange(positive_lr=1.8, negative_lr=0.92, positive_lr_low=1.3, positive_lr_high=2.4),
            rationale="Hyperkalemia supports medication-related renal or electrolyte toxicity in the right exposure context.",
            provenance_refs=["estimate:medication_toxicity_support"],
        ),
        HypothesisEvidence(
            finding_key="acyclovir_associated_aki",
            label="Acyclovir-associated AKI concern",
            lr=LikelihoodRatioRange(positive_lr=3.2, negative_lr=0.8, positive_lr_low=2.2, positive_lr_high=4.2),
            rationale="Explicit treatment-related AKI strongly supports iatrogenic medication toxicity.",
            provenance_refs=["estimate:medication_toxicity_support"],
        ),
    ],
}


# Catalog expansion (2026-11-28): 15 more diagnoses; sourced values for them are applied by the overlay below.
from evidence.catalog_expansion import LR_ROWS as _EXPANSION_ROWS  # noqa: E402

for _diagnosis, _rows in _EXPANSION_ROWS.items():
    LR_CATALOG.setdefault(_diagnosis, []).extend(_rows)


# Stratum-specific result LRs (T6), appended per diagnosis; see evidence/result_lrs.py for sources.
from evidence.result_lrs import RESULT_EVIDENCE as _RESULT_EVIDENCE  # noqa: E402

for _diagnosis, _rows in _RESULT_EVIDENCE.items():
    LR_CATALOG.setdefault(_diagnosis, []).extend(_rows)


# Sourced LRs from published sensitivity / specificity (evidence/lr_sources.py), applied last so they win.
def _apply_sourced_lrs() -> None:
    from core.models import LikelihoodRatioRange
    from evidence.lr_sources import NTPROBNP_STRATA, SOURCED_LRS

    for src in SOURCED_LRS:
        if src.finding_key.startswith("test:"):
            continue
        lr_pos, lr_neg = src.lrs()
        rows = LR_CATALOG.setdefault(src.diagnosis, [])
        index = next((i for i, row in enumerate(rows) if row.finding_key == src.finding_key), None)
        old = rows[index] if index is not None else None
        pos = lr_pos if lr_pos is not None else (old.lr.positive_lr if old else 1.0)
        neg = lr_neg if lr_neg is not None else (old.lr.negative_lr if old else 1.0)
        refs = [src.ref()]
        if lr_pos is None and old is not None:
            refs.append("estimated:lr_positive_not_in_source")
        if lr_neg is None and old is not None:
            refs.append("estimated:lr_negative_not_in_source")
        pos_ci = src.lr_pos_ci or ((old.lr.positive_lr_low, old.lr.positive_lr_high) if old and lr_pos is None else (None, None))
        neg_ci = src.lr_neg_ci or ((old.lr.negative_lr_low, old.lr.negative_lr_high) if old and lr_neg is None else (None, None))
        row = HypothesisEvidence(
            finding_key=src.finding_key,
            label=old.label if old else (src.label or src.finding_key.replace("_", " ")),
            lr=LikelihoodRatioRange(positive_lr=round(pos, 4), negative_lr=round(neg, 4),
                                    positive_lr_low=pos_ci[0], positive_lr_high=pos_ci[1],
                                    negative_lr_low=neg_ci[0], negative_lr_high=neg_ci[1]),
            rationale=f"{src.citation} [{src.population}]." + (f" {src.caveat}" if src.caveat else ""),
            provenance_refs=refs,
        )
        if index is None:
            rows.append(row)
        else:
            rows[index] = row

    # NT-proBNP: three sourced strata replace the earlier estimated two-stratum rows.
    hf = [row for row in LR_CATALOG["heart_failure"]
          if row.finding_key not in {"ntprobnp_below_300", "ntprobnp_300_or_more", "ntprobnp_grey_zone",
                                     "ntprobnp_above_age_threshold"}]
    labels = {"ntprobnp_below_300": "NT-proBNP <= 300 ng/L",
              "ntprobnp_grey_zone": "NT-proBNP between 300 ng/L and the age-dependent threshold",
              "ntprobnp_above_age_threshold": "NT-proBNP at or above the age-dependent threshold (450/900/1,800 ng/L)"}
    for key, (p_hf, p_no) in NTPROBNP_STRATA.items():
        hf.append(HypothesisEvidence(
            finding_key=key, label=labels[key],
            lr=LikelihoodRatioRange(positive_lr=round(p_hf / p_no, 4), negative_lr=1.0),
            rationale="Strata derived from two reported dichotomies (<=300 ng/L: sens 97.9%, spec 46.2%; age-dependent "
                      "thresholds: sens 85.9%, spec 82.0%) in an ED-dyspnea meta-analysis, Eur J Heart Fail 2026.",
            provenance_refs=["sourced:pmid:42888496"],
        ))
    LR_CATALOG["heart_failure"] = hf


_apply_sourced_lrs()
