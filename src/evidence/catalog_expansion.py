"""Catalog expansion, 2026-11-28: 15 more diagnoses (12 -> 27).

One file holds everything a new diagnosis needs, so the existing registries change by a few import lines:
profiles, LR rows, extraction keywords, candidate-generation rules, ontology mechanism links, harm weights,
ICD-10/9 mappings for the empirical priors, and benchmark label maps.

Provenance. LR rows here are ``estimate:catalog_expansion_v1`` (clinical judgment, no verified sensitivity /
specificity). Where a published value was found, it lives in ``evidence/lr_sources.py`` (round 3) and the overlay
there replaces the estimate here, tagged ``sourced:`` or ``approximate:``. Every estimate is listed for owner
review in docs/CATALOG_EXPANSION.md.

Design rule: new diagnoses enter the differential only with a disease-specific trigger
(``hard_exclude_without_trigger``), so a chest-pain case does not suddenly carry 27 hypotheses. Complications
that usually co-exist with another diagnosis (demand ischemia, AKI) are also modelled as co-existing conditions
in ``core/comorbidity`` rather than only competing for the single best label.
"""

from __future__ import annotations

import re

from core.models import ClinicalFinding, HypothesisEvidence, LikelihoodRatioRange

EST = "estimate:catalog_expansion_v1"

# --------------------------------------------------------------------------------------------- profiles
# slug: (name, category, default prior, dangerous, urgency weight, description)
PROFILES: dict[str, tuple[str, str, float, bool, float, str]] = {
    "copd_exacerbation": ("COPD Exacerbation", "respiratory", 0.10, True, 0.7,
                          "Acute worsening of airflow obstruction in known or suspected COPD."),
    "asthma_exacerbation": ("Asthma Exacerbation", "respiratory", 0.06, True, 0.68,
                            "Acute bronchospasm with reversible airflow obstruction."),
    "atrial_fibrillation": ("Atrial Fibrillation with Rapid Ventricular Response", "cardio_rhythm", 0.07, True, 0.6,
                            "Irregularly irregular atrial rhythm; often a trigger or consequence of HF, ischemia, "
                            "infection or lung disease."),
    "aortic_dissection": ("Acute Aortic Dissection", "vascular", 0.01, True, 0.99,
                          "Intimal tear of the thoracic aorta; rare but lethal if missed or anticoagulated."),
    "stroke": ("Acute Stroke (Ischemic or Hemorrhagic)", "neuro_vascular", 0.05, True, 0.97,
               "Acute focal neurologic deficit from cerebral ischemia or intracranial hemorrhage."),
    "pneumothorax": ("Pneumothorax", "respiratory", 0.02, True, 0.85,
                     "Air in the pleural space; spontaneous (often COPD-related) or iatrogenic."),
    "demand_ischemia": ("Demand Ischemia / Type 2 Myocardial Injury", "cardio_ischemic", 0.04, True, 0.6,
                        "Myocardial injury from supply-demand mismatch (tachycardia, hypoxemia, anemia, hypotension, "
                        "high work of breathing) rather than plaque rupture."),
    "aki": ("Acute Kidney Injury (prerenal / ATN)", "renal", 0.05, True, 0.65,
            "Acute fall in kidney function, commonly hemodynamic (sepsis, HF, volume loss) or toxic."),
    "dka": ("Diabetic Ketoacidosis / Hyperglycemic Crisis", "metabolic", 0.02, True, 0.9,
            "Insulin deficiency with hyperglycemia, ketosis and anion-gap acidosis; often triggered by infection."),
    "seizure": ("Seizure / Epilepsy", "neuro", 0.04, True, 0.75,
                "Epileptic seizure, including breakthrough seizures in known epilepsy."),
    "pancreatitis": ("Acute Pancreatitis", "gastro_abdominal", 0.03, True, 0.7,
                     "Pancreatic inflammation; gallstones and alcohol are the main causes."),
    "cholecystitis": ("Acute Cholecystitis / Biliary Disease", "gastro_abdominal", 0.03, True, 0.65,
                      "Gallbladder inflammation, usually from an obstructing gallstone."),
    "gerd": ("Gastro-oesophageal Reflux (non-cardiac chest pain)", "gastro_abdominal", 0.03, False, 0.15,
             "Reflux-related chest or epigastric pain; a diagnosis made after dangerous causes are addressed."),
    "peptic_ulcer_gastritis": ("Peptic Ulcer Disease / Gastritis", "gastro_abdominal", 0.02, False, 0.45,
                               "Gastric or duodenal mucosal injury (H. pylori, NSAIDs, alcohol) without active bleeding."),
    "pericarditis": ("Acute Pericarditis", "cardio_inflammatory", 0.01, True, 0.55,
                     "Pericardial inflammation; positional pleuritic chest pain, rub, diffuse ST elevation."),
}

# Complications that usually co-exist with the principal diagnosis. They are NOT single-label hypotheses (on dev they
# stole the label from the principal diagnosis: creatinine in HF -> "AKI", troponin in HF/PE -> "demand ischemia");
# they live in the joint comorbidity model (core/comorbidity.py), which reports them alongside the principal call.
COMORBIDITY_ONLY: tuple[str, ...] = ("aki", "demand_ischemia")
PRIMARY_SLUGS: tuple[str, ...] = tuple(slug for slug in PROFILES if slug not in COMORBIDITY_ONLY)

HARM_WEIGHTS: dict[str, float] = {slug: spec[4] for slug, spec in PROFILES.items()}


# ------------------------------------------------------------------------------------------- LR rows
def _row(key: str, label: str, lr_pos: float, lr_neg: float, rationale: str) -> HypothesisEvidence:
    return HypothesisEvidence(
        finding_key=key,
        label=label,
        lr=LikelihoodRatioRange(positive_lr=lr_pos, negative_lr=lr_neg),
        rationale=rationale,
        provenance_refs=[EST],
    )


R = _row
LR_ROWS: dict[str, list[HypothesisEvidence]] = {
    "copd_exacerbation": [
        R("copd_history", "Known COPD / emphysema", 4.4, 0.3, "Known COPD is the main determinant of a COPD flare."),
        R("wheeze", "Wheezing", 2.9, 0.55, "Wheeze reflects airflow obstruction."),
        R("prolonged_expiration", "Prolonged expiration / poor air movement", 2.5, 0.7,
          "Prolonged expiratory phase is a sign of obstruction."),
        R("hypercapnia", "Hypercapnia", 4.0, 0.7, "CO2 retention is typical of severe COPD exacerbation."),
        R("smoking_history", "Smoking history", 2.0, 0.5, "Tobacco exposure is the main COPD risk factor."),
        R("increased_work_of_breathing", "Increased work of breathing", 1.8, 0.7,
          "Accessory muscle use and tachypnea accompany obstructive flares."),
        R("dyspnea", "Dyspnea", 1.4, 0.4, "Dyspnea is the cardinal symptom of an exacerbation."),
        R("purulent_sputum", "Sputum change", 1.5, 0.85, "Sputum purulence suggests an infectious trigger."),
        R("hypoxemia", "Hypoxemia", 1.4, 0.8, "Hypoxemia is common but non-specific."),
        R("asthma_history", "Known asthma", 0.7, 1.05, "An asthma history shifts obstruction toward asthma."),
        R("lung_opacity", "Lung opacity", 0.8, 1.05, "Focal consolidation points to pneumonia as the main process."),
    ],
    "asthma_exacerbation": [
        R("asthma_history", "Known asthma", 4.0, 0.3, "Known asthma is the main determinant of an asthma flare."),
        R("wheeze", "Wheezing", 3.5, 0.4, "Diffuse wheeze is typical of bronchospasm."),
        R("prolonged_expiration", "Prolonged expiration / poor air movement", 2.5, 0.7, "Sign of obstruction."),
        R("increased_work_of_breathing", "Increased work of breathing", 1.8, 0.7, "Accessory muscle use."),
        R("dyspnea", "Dyspnea", 1.4, 0.4, "Cardinal symptom."),
        R("copd_history", "Known COPD / emphysema", 0.5, 1.1, "Known COPD makes a COPD flare likelier."),
        R("fever", "Fever", 0.7, 1.05, "Fever points toward infection as the primary process."),
        R("hypercapnia", "Hypercapnia", 1.5, 0.95, "Rising CO2 marks a severe flare."),
    ],
    "atrial_fibrillation": [
        R("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm", 6.0, 0.05,
          "AF documented on ECG/monitor or in the history; the keyword extractor cannot tell a known history from the "
          "presenting rhythm, so LR+ is kept at 6 rather than the near-definitive value of a current ECG."),
        R("palpitations", "Palpitations", 2.5, 0.7, "Palpitations are the commonest AF symptom."),
        R("tachycardia", "Tachycardia", 2.0, 0.5, "Rapid ventricular response."),
        R("dyspnea", "Dyspnea", 1.2, 0.85, "Rate-related dyspnea."),
        R("hemodynamic_instability", "Hemodynamic instability", 1.2, 0.95, "Rapid AF can cause hypotension."),
    ],
    "aortic_dissection": [
        R("tearing_pain", "Tearing / ripping pain", 2.5, 0.7, "Tearing quality is classic but insensitive."),
        R("sudden_onset_pain", "Sudden-onset pain", 1.8, 0.3, "Most dissections begin abruptly."),
        R("pulse_deficit", "Pulse deficit / arm BP differential", 5.7, 0.73, "Branch-vessel involvement."),
        R("back_pain", "Back pain", 2.0, 0.7, "Interscapular pain suggests descending involvement."),
        R("pain_radiating_to_back", "Pain radiating to the back", 2.0, 0.7, "Chest pain radiating to the back."),
        R("cxr_abnormal_mediastinum", "Widened mediastinum / abnormal aortic contour", 1.35, 0.3,
          "The chest radiograph is usually abnormal in dissection."),
        R("ct_aortic_dissection", "CT: intimal flap / aortic dissection", 50.0, 0.03,
          "CT angiography is near-definitive for dissection."),
        R("diastolic_murmur", "Diastolic murmur (aortic regurgitation)", 1.4, 0.9, "Aortic root involvement."),
        R("focal_neurologic_finding", "Focal neurologic finding", 6.6, 0.85, "Carotid or spinal branch malperfusion."),
        R("hemodynamic_instability", "Hemodynamic instability", 1.5, 0.9, "Rupture or tamponade."),
        R("pressure_chest_pain", "Pressure-like chest pain", 0.8, 1.05, "Pressure quality points toward ACS."),
    ],
    "stroke": [
        R("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech", 5.5, 0.39,
          "The three-finding stroke screen."),
        R("focal_neurologic_finding", "Focal neurologic finding", 2.0, 0.6, "Focal weakness or aphasia."),
        R("neuroimaging_stroke", "Neuroimaging: acute infarct or hemorrhage", 20.0, 0.15,
          "Acute infarct on MRI-DWI or hemorrhage on CT."),
        R("altered_mental_status", "Altered mental status", 1.3, 0.9, "Large or posterior strokes alter consciousness."),
        R("headache", "Headache", 1.3, 0.95, "Headache is more typical of hemorrhagic stroke."),
        R("seizure", "Seizure", 0.6, 1.05, "A seizure with Todd's paresis mimics stroke."),
        R("fever", "Fever", 0.6, 1.05, "Fever suggests infection mimics."),
        R("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm", 1.8, 0.9,
          "AF is the leading cause of cardioembolic stroke."),
    ],
    "pneumothorax": [
        R("pneumothorax_imaging", "Imaging: pneumothorax", 50.0, 0.1, "Pneumothorax seen on radiograph, CT or ultrasound."),
        R("decreased_breath_sounds", "Unilateral decreased breath sounds", 2.5, 0.7,
          "Air in the pleural space; also effusion, consolidation, atelectasis."),
        R("pleuritic_chest_pain", "Pleuritic chest pain", 2.5, 0.5, "Sudden pleuritic pain is typical."),
        R("sudden_onset_pain", "Sudden-onset pain", 2.0, 0.6, "Abrupt onset."),
        R("dyspnea", "Dyspnea", 1.3, 0.6, "Common."),
        R("copd_history", "Known COPD / emphysema", 1.6, 0.9, "Secondary spontaneous pneumothorax in emphysema."),
        R("smoking_history", "Smoking history", 1.5, 0.7, "Smoking raises the risk of primary pneumothorax."),
        R("hemodynamic_instability", "Hemodynamic instability", 1.3, 0.95, "Tension physiology."),
    ],
    "demand_ischemia": [
        R("troponin_positive", "Positive troponin", 8.0, 0.05, "Myocardial injury requires a troponin rise."),
        R("tachycardia", "Tachycardia", 2.0, 0.6, "Increased myocardial oxygen demand."),
        R("hypoxemia", "Hypoxemia", 1.8, 0.7, "Reduced myocardial oxygen supply."),
        R("severe_anemia", "Severe anemia", 2.5, 0.9, "Reduced oxygen-carrying capacity."),
        R("low_hemoglobin", "Low hemoglobin", 1.6, 0.85, "Reduced oxygen-carrying capacity."),
        R("hemodynamic_instability", "Hemodynamic instability", 1.8, 0.85, "Reduced coronary perfusion."),
        R("increased_work_of_breathing", "Increased work of breathing", 1.6, 0.85,
          "Respiratory muscle work raises oxygen consumption."),
        R("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm", 1.8, 0.85,
          "Rapid AF shortens diastolic coronary filling."),
        R("ecg_ischemia", "Ischemic ECG changes", 1.5, 0.8, "ST depression from subendocardial ischemia."),
        R("pressure_chest_pain", "Pressure-like chest pain", 0.8, 1.1, "Classic anginal pain points toward type 1 MI."),
        R("pain_radiation", "Radiation to arm or jaw", 0.7, 1.05, "Typical radiation points toward type 1 MI."),
    ],
    "aki": [
        R("creatinine_elevated", "Elevated creatinine", 4.0, 0.15, "AKI is defined by a creatinine rise or low urine output."),
        R("oliguria", "Oliguria", 3.0, 0.8, "Low urine output."),
        R("anuria", "Anuria", 3.0, 0.95, "Very low urine output."),
        R("bun_elevated", "Elevated BUN", 2.0, 0.6, "Azotemia."),
        R("hyperkalemia", "Hyperkalemia", 2.0, 0.85, "Reduced potassium excretion."),
        R("metabolic_acidosis_signal", "Metabolic acidosis", 1.5, 0.9, "Reduced acid excretion."),
        R("nephrotoxin_exposure", "Nephrotoxin exposure", 1.6, 0.9, "Toxic tubular injury."),
        R("hemodynamic_instability", "Hemodynamic instability", 1.4, 0.9, "Renal hypoperfusion."),
    ],
    "dka": [
        R("hyperglycemia_severe", "Severe hyperglycemia (glucose >= 250 mg/dL)", 3.0, 0.05,
          "DKA requires marked hyperglycemia (except euglycemic DKA on SGLT2 inhibitors)."),
        R("ketones_positive", "Ketonemia / ketonuria", 10.0, 0.1, "Ketosis is a defining feature."),
        R("metabolic_acidosis_signal", "Metabolic acidosis", 4.0, 0.15, "Anion-gap acidosis is a defining feature."),
        R("diabetes_history", "Known diabetes / insulin use", 3.0, 0.15, "Most DKA occurs in known diabetes."),
        R("kussmaul_respiration", "Kussmaul respiration", 6.0, 0.8, "Respiratory compensation for acidosis."),
        R("nausea_vomiting", "Nausea / vomiting", 1.8, 0.5, "Common presenting symptom."),
        R("altered_mental_status", "Altered mental status", 1.3, 0.9, "Hyperosmolar encephalopathy."),
        R("abdominal_pain", "Abdominal pain", 1.5, 0.8, "Common in DKA."),
    ],
    "seizure": [
        R("seizure", "Seizure", 8.0, 0.1, "A witnessed or reported seizure."),
        R("tongue_bite", "Tongue biting", 8.2, 0.7, "Tongue biting favors epileptic seizure over syncope."),
        R("postictal_state", "Postictal confusion", 4.0, 0.6, "Postictal confusion favors seizure over syncope."),
        R("seizure_history", "Known epilepsy / seizure disorder", 5.0, 0.5, "Breakthrough seizures in known epilepsy."),
        R("altered_mental_status", "Altered mental status", 1.4, 0.8, "Postictal state."),
        R("fever", "Fever", 0.8, 1.02, "Fever raises concern for CNS infection as the cause."),
    ],
    "pancreatitis": [
        R("lipase_elevated", "Lipase > 3x upper limit of normal", 7.2, 0.24, "Biochemical criterion for pancreatitis."),
        R("epigastric_pain", "Epigastric pain", 3.0, 0.3, "Epigastric pain is the cardinal symptom."),
        R("pain_radiating_to_back", "Pain radiating to the back", 3.0, 0.7, "Retroperitoneal location."),
        R("nausea_vomiting", "Nausea / vomiting", 2.0, 0.4, "Very common."),
        R("alcohol_use", "Heavy alcohol use", 2.0, 0.8, "Leading cause."),
        R("gallstones", "Gallstones", 2.0, 0.8, "Leading cause."),
        R("ct_pancreatitis", "CT/US: pancreatic inflammation", 15.0, 0.3, "Imaging criterion for pancreatitis."),
    ],
    "cholecystitis": [
        R("ruq_pain", "Right upper quadrant pain / tenderness", 1.6, 0.4, "RUQ tenderness is the commonest sign."),
        R("murphy_sign", "Murphy sign", 2.8, 0.6, "Inspiratory arrest on RUQ palpation."),
        R("gallstones", "Gallstones", 3.0, 0.3, "Most cholecystitis is calculous."),
        R("us_cholecystitis", "Ultrasound: wall thickening / pericholecystic fluid / sonographic Murphy", 4.8, 0.23,
          "Ultrasound findings of acute cholecystitis."),
        R("fever", "Fever", 1.5, 0.9, "Inflammation."),
        R("leukocytosis", "Leukocytosis", 1.5, 0.8, "Inflammation."),
        R("nausea_vomiting", "Nausea / vomiting", 1.5, 0.6, "Common."),
    ],
    "gerd": [
        R("heartburn", "Heartburn / acid reflux symptoms", 3.0, 0.5, "Typical reflux symptoms."),
        R("pain_with_meals", "Pain related to meals", 2.0, 0.85, "Postprandial symptoms."),
        R("gerd_history", "Known GERD", 3.0, 0.7, "Known reflux disease."),
        R("epigastric_pain", "Epigastric pain", 1.6, 0.8, "Reflux can present as epigastric pain."),
        R("pressure_chest_pain", "Pressure-like chest pain", 0.7, 1.1, "Pressure pain points toward cardiac causes."),
        R("troponin_positive", "Positive troponin", 0.3, 1.1, "Myocardial injury points away from reflux."),
        R("ecg_ischemia", "Ischemic ECG changes", 0.4, 1.1, "Ischemic changes point away from reflux."),
        R("diaphoresis", "Diaphoresis", 0.6, 1.05, "Diaphoresis points toward ACS."),
    ],
    "peptic_ulcer_gastritis": [
        R("epigastric_pain", "Epigastric pain", 2.5, 0.4, "Cardinal symptom."),
        R("dyspepsia", "Dyspepsia / indigestion", 2.5, 0.6, "Typical symptom."),
        R("nsaid_use", "NSAID use", 2.5, 0.7, "Leading cause of ulcers."),
        R("h_pylori", "H. pylori", 4.0, 0.8, "Leading cause of ulcers."),
        R("melena", "Melena", 1.5, 0.95, "Ulcers bleed; active bleeding is modelled as upper GI bleed."),
        R("nausea_vomiting", "Nausea / vomiting", 1.4, 0.8, "Common."),
        R("alcohol_use", "Heavy alcohol use", 1.4, 0.9, "Gastritis risk."),
    ],
    "pericarditis": [
        R("positional_chest_pain", "Positional chest pain (better leaning forward)", 5.0, 0.6, "Characteristic of pericarditis."),
        R("friction_rub", "Pericardial friction rub", 10.0, 0.8, "Highly specific but insensitive."),
        R("diffuse_st_elevation", "Diffuse ST elevation / PR depression", 5.0, 0.5, "ECG changes of pericarditis."),
        R("pericardial_effusion", "Pericardial effusion", 4.0, 0.6, "Effusion supports pericardial inflammation."),
        R("pleuritic_chest_pain", "Pleuritic chest pain", 2.0, 0.5, "Pleuritic quality."),
        R("fever", "Fever", 1.5, 0.9, "Inflammatory or infectious cause."),
        R("troponin_positive", "Positive troponin", 1.3, 0.9, "Myopericarditis."),
        R("pressure_chest_pain", "Pressure-like chest pain", 0.6, 1.1, "Pressure quality points toward ACS."),
    ],
}

# ---------------------------------------------------------------------------------- extraction keywords
KEYWORDS: dict[str, tuple[str, str]] = {
    "copd": ("copd_history", "Known COPD / emphysema"),
    "chronic obstructive": ("copd_history", "Known COPD / emphysema"),
    "emphysema": ("copd_history", "Known COPD / emphysema"),
    "asthma": ("asthma_history", "Known asthma"),
    "wheez": ("wheeze", "Wheezing"),
    "prolonged expirat": ("prolonged_expiration", "Prolonged expiration / poor air movement"),
    "poor air movement": ("prolonged_expiration", "Prolonged expiration / poor air movement"),
    "diminished air movement": ("prolonged_expiration", "Prolonged expiration / poor air movement"),
    "decreased air movement": ("prolonged_expiration", "Prolonged expiration / poor air movement"),
    "hypercapn": ("hypercapnia", "Hypercapnia"),
    "hypercarb": ("hypercapnia", "Hypercapnia"),
    "accessory muscle": ("increased_work_of_breathing", "Increased work of breathing"),
    "increased work of breathing": ("increased_work_of_breathing", "Increased work of breathing"),
    "retractions": ("increased_work_of_breathing", "Increased work of breathing"),
    "tripod": ("increased_work_of_breathing", "Increased work of breathing"),
    "pack-year": ("smoking_history", "Smoking history"),
    "pack year": ("smoking_history", "Smoking history"),
    "smoker": ("smoking_history", "Smoking history"),
    "tobacco": ("smoking_history", "Smoking history"),
    "atrial fibrillation": ("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm"),
    "afib": ("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm"),
    "a-fib": ("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm"),
    "irregularly irregular": ("atrial_fibrillation_rhythm", "Atrial fibrillation / irregularly irregular rhythm"),
    "palpitation": ("palpitations", "Palpitations"),
    "tearing": ("tearing_pain", "Tearing / ripping pain"),
    "ripping": ("tearing_pain", "Tearing / ripping pain"),
    "sudden onset": ("sudden_onset_pain", "Sudden-onset pain"),
    "sudden-onset": ("sudden_onset_pain", "Sudden-onset pain"),
    "abrupt onset": ("sudden_onset_pain", "Sudden-onset pain"),
    "pulse deficit": ("pulse_deficit", "Pulse deficit / arm BP differential"),
    "unequal pulses": ("pulse_deficit", "Pulse deficit / arm BP differential"),
    "blood pressure differential": ("pulse_deficit", "Pulse deficit / arm BP differential"),
    "bp differential": ("pulse_deficit", "Pulse deficit / arm BP differential"),
    "back pain": ("back_pain", "Back pain"),
    "widened mediastinum": ("cxr_abnormal_mediastinum", "Widened mediastinum / abnormal aortic contour"),
    "mediastinal widening": ("cxr_abnormal_mediastinum", "Widened mediastinum / abnormal aortic contour"),
    "intimal flap": ("ct_aortic_dissection", "CT: intimal flap / aortic dissection"),
    "dissection flap": ("ct_aortic_dissection", "CT: intimal flap / aortic dissection"),
    "diastolic murmur": ("diastolic_murmur", "Diastolic murmur (aortic regurgitation)"),
    "facial droop": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "facial asymmetry": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "arm drift": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "pronator drift": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "slurred speech": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "dysarthria": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "hemiparesis": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "hemiplegia": ("facial_droop_arm_drift_speech", "Facial droop, arm drift or abnormal speech"),
    "acute infarct": ("neuroimaging_stroke", "Neuroimaging: acute infarct or hemorrhage"),
    "restricted diffusion": ("neuroimaging_stroke", "Neuroimaging: acute infarct or hemorrhage"),
    "intracranial hemorrhage": ("neuroimaging_stroke", "Neuroimaging: acute infarct or hemorrhage"),
    "intraparenchymal hemorrhage": ("neuroimaging_stroke", "Neuroimaging: acute infarct or hemorrhage"),
    "headache": ("headache", "Headache"),
    "pneumothorax": ("pneumothorax_imaging", "Imaging: pneumothorax"),
    "decreased breath sounds": ("decreased_breath_sounds", "Unilateral decreased breath sounds"),
    "absent breath sounds": ("decreased_breath_sounds", "Unilateral decreased breath sounds"),
    "diminished breath sounds": ("decreased_breath_sounds", "Unilateral decreased breath sounds"),
    "ketone": ("ketones_positive", "Ketonemia / ketonuria"),
    "ketosis": ("ketones_positive", "Ketonemia / ketonuria"),
    "beta-hydroxybutyrate": ("ketones_positive", "Ketonemia / ketonuria"),
    "kussmaul": ("kussmaul_respiration", "Kussmaul respiration"),
    "diabetes": ("diabetes_history", "Known diabetes / insulin use"),
    "diabetic": ("diabetes_history", "Known diabetes / insulin use"),
    "hyperglycemia": ("hyperglycemia_severe", "Severe hyperglycemia (glucose >= 250 mg/dL)"),
    "nausea": ("nausea_vomiting", "Nausea / vomiting"),
    "vomit": ("nausea_vomiting", "Nausea / vomiting"),
    "emesis": ("nausea_vomiting", "Nausea / vomiting"),
    "abdominal pain": ("abdominal_pain", "Abdominal pain"),
    "tongue bit": ("tongue_bite", "Tongue biting"),
    "bit her tongue": ("tongue_bite", "Tongue biting"),
    "bit his tongue": ("tongue_bite", "Tongue biting"),
    "tongue lacer": ("tongue_bite", "Tongue biting"),
    "postictal": ("postictal_state", "Postictal confusion"),
    "post-ictal": ("postictal_state", "Postictal confusion"),
    "epilepsy": ("seizure_history", "Known epilepsy / seizure disorder"),
    "seizure disorder": ("seizure_history", "Known epilepsy / seizure disorder"),
    "epigastric": ("epigastric_pain", "Epigastric pain"),
    "radiating to the back": ("pain_radiating_to_back", "Pain radiating to the back"),
    "radiates to the back": ("pain_radiating_to_back", "Pain radiating to the back"),
    "radiating to back": ("pain_radiating_to_back", "Pain radiating to the back"),
    "radiates to back": ("pain_radiating_to_back", "Pain radiating to the back"),
    "radiating through to the back": ("pain_radiating_to_back", "Pain radiating to the back"),
    "elevated lipase": ("lipase_elevated", "Lipase > 3x upper limit of normal"),
    "lipase elevated": ("lipase_elevated", "Lipase > 3x upper limit of normal"),
    "alcohol abuse": ("alcohol_use", "Heavy alcohol use"),
    "alcohol use disorder": ("alcohol_use", "Heavy alcohol use"),
    "etoh abuse": ("alcohol_use", "Heavy alcohol use"),
    "heavy drinking": ("alcohol_use", "Heavy alcohol use"),
    "cholelithiasis": ("gallstones", "Gallstones"),
    "gallstone": ("gallstones", "Gallstones"),
    "peripancreatic": ("ct_pancreatitis", "CT/US: pancreatic inflammation"),
    "pancreatic edema": ("ct_pancreatitis", "CT/US: pancreatic inflammation"),
    "pancreatic inflammation": ("ct_pancreatitis", "CT/US: pancreatic inflammation"),
    "right upper quadrant": ("ruq_pain", "Right upper quadrant pain / tenderness"),
    "ruq": ("ruq_pain", "Right upper quadrant pain / tenderness"),
    "murphy": ("murphy_sign", "Murphy sign"),
    "pericholecystic": ("us_cholecystitis", "Ultrasound: wall thickening / pericholecystic fluid / sonographic Murphy"),
    "gallbladder wall thickening": ("us_cholecystitis",
                                    "Ultrasound: wall thickening / pericholecystic fluid / sonographic Murphy"),
    "heartburn": ("heartburn", "Heartburn / acid reflux symptoms"),
    "acid reflux": ("heartburn", "Heartburn / acid reflux symptoms"),
    "regurgitation of food": ("heartburn", "Heartburn / acid reflux symptoms"),
    "gerd": ("gerd_history", "Known GERD"),
    "after eating": ("pain_with_meals", "Pain related to meals"),
    "postprandial": ("pain_with_meals", "Pain related to meals"),
    "dyspepsia": ("dyspepsia", "Dyspepsia / indigestion"),
    "indigestion": ("dyspepsia", "Dyspepsia / indigestion"),
    "nsaid": ("nsaid_use", "NSAID use"),
    "ibuprofen": ("nsaid_use", "NSAID use"),
    "naproxen": ("nsaid_use", "NSAID use"),
    "h. pylori": ("h_pylori", "H. pylori"),
    "h pylori": ("h_pylori", "H. pylori"),
    "helicobacter": ("h_pylori", "H. pylori"),
    "leaning forward": ("positional_chest_pain", "Positional chest pain (better leaning forward)"),
    "worse lying flat": ("positional_chest_pain", "Positional chest pain (better leaning forward)"),
    "positional chest pain": ("positional_chest_pain", "Positional chest pain (better leaning forward)"),
    "friction rub": ("friction_rub", "Pericardial friction rub"),
    "pericardial rub": ("friction_rub", "Pericardial friction rub"),
    "diffuse st elevation": ("diffuse_st_elevation", "Diffuse ST elevation / PR depression"),
    "pr depression": ("diffuse_st_elevation", "Diffuse ST elevation / PR depression"),
    "pericardial effusion": ("pericardial_effusion", "Pericardial effusion"),
}

_GLUCOSE = re.compile(r"\b(?:glucose|glu|blood sugar|bg|fingerstick)\s*(?:is|was|of|:|-)?\s*(\d{2,4})\b")
_LIPASE = re.compile(r"\blipase\s*(?:is|was|of|:|-)?\s*(\d{2,5})\b")
_ANION_GAP = re.compile(r"\b(?:anion gap|\bag\b)\s*(?:is|was|of|:|-)?\s*(\d{1,2})\b")
LIPASE_THRESHOLD = 180.0      # ~3x a typical upper limit of 60 U/L
GLUCOSE_THRESHOLD = 250.0
ANION_GAP_THRESHOLD = 16.0


def _first_number(pattern: re.Pattern, text: str) -> float | None:
    match = pattern.search(text)
    return float(match.group(1)) if match else None


def augment_findings(lowered: str, findings_by_key: dict[str, ClinicalFinding]) -> None:
    """Numeric findings for the new diagnoses (glucose, lipase, anion gap). Called by the keyword extractor."""
    def put(key: str, label: str, present: bool) -> None:
        findings_by_key[key] = ClinicalFinding(key=key, label=label, present=present)

    glucose = _first_number(_GLUCOSE, lowered)
    if glucose is not None and glucose >= 40:
        put("hyperglycemia_severe", "Severe hyperglycemia (glucose >= 250 mg/dL)", glucose >= GLUCOSE_THRESHOLD)
    lipase = _first_number(_LIPASE, lowered)
    if lipase is not None:
        put("lipase_elevated", "Lipase > 3x upper limit of normal", lipase >= LIPASE_THRESHOLD)
    gap = _first_number(_ANION_GAP, lowered)
    if gap is not None and gap >= ANION_GAP_THRESHOLD and "metabolic_acidosis_signal" not in findings_by_key:
        put("metabolic_acidosis_signal", "Metabolic acidosis", True)


# ---------------------------------------------------------------------------- candidate-generation rules
# slug: (syndrome families, explanatory keys, required-any trigger keys)
RULES: dict[str, tuple[tuple[str, ...], set[str], set[str]]] = {
    "copd_exacerbation": (("respiratory",), {"dyspnea", "wheeze", "prolonged_expiration", "hypercapnia", "copd_history",
                                             "increased_work_of_breathing", "hypoxemia", "purulent_sputum"},
                          {"copd_history", "hypercapnia"}),
    "asthma_exacerbation": (("respiratory",), {"dyspnea", "wheeze", "prolonged_expiration", "asthma_history",
                                               "increased_work_of_breathing"},
                            {"wheeze", "prolonged_expiration"}),  # an active bronchospasm sign, not history alone
    "atrial_fibrillation": (("cardiac",), {"atrial_fibrillation_rhythm", "palpitations", "tachycardia", "dyspnea"},
                            {"atrial_fibrillation_rhythm"}),
    "aortic_dissection": (("cardiac", "respiratory"), {"tearing_pain", "pulse_deficit", "back_pain", "sudden_onset_pain",
                                                       "cxr_abnormal_mediastinum", "ct_aortic_dissection",
                                                       "focal_neurologic_finding", "hemodynamic_instability"},
                          {"tearing_pain", "pulse_deficit", "cxr_abnormal_mediastinum", "ct_aortic_dissection",
                           "sudden_onset_pain"}),
    "stroke": (("neurologic",), {"facial_droop_arm_drift_speech", "focal_neurologic_finding", "neuroimaging_stroke",
                                 "altered_mental_status", "headache"},
               {"facial_droop_arm_drift_speech", "neuroimaging_stroke", "focal_neurologic_finding"}),
    "pneumothorax": (("respiratory",), {"pneumothorax_imaging", "decreased_breath_sounds", "pleuritic_chest_pain",
                                        "dyspnea", "hypoxemia"},
                     {"pneumothorax_imaging"}),  # named on imaging
    "demand_ischemia": (("cardiac",), {"troponin_positive", "tachycardia", "hypoxemia", "severe_anemia",
                                       "hemodynamic_instability", "ecg_ischemia"},
                        {"troponin_positive"}),
    "aki": (("renal",), {"creatinine_elevated", "oliguria", "anuria", "bun_elevated", "hyperkalemia"},
            {"creatinine_elevated", "oliguria", "anuria"}),
    "dka": (("metabolic",), {"hyperglycemia_severe", "ketones_positive", "metabolic_acidosis_signal", "diabetes_history",
                             "kussmaul_respiration", "nausea_vomiting", "altered_mental_status"},
            {"ketones_positive", "kussmaul_respiration"}),  # ketosis, not hyperglycemia alone
    "seizure": (("neurologic",), {"seizure", "tongue_bite", "postictal_state", "seizure_history", "altered_mental_status"},
                {"seizure", "tongue_bite", "postictal_state", "seizure_history"}),
    "pancreatitis": (("abdominal",), {"epigastric_pain", "pain_radiating_to_back", "lipase_elevated", "nausea_vomiting",
                                      "ct_pancreatitis", "abdominal_pain"},
                     {"lipase_elevated", "ct_pancreatitis", "epigastric_pain", "pain_radiating_to_back"}),
    "cholecystitis": (("abdominal",), {"ruq_pain", "murphy_sign", "gallstones", "us_cholecystitis", "fever",
                                       "nausea_vomiting", "abdominal_pain"},
                      {"ruq_pain", "murphy_sign", "us_cholecystitis", "gallstones"}),
    "gerd": (("abdominal", "cardiac"), {"heartburn", "pain_with_meals", "gerd_history", "epigastric_pain"},
             {"heartburn", "gerd_history", "pain_with_meals"}),
    "peptic_ulcer_gastritis": (("abdominal", "gi_bleed"), {"epigastric_pain", "dyspepsia", "nsaid_use", "h_pylori",
                                                           "nausea_vomiting"},
                               {"epigastric_pain", "dyspepsia", "h_pylori"}),
    "pericarditis": (("cardiac",), {"positional_chest_pain", "friction_rub", "diffuse_st_elevation",
                                    "pericardial_effusion", "pleuritic_chest_pain"},
                     {"positional_chest_pain", "friction_rub", "diffuse_st_elevation", "pericardial_effusion"}),
}

SYNDROME_WEIGHTS: dict[str, dict[str, float]] = {
    "respiratory": {"wheeze": 0.4, "prolonged_expiration": 0.35, "copd_history": 0.22, "asthma_history": 0.22,
                    "hypercapnia": 0.35, "increased_work_of_breathing": 0.35, "decreased_breath_sounds": 0.3,
                    "pneumothorax_imaging": 0.5},
    "cardiac": {"atrial_fibrillation_rhythm": 0.4, "palpitations": 0.3, "tearing_pain": 0.4, "pulse_deficit": 0.35,
                "positional_chest_pain": 0.3, "friction_rub": 0.35, "diffuse_st_elevation": 0.35,
                "pericardial_effusion": 0.3},
    "neurologic": {"facial_droop_arm_drift_speech": 0.5, "neuroimaging_stroke": 0.5, "tongue_bite": 0.35,
                   "postictal_state": 0.4, "seizure_history": 0.3},
    "metabolic": {"hyperglycemia_severe": 0.4, "ketones_positive": 0.45, "kussmaul_respiration": 0.3},
    "abdominal": {"epigastric_pain": 0.45, "ruq_pain": 0.45, "murphy_sign": 0.4, "lipase_elevated": 0.5,
                  "pain_radiating_to_back": 0.25, "nausea_vomiting": 0.22, "gallstones": 0.35,
                  "us_cholecystitis": 0.5, "ct_pancreatitis": 0.5, "heartburn": 0.4, "dyspepsia": 0.35,
                  "abdominal_pain": 0.35},
}
ABDOMINAL_COMPLAINT_PATTERNS: tuple[str, ...] = ("abdominal pain", "epigastric", "right upper quadrant", "heartburn",
                                                 "nausea", "vomiting")

# ------------------------------------------------------------------------------- ontology mechanism links
MECHANISM_LINKS: dict[str, tuple[str, ...]] = {
    "copd_exacerbation": ("obstructive_physiology",),
    "asthma_exacerbation": ("obstructive_physiology",),
    "atrial_fibrillation": ("impaired_contractility",),
    "aortic_dissection": ("thrombotic_ischemic_tendency", "low_effective_arterial_volume"),
    "stroke": ("thrombotic_ischemic_tendency",),
    "pneumothorax": ("obstructive_physiology",),
    "demand_ischemia": ("impaired_contractility",),
    "aki": ("metabolic_derangement",),
    "dka": ("metabolic_derangement", "low_effective_arterial_volume"),
    "seizure": ("metabolic_derangement",),
    "pancreatitis": ("distributive_physiology",),
    "cholecystitis": ("distributive_physiology",),
    "pericarditis": ("distributive_physiology",),
}

FINDING_FAMILIES: dict[str, tuple[str, ...]] = {
    "airflow_obstruction": ("wheeze", "prolonged_expiration", "hypercapnia", "increased_work_of_breathing",
                            "kussmaul_respiration"),
    "chronic_history": ("copd_history", "asthma_history", "smoking_history", "diabetes_history", "seizure_history",
                        "gerd_history", "alcohol_use", "nsaid_use", "h_pylori", "gallstones"),
    "rhythm": ("atrial_fibrillation_rhythm", "palpitations"),
    "aortic": ("tearing_pain", "sudden_onset_pain", "pulse_deficit", "back_pain", "cxr_abnormal_mediastinum",
               "ct_aortic_dissection", "diastolic_murmur"),
    "focal_neuro_vascular": ("facial_droop_arm_drift_speech", "neuroimaging_stroke", "headache"),
    "ictal": ("tongue_bite", "postictal_state"),
    "pleural": ("pneumothorax_imaging", "decreased_breath_sounds"),
    "ketoacidosis": ("hyperglycemia_severe", "ketones_positive"),
    "abdominal": ("epigastric_pain", "pain_radiating_to_back", "lipase_elevated", "nausea_vomiting", "ct_pancreatitis",
                  "ruq_pain", "murphy_sign", "us_cholecystitis", "abdominal_pain", "heartburn", "pain_with_meals",
                  "dyspepsia"),
    "pericardial": ("positional_chest_pain", "friction_rub", "diffuse_st_elevation", "pericardial_effusion"),
}

# ---------------------------------------------------------------------------- priors: ICD -> slug (SQL)
# Placed BEFORE the original rules in scripts/build_ed_priors.py where order matters (type 2 MI before ACS;
# bleeding ulcers stay upper GI bleed because that rule comes first).
ICD_RULES_BEFORE: tuple[tuple[str, str, str], ...] = (
    ("demand_ischemia", r"^(I21A1|I248)", r"^41189"),
)
ICD_RULES_AFTER: tuple[tuple[str, str, str], ...] = (
    ("copd_exacerbation", r"^(J440|J441)", r"^(49121|49122)"),
    ("asthma_exacerbation", r"^J45(2[12]|3[12]|4[12]|5[12]|90[12])", r"^493[0-9][12]"),
    ("atrial_fibrillation", r"^I48(0|1|2|91)", r"^42731"),
    ("aortic_dissection", r"^I710", r"^4410"),
    ("stroke", r"^I6[0-3]", r"^(430|431|43[34][0-9]1|436)"),
    ("pneumothorax", r"^J93", r"^512"),
    ("aki", r"^N17", r"^584"),
    ("dka", r"^E1[0-3]1", r"^2501"),
    ("seizure", r"^(G40|G41|R569)", r"^(345|7803)"),
    ("pancreatitis", r"^K85", r"^5770"),
    ("cholecystitis", r"^(K81|K800|K801|K804)", r"^(575[01]|574[0134])"),
    ("gerd", r"^K21", r"^53081"),
    ("peptic_ulcer_gastritis", r"^(K2[5-8]|K29)", r"^(53[1-4]|535)"),
    ("pericarditis", r"^(I30|I314)", r"^(420|4233)"),
)

# --------------------------------------------------------------------------------------- test-level LRs
# How existing tests inform the new diagnoses (estimated). Used only by the expected-loss layer (core/expected_loss.py);
# the main engine's test catalog is unchanged so its next-best-test behaviour is not disturbed.
TEST_LRS: dict[str, dict[str, tuple[float, float]]] = {
    "ecg": {"atrial_fibrillation": (15.0, 0.05), "pericarditis": (5.0, 0.5), "demand_ischemia": (1.5, 0.8)},
    "hs_troponin": {"demand_ischemia": (8.0, 0.05), "pericarditis": (1.3, 0.9)},
    "cxr": {"aortic_dissection": (1.35, 0.3), "pneumothorax": (10.0, 0.5), "copd_exacerbation": (1.3, 0.9)},
    "basic_metabolic_panel": {"aki": (4.0, 0.15), "dka": (3.0, 0.3)},
    "bedside_echo": {"pericarditis": (4.0, 0.6), "aortic_dissection": (3.0, 0.7), "pneumothorax": (10.0, 0.3)},
}

# ------------------------------------------------------------------------------------- benchmark labels
DIRECT_CATEGORIES: dict[str, str] = {
    "COPD": "copd_exacerbation",
    "Asthma": "asthma_exacerbation",
    "Atrial Fibrillation": "atrial_fibrillation",
    "Aortic Dissection": "aortic_dissection",
    "Stroke": "stroke",
    "Epilepsy": "seizure",
    "Gastro-oesophageal Reflux Disease": "gerd",
    "Peptic Ulcer Disease": "peptic_ulcer_gastritis",
    "Gastritis": "peptic_ulcer_gastritis",
}
DIRECT_SUBCATEGORY_OVERRIDES: dict[str, str] = {"COPD Asthma": "copd_exacerbation"}

LABEL_LEAK_TERMS: dict[str, tuple[str, ...]] = {
    "copd_exacerbation": ("copd exacerbation", "copd flare", "aecopd"),
    "asthma_exacerbation": ("asthma exacerbation", "asthma flare", "status asthmaticus"),
    "atrial_fibrillation": ("afib with rvr", "atrial fibrillation with rapid", "af with rvr"),
    "aortic_dissection": ("aortic dissection", "type a dissection", "type b dissection"),
    "stroke": ("stroke", "cva", "cerebral infarct"),
    "seizure": ("seizure", "status epilepticus"),
    "gerd": ("gerd", "reflux"),
    "peptic_ulcer_gastritis": ("peptic ulcer", "gastritis", "duodenal ulcer", "gastric ulcer"),
}

SDBENCH_INCLUDE_RULES: tuple[tuple[str, str], ...] = (
    ("aortic_dissection", r"aortic dissection"),
    ("copd_exacerbation", r"copd exacerbation|exacerbation of copd|chronic obstructive pulmonary disease exacerbation"),
    ("asthma_exacerbation", r"asthma exacerbation|status asthmaticus"),
    ("atrial_fibrillation", r"atrial fibrillation"),
    ("stroke", r"\b(ischemic|hemorrhagic) stroke\b|cerebral infarct|intracerebral hemorrhage|\bstroke\b"),
    ("pneumothorax", r"pneumothorax"),
    ("dka", r"diabetic ketoacidosis|\bdka\b|hyperosmolar hyperglycemic"),
    ("seizure", r"seizure|status epilepticus|epilepsy"),
    ("pancreatitis", r"pancreatitis"),
    ("cholecystitis", r"cholecystitis|choledocholithiasis|cholangitis|biliary colic"),
    ("pericarditis", r"pericarditis|pericardial effusion|tamponade"),
    ("peptic_ulcer_gastritis", r"(peptic ulcer|gastritis|duodenal ulcer|gastric ulcer)(?!.*(bleed|hemorrhage))"),
    ("gerd", r"\bgerd\b|gastroesophageal reflux|esophagitis"),
)
