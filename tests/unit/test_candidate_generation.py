from __future__ import annotations

from agent.orchestrator import PRIORIXOrchestrator
from utils.config import Settings


def _orchestrator() -> PRIORIXOrchestrator:
    return PRIORIXOrchestrator(
        settings=Settings(_env_file=None, allow_live_llm=False, default_model_provider="offline")
    )


def test_cardiopulmonary_case_suppresses_irrelevant_neuro_and_gi_bleed_tail() -> None:
    report = _orchestrator().analyze_text_case(
        "cardiopulm-gold",
        (
            "A 67-year-old woman with metastatic breast cancer on chemotherapy, CKD stage 3, and HFpEF presents "
            "with 18 hours of dyspnea, pleuritic chest pain, low-grade fever, blood-streaked sputum, and new right calf discomfort. "
            "T 38.1, HR 116, BP 102/64, RR 28, SpO2 89% room air improving to 94% on 2L. Exam: mild respiratory distress, crackles right base, "
            "trace bilateral edema, right calf 2 cm larger and mildly tender, mildly elevated JVP. Labs: WBC 15.2, Hgb 10.8, platelets 210, "
            "creatinine 2.0 from baseline 1.3, BNP 780, mildly elevated but flat hs-troponin, lactate 1.7, D-dimer 3200. ECG sinus tachycardia. "
            "Chest x-ray with new right lower lobe opacity and small pleural effusion. Bedside echo with preserved LV systolic function, "
            "mildly enlarged RV, no clear septal bowing. Lung ultrasound with focal right basilar consolidation and scattered bilateral B-lines."
        ),
    )

    slugs = [entry.slug for entry in report.differential.ranked]
    assert {"pneumonia", "heart_failure", "pe"} <= set(slugs)
    assert "acs" in slugs
    assert "hsv_encephalitis" not in slugs
    assert "non_hsv_temporal_encephalitis" not in slugs
    assert "upper_gi_bleed" not in slugs


def test_neurologic_case_does_not_surface_cardiopulmonary_tail_without_triggers() -> None:
    report = _orchestrator().analyze_text_case(
        "neuro-gold",
        (
            "8-year-old woman presents with altered mental status. Brain MRI shows unilateral mesial temporal lobe "
            "FLAIR hyperintensity and enhancement. LP more than 72 hours after symptom onset shows no pleocytosis and negative HSV PCR. "
            "EEG shows diffuse slowing without periodic lateralized epileptiform discharges. Repeat LP 3 to 7 days later again shows "
            "no pleocytosis and negative HSV PCR. Creatinine is rising during empiric IV acyclovir."
        ),
    )

    slugs = [entry.slug for entry in report.differential.ranked]
    assert {"hsv_encephalitis", "non_hsv_temporal_encephalitis"} <= set(slugs)
    assert "pe" not in slugs
    assert "pneumonia" not in slugs
    assert "heart_failure" not in slugs
    assert "upper_gi_bleed" not in slugs


def test_mixed_process_case_preserves_dual_pathology_after_pruning() -> None:
    report = _orchestrator().analyze_text_case(
        "mixed-gold",
        (
            "A 72-year-old woman with HFrEF (EF 30%), CKD4, atrial fibrillation on apixaban, diabetes, and CAD presents with 2 days of worsening dyspnea, "
            "dark stools, poor intake, oliguria, and confusion. She has worsening leg edema and recently had her torsemide increased while also taking ibuprofen. "
            "Vitals show T 37.9°C, HR 122 irregular, BP 88/54, RR 28, SpO2 90% on 4 L. Exam shows elevated JVP, bibasilar crackles, 2+ edema, cool legs, "
            "delayed capillary refill, and melena. Labs show hemoglobin 7.4 from a baseline of 10.8, sodium 126, potassium 5.9, bicarbonate 17, BUN 78, "
            "creatinine 3.6 from a baseline of 2.1, lactate 3.8, BNP 3100, and urine sodium 14. Chest x-ray shows bilateral interstitial-alveolar opacities, "
            "small pleural effusions, and cardiomegaly. Bedside ultrasound shows a plethoric IVC, diffuse B-lines, and reduced LV systolic function."
        ),
    )

    slugs = [entry.slug for entry in report.differential.ranked]
    assert "heart_failure" in slugs
    assert "upper_gi_bleed" in slugs
    assert "hsv_encephalitis" not in slugs
    assert "non_hsv_temporal_encephalitis" not in slugs
