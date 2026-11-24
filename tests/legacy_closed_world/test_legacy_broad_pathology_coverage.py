from __future__ import annotations

from agent.orchestrator import PRIORIXOrchestrator
from utils.config import Settings


def _orchestrator() -> PRIORIXOrchestrator:
    return PRIORIXOrchestrator(
        settings=Settings(_env_file=None, allow_live_llm=False, default_model_provider="offline")
    )


def test_renal_metabolic_case_surfaces_coherent_non_cardiopulmonary_branches() -> None:
    report = _orchestrator().analyze_text_case(
        "broad-renal-metabolic-1",
        (
            "A 78-year-old man with BPH, CKD stage 3, diabetes, and chronic lisinopril plus recent ibuprofen use presents with "
            "confusion, oliguria progressing to anuria, lower abdominal discomfort, and suprapubic fullness. No cough, pleuritic chest pain, "
            "or melena. Labs show sodium 126, potassium 6.1, bicarbonate 17, serum osmolality 268, BUN 62, and creatinine 3.8 from 1.5."
        ),
    )

    slugs = [entry.slug for entry in report.differential.ranked]
    assert "urinary_obstruction" in slugs
    assert "metabolic_encephalopathy" in slugs
    assert "iatrogenic_medication_toxicity" in slugs
    assert "hsv_encephalitis" not in slugs
    assert "upper_gi_bleed" not in slugs

    test_slugs = [recommendation.slug for recommendation in report.next_best_tests]
    assert "renal_bladder_ultrasound" in test_slugs
    assert "basic_metabolic_panel" in test_slugs

    action_slugs = [action.slug for action in report.action_ranking]
    assert "electrolyte_stabilization_review" in action_slugs
    assert "urinary_decompression_review" in action_slugs


def test_urosepsis_case_stays_in_infectious_renal_cluster() -> None:
    report = _orchestrator().analyze_text_case(
        "broad-urosepsis-1",
        (
            "An 82-year-old woman presents with fever, dysuria, flank pain, confusion, and hypotension. "
            "WBC 18.4, creatinine 2.4 from 1.1, lactate 3.2, and urine with pyuria and nitrite positive findings. "
            "No pleuritic chest pain, no focal chest opacity, and no melena."
        ),
    )

    slugs = [entry.slug for entry in report.differential.ranked]
    assert "pyelonephritis_urosepsis" in slugs[:3]
    assert "hsv_encephalitis" not in slugs
    assert "upper_gi_bleed" not in slugs

    test_slugs = [recommendation.slug for recommendation in report.next_best_tests]
    assert "urinalysis" in test_slugs or "blood_cultures" in test_slugs
