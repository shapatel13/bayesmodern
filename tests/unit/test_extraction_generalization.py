from __future__ import annotations

from llm.extraction import extract_context_from_text
from utils.config import Settings


def test_keyword_extraction_expands_neuro_renal_metabolic_and_tox_signals() -> None:
    context = extract_context_from_text(
        case_id="extract-general-1",
        note_text=(
            "Confusion with neck stiffness and photophobia. Dysuria, flank pain, suprapubic fullness, and anuria. "
            "Patient is on lisinopril, torsemide, and ibuprofen with recent torsemide dose increased. "
            "Potassium 6.1, bicarbonate 17, serum osmolality 268, creatinine 3.8."
        ),
        settings=Settings(_env_file=None, allow_live_llm=False),
    )

    findings = {finding.key for finding in context.findings if finding.present}

    assert {
        "altered_mental_status",
        "neck_stiffness",
        "photophobia",
        "dysuria",
        "flank_pain",
        "suprapubic_fullness",
        "anuria",
        "hyperkalemia",
        "metabolic_acidosis_signal",
        "hypoosmolar_state",
        "creatinine_elevated",
        "nephrotoxin_exposure",
        "ace_inhibitor_exposure",
        "diuretic_exposure",
        "diuretic_escalation",
    } <= findings

    assert {"lisinopril", "torsemide", "ibuprofen"} <= set(context.medications)
    assert context.renal_impairment is True


def test_keyword_extraction_handles_negated_symptom_lists() -> None:
    context = extract_context_from_text(
        case_id="extract-general-2",
        note_text="No cough, pleuritic chest pain, or melena. Dysuria and suprapubic fullness are present.",
        settings=Settings(_env_file=None, allow_live_llm=False),
    )

    findings = {finding.key: finding.present for finding in context.findings}

    assert findings["pleuritic_chest_pain"] is False
    assert findings["melena"] is False
    assert findings["dysuria"] is True
    assert findings["suprapubic_fullness"] is True
