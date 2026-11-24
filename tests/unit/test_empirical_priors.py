"""Tests for presenting-complaint parsing, empirical prior lookup, and the open-world (unlisted) differential."""

from __future__ import annotations

import math

import pytest

from agent.orchestrator import PRIORIXOrchestrator
from evidence.complaints import Presentation, classify_complaint, parse_presentation
from evidence.empirical_priors import EmpiricalPriorModel, age_band, default_prior_model
from utils.config import Settings


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("abd pain, n/v", "abdominal_pain"),
        ("Chest pain, dyspnea", "chest_pain"),  # earliest match wins
        ("dyspnea, chest pain", "dyspnea"),
        ("s/p fall", "fall_trauma"),
        ("BRBPR", "gi_bleed"),
        ("SOB", "dyspnea"),
        ("altered mental status, transfer", "altered_mental_status"),
        ("r flank pain", "urinary"),
        ("presyncope", "syncope"),
        ("lightheaded", "dizziness"),
        ("transfer", "other_complaint"),
        ("", "other_complaint"),
    ],
)
def test_classify_triage_style_complaints(text, expected):
    assert classify_complaint(text) == expected


def test_parse_presentation_from_vignette_and_note():
    vignette = parse_presentation("A 34-year-old woman presents with chest pain.")
    assert vignette == Presentation(complaint="chest_pain", age_years=34, sex="F")
    # Discharge-note style: masked age, chief complaint section, sex from pronouns.
    note = parse_presentation("Chief Complaint: Shortness of breath\n\nHistory of Present Illness: Mr. ___ is a ___ man")
    assert note.complaint == "dyspnea" and note.sex == "M" and note.age_years is None


def test_age_bands():
    assert [age_band(a) for a in (17, 18, 39, 40, 64, 65, 79, 80, None)] == [
        None, "18-39", "18-39", "40-64", "40-64", "65-79", "65-79", "80+", None
    ]


def _toy_model() -> EmpiricalPriorModel:
    def p(acs, other):
        return {"acs": acs, "other": other}

    return EmpiricalPriorModel(
        {
            "classes": ["acs", "other"],
            "table": {
                "overall": {"*": {"n": 1000, "p": p(0.02, 0.98)}},
                "complaint": {"chest_pain": {"n": 300, "p": p(0.15, 0.85)}},
                "complaint_sex": {"chest_pain|M": {"n": 150, "p": p(0.2, 0.8)}},
                "complaint_age_sex": {"chest_pain|80+|M": {"n": 40, "p": p(0.25, 0.75)}},
            },
        }
    )


def test_lookup_backs_off_to_the_most_specific_available_cell():
    model = _toy_model()
    assert model.lookup(Presentation("chest_pain", 85, "M")).level == "complaint_age_sex"
    assert model.lookup(Presentation("chest_pain", 50, "M")).level == "complaint_sex"  # no 40-64 cell
    assert model.lookup(Presentation("chest_pain", None, None)).level == "complaint"
    looked_up = model.lookup(Presentation("headache", 50, "F"))
    assert looked_up.level == "overall" and math.isclose(looked_up.unlisted, 0.98)


def test_shipped_prior_table_is_well_formed():
    model = default_prior_model()
    assert model.payload["excluded_benchmark_subjects"] > 0  # benchmark patients never informed the priors
    for level in model.table.values():
        for cell in level.values():
            assert cell["n"] >= model.payload["min_cell_n"] or cell is model.table["overall"]["*"]
            assert math.isclose(sum(cell["p"].values()), 1.0, abs_tol=1e-3)


def _report(text: str, empirical: bool):
    settings = Settings(_env_file=None, allow_live_llm=False, default_model_provider="offline",
                        empirical_priors_enabled=empirical)
    return PRIORIXOrchestrator(settings=settings).analyze_text_case("prior-test", text)


def test_closed_world_mode_is_unchanged_by_default():
    differential = _report("A 34-year-old woman presents with chest pain.", empirical=False).differential
    assert differential.unlisted_mass is None and differential.prior_source is None
    assert math.isclose(sum(entry.posterior for entry in differential.ranked), 1.0, abs_tol=1e-6)


def test_open_world_mode_conditions_on_age_sex_and_keeps_mass_honest():
    young_woman = _report("A 34-year-old woman presents with chest pain.", empirical=True).differential
    old_man = _report("A 82-year-old man presents with chest pain.", empirical=True).differential
    for differential in (young_woman, old_man):
        named = sum(entry.posterior for entry in differential.ranked)
        assert math.isclose(named + differential.unlisted_mass, 1.0, abs_tol=1e-6)
        assert "chest_pain" in differential.prior_source
    assert young_woman.ranked[0].slug == "pe" and old_man.ranked[0].slug == "acs"
    assert young_woman.unlisted_mass > 0.5  # a bare complaint should not produce a confident named diagnosis


def test_strong_evidence_still_concentrates_mass():
    differential = _report(
        "65 year old man with crushing substernal chest pressure radiating to the left arm, diaphoresis. "
        "Troponin 2.3. ECG with ST depression.",
        empirical=True,
    ).differential
    assert differential.ranked[0].slug == "acs" and differential.ranked[0].posterior > 0.8
    assert differential.unlisted_mass < 0.1
