from __future__ import annotations

from llm.structured_output import ResearchReport
from ui.charts.probabilities import differential_figure
from ui.components.report_cards import headline_cards
from ui.viewmodels.cockpit import (
    action_rows,
    action_tradeoff_rows,
    build_clinician_brief,
    build_cost_consciousness_summary,
    build_differential_display,
    grouped_action_rows,
    grouped_next_test_rows,
    next_test_rows,
    reassessment_rows,
    summarize_action_plan,
    summarize_next_steps,
    technical_next_test_rows,
)


def _build_report(*, first_disposition: str = "defer") -> ResearchReport:
    return ResearchReport.model_validate(
        {
            "context": {
                "case_id": "demo",
                "specialty": "general_internal_medicine",
                "findings": [],
                "completed_tests": [],
                "comorbidities": [],
                "medications": [],
                "adverse_events": [],
                "symptoms_free_text": None,
                "age_years": None,
                "pregnant": False,
                "renal_impairment": True,
                "hemodynamic_instability": False,
                "critical_values_present": False,
                "safety_mode": "conservative",
            },
            "differential": {
                "ranked": [
                    {
                        "slug": "heart_failure",
                        "name": "Acute Decompensated Heart Failure",
                        "prior": 0.2,
                        "posterior": 0.31,
                        "interval_low": 0.28,
                        "interval_high": 0.34,
                        "evidence_for": [],
                        "evidence_against": [],
                        "symptom_coverage": 0.6,
                        "explaining_away": [],
                        "calibration_state": "fragile",
                        "provenance_badges": ["source:hard-coded"],
                    },
                    {
                        "slug": "pe",
                        "name": "Pulmonary Embolism",
                        "prior": 0.15,
                        "posterior": 0.24,
                        "interval_low": 0.22,
                        "interval_high": 0.26,
                        "evidence_for": [],
                        "evidence_against": [],
                        "symptom_coverage": 0.5,
                        "explaining_away": [],
                        "calibration_state": "fragile",
                        "provenance_badges": ["source:hard-coded"],
                    },
                ],
                "posterior_mass_top3": 0.55,
                "posterior_entropy": 0.5,
                "model_note": "demo",
            },
            "mechanism_states": {
                "ranked": [
                    {
                        "slug": "venous_congestion",
                        "name": "Venous Congestion",
                        "category": "hemodynamic",
                        "prior": 0.2,
                        "posterior": 0.92,
                        "interval_low": 0.88,
                        "interval_high": 0.95,
                        "evidence_for": [],
                        "evidence_against": [],
                        "confidence_state": "confident",
                        "provenance_badges": ["source:hard-coded"],
                    }
                ],
                "active_states": ["Venous Congestion"],
                "mixed_physiology": True,
                "summary": "Mixed physiology.",
                "model_note": "demo",
            },
            "next_best_tests": [
                {
                    "slug": "ctpa",
                    "name": "CT Pulmonary Angiography",
                    "score": 0.3,
                    "expected_information_gain": 0.25,
                    "expected_posterior_movement": 0.34,
                    "mechanistic_information_gain": 0.16,
                    "stewardship_score": 0.06,
                    "disposition": first_disposition,
                    "discriminates_between": ["pe"],
                    "target_states": ["obstructive_physiology", "thrombotic_ischemic_tendency"],
                    "rationale": "High-yield structural clarification.",
                    "lr_plus": 3.0,
                    "lr_minus": 0.3,
                    "direct_cost": 850,
                    "downstream_cost": 300,
                    "risk_penalty": 0.8,
                    "provenance_badges": ["source:hard-coded"],
                },
                {
                    "slug": "repeat_hemoglobin",
                    "name": "Repeat hemoglobin trend",
                    "score": 0.15,
                    "expected_information_gain": 0.08,
                    "expected_posterior_movement": 0.11,
                    "mechanistic_information_gain": 0.05,
                    "stewardship_score": 0.05,
                    "disposition": "worth_it_now",
                    "discriminates_between": ["upper_gi_bleed"],
                    "target_states": ["hemorrhagic_tendency_active_blood_loss"],
                    "rationale": "Helps clarify active blood loss.",
                    "lr_plus": 2.0,
                    "lr_minus": 0.4,
                    "direct_cost": 18,
                    "downstream_cost": 40,
                    "risk_penalty": 0.1,
                    "provenance_badges": ["source:hard-coded"],
                },
            ],
            "triage": {
                "urgency": "urgent",
                "reasons": ["demo"],
                "admit_threshold_crossed": True,
                "icu_threshold_crossed": False,
            },
            "threshold_decision": {
                "action": "icu_consider",
                "clinician_language": "demo",
                "plain_language": "demo",
            },
            "model_route": {
                "parser_model": "offline",
                "reasoning_model": "offline",
                "verifier_model": "offline",
                "mode": "offline",
            },
        }
    )


def test_differential_figure_shows_most_likely_at_top() -> None:
    figure = differential_figure(_build_report())
    assert figure.layout.yaxis.autorange == "reversed"


def test_headline_cards_show_no_immediate_test_when_best_option_is_deferred() -> None:
    report = _build_report(first_disposition="defer")
    cards = dict(headline_cards(report))
    assert cards["Next Step Now"] == "Repeat hemoglobin trend"


def test_next_step_summary_explains_when_only_deferred_test_exists() -> None:
    report = _build_report(first_disposition="defer").model_copy(
        update={
            "next_best_tests": [
                recommendation.model_copy(update={"disposition": "defer"})
                for recommendation in _build_report(first_disposition="defer").next_best_tests
            ]
        }
    )
    summary = summarize_next_steps(report)
    assert summary["headline"] == "No strong immediate test"
    assert "can wait" in str(summary["status"]).lower()


def test_clinician_and_technical_next_test_rows_are_both_available() -> None:
    report = _build_report()
    clinician_row = next_test_rows(report)[0]
    technical_row = technical_next_test_rows(report)[0]
    assert clinician_row["Use"] in {"Do now", "Can wait", "Usually not helpful now", "Already done"}
    assert "Value For Effort" in clinician_row
    assert "Why It Helps" in clinician_row
    assert "Cost Lens" in clinician_row
    assert technical_row["Disposition"] in {"worth_it_now", "defer", "unnecessary", "already_answered"}
    assert "Cost Fit" in technical_row
    assert "Expected Decision Value" in technical_row


def test_differential_display_collapses_low_support_tail_into_bucket_rows() -> None:
    report = _build_report().model_copy(
        update={
            "differential": _build_report().differential.model_copy(
                update={
                    "ranked": [
                        *_build_report().differential.ranked,
                        _build_report().differential.ranked[0].model_copy(
                            update={
                                "slug": "hsv_encephalitis",
                                "name": "HSV Encephalitis",
                                "category": "neuroinfectious",
                                "posterior": 0.012,
                                "fit_label": "weak_fit",
                                "why_included": ["Safety-conscious low-support alternative."],
                            }
                        ),
                        _build_report().differential.ranked[0].model_copy(
                            update={
                                "slug": "upper_gi_bleed",
                                "name": "Upper Gastrointestinal Bleeding",
                                "category": "gastrointestinal",
                                "posterior": 0.009,
                                "fit_label": "weak_fit",
                                "why_included": ["Safety-conscious low-support alternative."],
                            }
                        ),
                    ]
                }
            )
        }
    )

    display = build_differential_display(report, named_limit=3, low_support_threshold=0.025)
    assert display["hidden_count"] == 2
    assert any(row["Diagnosis"] == "Other low-support diagnoses" for row in display["display_rows"])


def test_clinician_brief_splits_result_into_three_plain_language_sections() -> None:
    brief = build_clinician_brief(_build_report())
    assert brief["what_i_think"]["headline"] == "Acute Decompensated Heart Failure"
    assert "Main physiology" in " ".join(brief["what_i_think"]["bullets"])
    assert brief["what_im_worried_about"]["headline"] == "Icu Consider"
    assert brief["what_to_do_now"]["headline"] == "Repeat hemoglobin trend"


def test_grouped_next_test_rows_bucket_tests_by_actionability() -> None:
    grouped = grouped_next_test_rows(_build_report())
    assert grouped["Do now"][0]["Test"] == "Repeat hemoglobin trend"
    assert grouped["Can wait"][0]["Test"] == "CT Pulmonary Angiography"


def test_cost_consciousness_summary_prefers_lower_burden_first_when_available() -> None:
    summary = build_cost_consciousness_summary(_build_report())
    assert "lower-burden" in summary["headline"].lower()
    assert any("Repeat hemoglobin trend" in bullet for bullet in summary["bullets"])


def test_action_viewmodels_present_action_first_when_available() -> None:
    report = _build_report().model_copy(
        update={
            "action_ranking": [
                {
                    "slug": "gentle_diuresis",
                    "name": "Gentle diuretic trial",
                    "kind": "supportive_action",
                    "category": "hemodynamic_support",
                    "disposition": "do_now",
                    "score": 0.71,
                    "expected_benefit": 0.8,
                    "expected_harm": 0.22,
                    "information_value": 0.1,
                    "burden": 0.28,
                    "target_diagnoses": ["heart_failure"],
                    "target_states": ["venous_congestion"],
                    "favored_because": ["it directly addresses venous congestion"],
                    "disfavored_because": ["it can worsen low effective arterial volume"],
                    "rationale": "Favored because it directly addresses venous congestion. Main caution: it can worsen low effective arterial volume.",
                    "provenance_badges": ["source:hard-coded"],
                }
            ],
            "action_tradeoffs": [
                {
                    "slug": "gentle_diuresis",
                    "name": "Gentle diuretic trial",
                    "role": "supportive action",
                    "benefit_summary": "it directly addresses venous congestion",
                    "harm_summary": "it can worsen low effective arterial volume",
                }
            ],
        }
    )

    summary = summarize_action_plan(report)
    grouped = grouped_action_rows(report)
    row = action_rows(report)[0]
    tradeoff = action_tradeoff_rows(report)[0]

    assert summary["headline"] == "Gentle diuretic trial"
    assert grouped["Do now"][0]["Action"] == "Gentle diuretic trial"
    assert row["Type"] == "Supportive action"
    assert tradeoff["Benefit"] == "it directly addresses venous congestion"


def test_reassessment_rows_surface_temporal_delta() -> None:
    report = _build_report().model_copy(
        update={
            "reassessment_delta": {
                "available": True,
                "summary": "The differential moved after the update.",
                "differential_shift": ["Pulmonary Embolism rose by about 12 percentage points."],
                "mechanism_shift": ["Obstructive physiology rose by about 15 percentage points."],
                "decision_shift": ["Threshold framing changed from test to treat."],
                "action_shift": ["Comprehensive bedside echo rose by about 20 percentage points."],
                "tests_no_longer_needed": ["Repeat hemoglobin trend"],
                "new_tests_now_worthwhile": ["CT Pulmonary Angiography"],
            }
        }
    )

    rows = reassessment_rows(report)
    assert rows["Differential Shift"][0].startswith("Pulmonary Embolism rose")
    assert rows["New Tests Worthwhile"][0] == "CT Pulmonary Angiography"
