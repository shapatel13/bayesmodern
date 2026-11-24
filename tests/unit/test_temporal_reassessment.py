from __future__ import annotations

from llm.structured_output import ResearchReport
from core.temporal_reassessment import build_reassessment_delta


def _report(*, heart_failure: float, pe: float, top_action_score: float) -> ResearchReport:
    return ResearchReport.model_validate(
        {
            "context": {
                "case_id": "temporal-demo",
                "findings": [],
            },
            "differential": {
                "ranked": [
                    {
                        "slug": "heart_failure",
                        "name": "Acute Decompensated Heart Failure",
                        "prior": 0.2,
                        "posterior": heart_failure,
                        "interval_low": max(0.0, heart_failure - 0.03),
                        "interval_high": min(1.0, heart_failure + 0.03),
                        "evidence_for": [],
                        "evidence_against": [],
                        "symptom_coverage": 0.6,
                        "explaining_away": [],
                        "calibration_state": "moderately_uncertain",
                        "provenance_badges": [],
                    },
                    {
                        "slug": "pe",
                        "name": "Pulmonary Embolism",
                        "prior": 0.15,
                        "posterior": pe,
                        "interval_low": max(0.0, pe - 0.03),
                        "interval_high": min(1.0, pe + 0.03),
                        "evidence_for": [],
                        "evidence_against": [],
                        "symptom_coverage": 0.4,
                        "explaining_away": [],
                        "calibration_state": "moderately_uncertain",
                        "provenance_badges": [],
                    },
                ],
                "posterior_mass_top3": heart_failure + pe,
                "posterior_entropy": 0.5,
                "model_note": "demo",
            },
            "mechanism_states": {
                "ranked": [
                    {
                        "slug": "venous_congestion",
                        "name": "Venous Congestion",
                        "category": "cardiorenal",
                        "prior": 0.2,
                        "posterior": heart_failure,
                        "interval_low": max(0.0, heart_failure - 0.04),
                        "interval_high": min(1.0, heart_failure + 0.04),
                        "evidence_for": [],
                        "evidence_against": [],
                        "confidence_state": "moderately_uncertain",
                        "provenance_badges": [],
                    }
                ],
                "active_states": ["venous_congestion"],
                "mixed_physiology": False,
                "summary": "demo",
            },
            "next_best_tests": [
                {
                    "slug": "bedside_echo",
                    "name": "Bedside echocardiography",
                    "score": 0.4,
                    "expected_information_gain": 0.2,
                    "expected_posterior_movement": 0.2,
                    "mechanistic_information_gain": 0.2,
                    "expected_value_of_information": 0.2,
                    "stewardship_score": 0.2,
                    "total_burden_score": 0.3,
                    "value_per_burden": 0.6,
                    "cost_fit": "high_value_low_burden",
                    "cost_summary": "demo",
                    "disposition": "worth_it_now",
                    "discriminates_between": ["heart_failure", "pe"],
                    "rationale": "demo",
                    "lr_plus": 2.0,
                    "lr_minus": 0.5,
                }
            ],
            "action_ranking": [
                {
                    "slug": "gentle_diuresis",
                    "name": "Gentle diuretic trial",
                    "kind": "supportive_action",
                    "disposition": "do_now",
                    "score": top_action_score,
                    "expected_benefit": 0.7,
                    "expected_harm": 0.2,
                    "information_value": 0.1,
                    "burden": 0.2,
                    "target_diagnoses": ["heart_failure"],
                    "target_states": ["venous_congestion"],
                    "favored_because": ["it directly addresses venous congestion"],
                    "disfavored_because": [],
                    "rationale": "demo",
                }
            ],
            "triage": {
                "urgency": "urgent",
                "reasons": [],
                "admit_threshold_crossed": True,
                "icu_threshold_crossed": False,
            },
            "threshold_decision": {
                "action": "test",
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


def test_temporal_reassessment_tracks_differential_and_action_shift() -> None:
    baseline = _report(heart_failure=0.48, pe=0.22, top_action_score=0.41)
    updated = _report(heart_failure=0.31, pe=0.39, top_action_score=0.18)

    delta = build_reassessment_delta(baseline, updated)

    assert delta.available is True
    assert delta.differential_shift
    assert delta.action_shift or delta.summary
