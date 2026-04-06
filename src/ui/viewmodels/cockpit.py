from __future__ import annotations

from llm.structured_output import ResearchReport


_DISPOSITION_LABELS = {
    "worth_it_now": "Do now",
    "defer": "Can wait",
    "unnecessary": "Usually not helpful now",
    "already_answered": "Already done",
}


def _humanize_slug(value: str) -> str:
    special_cases = {
        "acs": "ACS",
        "pe": "PE",
        "pt_inr": "PT/INR",
        "plr_lvot_vti": "PLR with LVOT VTI",
        "hsv": "HSV",
        "icu": "ICU",
    }
    normalized = value.strip().lower()
    if normalized in special_cases:
        return special_cases[normalized]
    words = [special_cases.get(part, part.upper() if len(part) <= 4 else part.replace("_", " ")) for part in normalized.split("_")]
    return " ".join(word.title() if word.islower() and len(word) > 4 else word for word in words)


def _plain_test_value(report: ResearchReport, recommendation) -> str:
    target_states = [_humanize_slug(state) for state in recommendation.target_states[:2]]
    diagnoses = [_humanize_slug(diagnosis) for diagnosis in recommendation.discriminates_between[:2]]
    if target_states and diagnoses:
        return f"Clarifies {', '.join(target_states)} and helps separate {', '.join(diagnoses)}."
    if target_states:
        return f"Clarifies {', '.join(target_states)}."
    if diagnoses:
        return f"Helps separate {', '.join(diagnoses)}."
    if report.decision_quality.low_signal_case:
        return "Low-signal case: limited added value unless the clinical picture changes."
    return "Adds limited clarification."


def _plain_watchouts(recommendation) -> str:
    watchouts: list[str] = []
    if recommendation.risk_penalty >= 0.75:
        watchouts.append("higher safety burden")
    elif recommendation.risk_penalty >= 0.3:
        watchouts.append("some safety burden")
    if recommendation.direct_cost >= 500:
        watchouts.append("high direct cost")
    elif recommendation.direct_cost >= 100:
        watchouts.append("moderate direct cost")
    if recommendation.downstream_cost >= 500:
        watchouts.append("may trigger costly downstream workup")
    if not watchouts:
        return "No major downside signal."
    return ", ".join(watchouts).capitalize() + "."


def summarize_next_steps(report: ResearchReport) -> dict[str, object]:
    immediate = next((recommendation for recommendation in report.next_best_tests if recommendation.disposition == "worth_it_now"), None)
    deferred = next((recommendation for recommendation in report.next_best_tests if recommendation.disposition == "defer"), None)
    blocked = next((recommendation for recommendation in report.next_best_tests if recommendation.disposition == "unnecessary"), None)
    if immediate is not None:
        return {
            "headline": immediate.name,
            "status": "Do now",
            "message": _plain_test_value(report, immediate),
            "deferred_name": deferred.name if deferred is not None else None,
        }
    if deferred is not None:
        return {
            "headline": "No strong immediate test",
            "status": "Can wait",
            "message": f"If clarification is still needed after stabilization, {deferred.name} is the most informative deferred test. {_plain_test_value(report, deferred)}",
            "deferred_name": deferred.name,
        }
    if blocked is not None:
        return {
            "headline": "No strong additional test",
            "status": "Usually not helpful now",
            "message": f"{blocked.name} is the highest-ranked remaining option, but the current evidence says it is not likely to help right now.",
            "deferred_name": None,
        }
    return {
        "headline": "No recommendation",
        "status": "Unavailable",
        "message": "No candidate tests were available.",
        "deferred_name": None,
    }


def differential_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Diagnosis": entry.name,
            "Posterior": round(entry.posterior, 3),
            "Interval": f"{entry.interval_low:.2f} - {entry.interval_high:.2f}",
            "Coverage": round(entry.symptom_coverage, 2),
            "Calibration": entry.calibration_state,
        }
        for entry in report.differential.ranked
    ]


def next_test_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Test": recommendation.name,
            "Use": _DISPOSITION_LABELS.get(recommendation.disposition, recommendation.disposition.replace("_", " ")),
            "Why It Helps": _plain_test_value(report, recommendation),
            "Watchouts": _plain_watchouts(recommendation),
            "Cost": recommendation.direct_cost,
        }
        for recommendation in report.next_best_tests
    ]


def technical_next_test_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Test": recommendation.name,
            "Disposition": recommendation.disposition,
            "Info Gain": round(recommendation.expected_information_gain, 3),
            "Mechanism Gain": round(recommendation.mechanistic_information_gain, 3),
            "Stewardship": round(recommendation.stewardship_score, 3),
            "Target States": ", ".join(recommendation.target_states),
            "Direct Cost": recommendation.direct_cost,
            "Downstream Cost": recommendation.downstream_cost,
            "Risk Penalty": round(recommendation.risk_penalty, 2),
            "LR+": round(recommendation.lr_plus, 2),
            "LR-": round(recommendation.lr_minus, 2),
        }
        for recommendation in report.next_best_tests
    ]


def mechanism_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Mechanism State": estimate.name,
            "Posterior": round(estimate.posterior, 3),
            "Interval": f"{estimate.interval_low:.2f} - {estimate.interval_high:.2f}",
            "Confidence": estimate.confidence_state,
            "Evidence For": len(estimate.evidence_for),
            "Evidence Against": len(estimate.evidence_against),
        }
        for estimate in report.mechanism_states.ranked
    ]


def provenance_rows(report: ResearchReport) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for entry in report.differential.ranked:
        rows.append(
            {
                "Artifact": entry.name,
                "Badges": ", ".join(entry.provenance_badges),
            }
        )
    for estimate in report.mechanism_states.ranked:
        rows.append(
            {
                "Artifact": estimate.name,
                "Badges": ", ".join(estimate.provenance_badges),
            }
        )
    for recommendation in report.next_best_tests:
        rows.append(
            {
                "Artifact": recommendation.name,
                "Badges": ", ".join(recommendation.provenance_badges),
            }
        )
    return rows
