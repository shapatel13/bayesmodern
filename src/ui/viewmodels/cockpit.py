from __future__ import annotations

from llm.structured_output import ResearchReport
from core.models import ActionRecommendation, ActionTradeoff, ReassessmentDelta


_DISPOSITION_LABELS = {
    "worth_it_now": "Do now",
    "defer": "Can wait",
    "unnecessary": "Usually not helpful now",
    "already_answered": "Already done",
}
_ACTION_DISPOSITION_LABELS = {
    "do_now": "Do now",
    "reasonable_next_step": "Reasonable next step",
    "consider_if_condition_worsens": "Consider if condition worsens",
    "low_value_right_now": "Low value right now",
    "potentially_harmful": "Potentially harmful in this physiology",
}
_ACTION_KIND_LABELS = {
    "supportive_action": "Supportive action",
    "diagnostic_action": "Diagnostic action",
    "escalation_step": "Escalation step",
}
_COST_FIT_LABELS = {
    "high_value_low_burden": "High value, low burden",
    "reasonable_step_up": "Reasonable step-up",
    "expensive_but_justified": "Expensive but justified",
    "poor_value_for_now": "Poor value right now",
}
_CALIBRATION_LABELS = {
    "confident": "More stable",
    "moderately_uncertain": "Some uncertainty",
    "fragile": "Needs caution",
}


def _fit_label_display(value: str) -> str:
    return {
        "strong_fit": "Strong fit",
        "partial_fit": "Partial fit",
        "weak_fit": "Weak fit",
    }.get(value, value.replace("_", " ").title())


def _plain_calibration(value: str) -> str:
    return _CALIBRATION_LABELS.get(value, value.replace("_", " ").title())


def plain_calibration_label(value: str) -> str:
    return _plain_calibration(value)


def _cost_fit_display(value: str) -> str:
    return _COST_FIT_LABELS.get(value, value.replace("_", " ").title())


def _percent_display(value: float) -> str:
    return f"{round(value * 100):.0f}%"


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


def _plain_cost_summary(recommendation) -> str:
    if getattr(recommendation, "cost_summary", ""):
        return recommendation.cost_summary
    if recommendation.direct_cost >= 500:
        return "Higher-cost test that needs a bigger payoff to be worth doing now."
    if recommendation.direct_cost <= 50 and recommendation.risk_penalty < 0.3:
        return "Low-burden test that is easy to justify when it can change management."
    return "Cost and burden look proportionate to the expected value."


def build_cost_consciousness_summary(report: ResearchReport) -> dict[str, object]:
    if not report.next_best_tests:
        return {
            "headline": "No cost-conscious testing summary available",
            "bullets": ["No candidate tests were available."],
        }

    do_now = next((recommendation for recommendation in report.next_best_tests if recommendation.disposition == "worth_it_now"), None)
    deferred_expensive = next(
        (
            recommendation
            for recommendation in report.next_best_tests
            if recommendation.disposition == "defer"
            and recommendation.cost_fit in {"expensive_but_justified", "poor_value_for_now"}
        ),
        None,
    )
    low_burden_now = next(
        (
            recommendation
            for recommendation in report.next_best_tests
            if recommendation.disposition == "worth_it_now" and recommendation.cost_fit == "high_value_low_burden"
        ),
        None,
    )

    headline = "Start with lower-burden tests that can still change management."
    if do_now and do_now.cost_fit == "expensive_but_justified":
        headline = "The current best test is more burdensome, but it appears worth it in this case."
    elif do_now is None:
        headline = "No test clearly clears the burden threshold right now."

    bullets: list[str] = []
    if low_burden_now is not None:
        bullets.append(f"Best value-for-effort step now: {low_burden_now.name}. {_plain_cost_summary(low_burden_now)}")
    elif do_now is not None:
        bullets.append(f"Best available step now: {do_now.name}. {_plain_cost_summary(do_now)}")
    if deferred_expensive is not None:
        bullets.append(f"Higher-burden option being held back: {deferred_expensive.name}. {_plain_cost_summary(deferred_expensive)}")
    bullets.append("PRIORI-X favors tests that meaningfully change the decision while avoiding unnecessary cost, risk, and diagnostic cascade.")
    return {"headline": headline, "bullets": bullets}


def _normalized_action(item) -> ActionRecommendation:
    if isinstance(item, ActionRecommendation):
        return item
    return ActionRecommendation.model_validate(item)


def _normalized_reassessment_delta(item) -> ReassessmentDelta:
    if isinstance(item, ReassessmentDelta):
        return item
    return ReassessmentDelta.model_validate(item)


def _normalized_tradeoff(item) -> ActionTradeoff:
    if isinstance(item, ActionTradeoff):
        return item
    return ActionTradeoff.model_validate(item)


def summarize_action_plan(report: ResearchReport) -> dict[str, object]:
    if report.action_ranking:
        top_action = _normalized_action(report.action_ranking[0])
        return {
            "headline": top_action.name,
            "status": _ACTION_DISPOSITION_LABELS.get(top_action.disposition, top_action.disposition.replace("_", " ")),
            "message": top_action.rationale or "No action rationale available.",
            "kind": _ACTION_KIND_LABELS.get(top_action.kind, top_action.kind.replace("_", " ").title()),
        }
    next_test = summarize_next_steps(report)
    return {
        "headline": str(next_test["headline"]),
        "status": str(next_test["status"]),
        "message": str(next_test["message"]),
        "kind": "Diagnostic next step",
    }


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


def build_clinician_brief(report: ResearchReport) -> dict[str, dict[str, object]]:
    top = report.differential.ranked[0] if report.differential.ranked else None
    runner_ups = [entry.name for entry in report.differential.ranked[1:3]]
    top_mechanism = report.mechanism_states.ranked[0] if report.mechanism_states.ranked else None
    next_step = summarize_next_steps(report)
    action_step = summarize_action_plan(report)

    what_i_think = {
        "headline": top.name if top else "No lead diagnosis yet",
        "summary": (
            f"Lead diagnosis looks most consistent with the current evidence at about {_percent_display(top.posterior)}."
            if top
            else "The current evidence does not support a reliable lead diagnosis yet."
        ),
        "bullets": [
            *([f"Main physiology: {top_mechanism.name} ({_percent_display(top_mechanism.posterior)})."] if top_mechanism else []),
            *([f"Also still considering: {', '.join(runner_ups)}."] if runner_ups else []),
            *([report.graph_reasoning_notes[0]] if report.graph_reasoning_notes else []),
        ],
    }

    worry_lines: list[str] = []
    if report.triage.urgency in {"urgent", "emergent"}:
        worry_lines.append(f"This case still looks {report.triage.urgency}.")
    if report.mechanism_states.mixed_physiology:
        worry_lines.append("More than one physiologic process may be active at the same time.")
    worry_lines.extend(report.decision_quality.reasons[:2])
    if not worry_lines:
        worry_lines.append("No major contradiction or uncertainty signal is dominant right now.")

    what_im_worried_about = {
        "headline": report.threshold_decision.action.replace("_", " ").title(),
        "summary": report.threshold_decision.plain_language,
        "bullets": worry_lines,
    }

    what_to_do_now = {
        "headline": str(action_step["headline"]),
        "summary": str(action_step["message"]),
        "bullets": [
            f"Action status: {action_step['status']}.",
            f"Immediate test strategy: {next_step['headline']}.",
            f"Threshold framing: {report.threshold_decision.plain_language}",
        ],
    }

    return {
        "what_i_think": what_i_think,
        "what_im_worried_about": what_im_worried_about,
        "what_to_do_now": what_to_do_now,
    }


def _bucket_label(category: str) -> str:
    category_lower = str(category or "").lower()
    if any(token in category_lower for token in ("cardio", "vascular", "respir", "pulmon")):
        return "Other cardiopulmonary"
    if "infect" in category_lower:
        return "Other infectious"
    return "Other low-support diagnoses"


def build_differential_display(
    report: ResearchReport,
    *,
    named_limit: int = 5,
    low_support_threshold: float = 0.025,
) -> dict[str, object]:
    ranked = list(report.differential.ranked)
    named_entries = [
        entry
        for entry in ranked
        if entry.posterior >= low_support_threshold
    ][: max(named_limit, 1)]
    if not named_entries and ranked:
        named_entries = ranked[:1]
    named_slugs = {entry.slug for entry in named_entries}
    hidden_entries = [entry for entry in ranked if entry.slug not in named_slugs]

    bucket_masses: dict[str, float] = {}
    for entry in hidden_entries:
        label = _bucket_label(entry.category)
        bucket_masses[label] = bucket_masses.get(label, 0.0) + entry.posterior

    bucket_rows = [
        {
            "Diagnosis": label,
            "Estimated Chance": _percent_display(mass),
            "Fit": "Weak fit",
            "Why Included": "Collapsed low-support tail for readability. Open the tail view to inspect named diagnoses.",
            "Confidence": "Needs caution",
        }
        for label, mass in sorted(bucket_masses.items(), key=lambda item: item[1], reverse=True)
        if mass >= 0.001
    ]

    named_rows = [
        {
            "Diagnosis": entry.name,
            "Estimated Chance": _percent_display(entry.posterior),
            "Fit": _fit_label_display(entry.fit_label),
            "Why Included": " ".join(entry.why_included) if entry.why_included else "Retained after coherence filtering.",
            "Confidence": _plain_calibration(entry.calibration_state),
        }
        for entry in named_entries
    ]

    hidden_rows = [
        {
            "Diagnosis": entry.name,
            "Estimated Chance": _percent_display(entry.posterior),
            "Fit": _fit_label_display(entry.fit_label),
            "Why Included": " ".join(entry.why_included) if entry.why_included else "Low-support retained diagnosis.",
            "Confidence": _plain_calibration(entry.calibration_state),
            "Category": entry.category,
            "Relevance": round(entry.relevance_score, 3),
        }
        for entry in hidden_entries
    ]

    return {
        "named_entries": named_entries,
        "hidden_entries": hidden_entries,
        "display_rows": [*named_rows, *bucket_rows],
        "hidden_rows": hidden_rows,
        "hidden_count": len(hidden_entries),
        "hidden_mass": round(sum(entry.posterior for entry in hidden_entries), 3),
        "bucket_rows": bucket_rows,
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
            "Value For Effort": _cost_fit_display(recommendation.cost_fit),
            "Why It Helps": _plain_test_value(report, recommendation),
            "Cost Lens": _plain_cost_summary(recommendation),
            "Watchouts": _plain_watchouts(recommendation),
            "Cost": recommendation.direct_cost,
        }
        for recommendation in report.next_best_tests
    ]


def action_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Action": recommendation.name,
            "Type": _ACTION_KIND_LABELS.get(recommendation.kind, recommendation.kind.replace("_", " ")),
            "Use": _ACTION_DISPOSITION_LABELS.get(recommendation.disposition, recommendation.disposition.replace("_", " ")),
            "Why It Helps": recommendation.favored_because[0] if recommendation.favored_because else "No dominant benefit signal.",
            "Why It May Hurt": recommendation.disfavored_because[0] if recommendation.disfavored_because else "No dominant harm signal.",
            "Role": recommendation.rationale,
        }
        for recommendation in (_normalized_action(item) for item in report.action_ranking)
    ]


def grouped_action_rows(report: ResearchReport) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {label: [] for label in _ACTION_DISPOSITION_LABELS.values()}
    for recommendation in (_normalized_action(item) for item in report.action_ranking):
        label = _ACTION_DISPOSITION_LABELS.get(recommendation.disposition, recommendation.disposition.replace("_", " "))
        grouped[label].append(
            {
                "Action": recommendation.name,
                "Type": _ACTION_KIND_LABELS.get(recommendation.kind, recommendation.kind.replace("_", " ")),
                "Why It Helps": recommendation.favored_because[0] if recommendation.favored_because else "No dominant benefit signal.",
                "Why It May Hurt": recommendation.disfavored_because[0] if recommendation.disfavored_because else "No dominant harm signal.",
                "Role": recommendation.rationale,
            }
        )
    return grouped


def action_tradeoff_rows(report: ResearchReport) -> list[dict[str, str]]:
    return [
        {
            "Action": tradeoff.name,
            "Role": tradeoff.role,
            "Benefit": tradeoff.benefit_summary,
            "Harm": tradeoff.harm_summary,
        }
        for tradeoff in (_normalized_tradeoff(item) for item in report.action_tradeoffs)
    ]


def reassessment_rows(report: ResearchReport) -> dict[str, list[str]]:
    delta = _normalized_reassessment_delta(report.reassessment_delta)
    return {
        "Differential Shift": delta.differential_shift,
        "Mechanism Shift": delta.mechanism_shift,
        "Decision Shift": delta.decision_shift,
        "Action Shift": delta.action_shift,
        "Tests No Longer Needed": delta.tests_no_longer_needed,
        "New Tests Worthwhile": delta.new_tests_now_worthwhile,
    }


def grouped_next_test_rows(report: ResearchReport) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {
        "Do now": [],
        "Can wait": [],
        "Not helpful now": [],
        "Already done": [],
    }
    for recommendation in report.next_best_tests:
        label = _DISPOSITION_LABELS.get(recommendation.disposition, recommendation.disposition.replace("_", " "))
        bucket = "Not helpful now"
        if label == "Do now":
            bucket = "Do now"
        elif label == "Can wait":
            bucket = "Can wait"
        elif label == "Already done":
            bucket = "Already done"
        grouped[bucket].append(
            {
                "Test": recommendation.name,
                "Value For Effort": _cost_fit_display(recommendation.cost_fit),
                "Why It Helps": _plain_test_value(report, recommendation),
                "Cost Lens": _plain_cost_summary(recommendation),
                "Watchouts": _plain_watchouts(recommendation),
                "Cost": recommendation.direct_cost,
            }
        )
    return grouped


def technical_next_test_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Test": recommendation.name,
            "Disposition": recommendation.disposition,
            "Info Gain": round(recommendation.expected_information_gain, 3),
            "Mechanism Gain": round(recommendation.mechanistic_information_gain, 3),
            "Expected Decision Value": round(recommendation.expected_value_of_information, 3),
            "Stewardship": round(recommendation.stewardship_score, 3),
            "Burden": round(recommendation.total_burden_score, 3),
            "Value / Burden": round(recommendation.value_per_burden, 3),
            "Cost Fit": _cost_fit_display(recommendation.cost_fit),
            "Target States": ", ".join(recommendation.target_states),
            "Direct Cost": recommendation.direct_cost,
            "Downstream Cost": recommendation.downstream_cost,
            "Risk Penalty": round(recommendation.risk_penalty, 2),
            "Dominated By": recommendation.dominated_by or "",
            "LR+": round(recommendation.lr_plus, 2),
            "LR-": round(recommendation.lr_minus, 2),
        }
        for recommendation in report.next_best_tests
    ]


def mechanism_rows(report: ResearchReport) -> list[dict[str, object]]:
    return [
        {
            "Mechanism State": estimate.name,
            "Estimated Activity": _percent_display(estimate.posterior),
            "Confidence": _plain_calibration(estimate.confidence_state),
            "Support Signals": len(estimate.evidence_for),
            "Counter-Signals": len(estimate.evidence_against),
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
    for recommendation in report.action_ranking:
        rows.append(
            {
                "Artifact": recommendation.name,
                "Badges": ", ".join(recommendation.provenance_badges),
            }
        )
    return rows
