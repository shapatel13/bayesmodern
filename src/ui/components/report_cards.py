from __future__ import annotations

from llm.structured_output import ResearchReport
from ui.viewmodels.cockpit import summarize_next_steps


def headline_cards(report: ResearchReport) -> list[tuple[str, str]]:
    top = report.differential.ranked[0] if report.differential.ranked else None
    top_mechanism = report.mechanism_states.ranked[0] if report.mechanism_states.ranked else None
    next_step = summarize_next_steps(report)
    return [
        ("Working Diagnosis", f"{top.name} ({top.posterior:.1%})" if top else "Unavailable"),
        ("Main Physiology", f"{top_mechanism.name} ({top_mechanism.posterior:.1%})" if top_mechanism else "Unavailable"),
        ("Urgency", report.triage.urgency.title()),
        ("Care Escalation", report.threshold_decision.action.replace("_", " ").title()),
        ("Next Step Now", str(next_step["headline"])),
    ]
