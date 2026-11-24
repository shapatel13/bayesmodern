from __future__ import annotations

from collections.abc import Mapping

from llm.structured_output import ResearchReport
from core.models import ReassessmentDelta


def _posterior_map(report: ResearchReport) -> dict[str, float]:
    return {entry.slug: entry.posterior for entry in report.differential.ranked}


def _mechanism_map(report: ResearchReport) -> dict[str, float]:
    return {entry.slug: entry.posterior for entry in report.mechanism_states.ranked}


def _action_map(report: ResearchReport) -> dict[str, float]:
    return {entry.slug: entry.score for entry in report.action_ranking}


def _changed_items(
    before: Mapping[str, float],
    after: Mapping[str, float],
    *,
    threshold: float,
    label_lookup: Mapping[str, str],
) -> list[str]:
    messages: list[str] = []
    for slug in sorted(set(before) | set(after), key=lambda item: abs(after.get(item, 0.0) - before.get(item, 0.0)), reverse=True):
        delta = after.get(slug, 0.0) - before.get(slug, 0.0)
        if abs(delta) < threshold:
            continue
        direction = "rose" if delta > 0 else "fell"
        messages.append(f"{label_lookup.get(slug, slug.replace('_', ' '))} {direction} by about {abs(delta) * 100:.0f} percentage points.")
        if len(messages) >= 3:
            break
    return messages


def build_reassessment_delta(
    baseline_report: ResearchReport,
    updated_report: ResearchReport,
    *,
    from_label: str = "T0",
    to_label: str = "T1",
) -> ReassessmentDelta:
    """Compare the initial report to the updated report after new evidence or an intervention note."""

    before_differential = _posterior_map(baseline_report)
    after_differential = _posterior_map(updated_report)
    before_mechanisms = _mechanism_map(baseline_report)
    after_mechanisms = _mechanism_map(updated_report)
    before_actions = _action_map(baseline_report)
    after_actions = _action_map(updated_report)

    label_lookup = {
        **{entry.slug: entry.name for entry in baseline_report.differential.ranked},
        **{entry.slug: entry.name for entry in updated_report.differential.ranked},
        **{entry.slug: entry.name for entry in baseline_report.mechanism_states.ranked},
        **{entry.slug: entry.name for entry in updated_report.mechanism_states.ranked},
        **{entry.slug: entry.name for entry in baseline_report.action_ranking},
        **{entry.slug: entry.name for entry in updated_report.action_ranking},
    }

    differential_shift = _changed_items(
        before_differential,
        after_differential,
        threshold=0.05,
        label_lookup=label_lookup,
    )
    mechanism_shift = _changed_items(
        before_mechanisms,
        after_mechanisms,
        threshold=0.08,
        label_lookup=label_lookup,
    )
    action_shift = _changed_items(
        before_actions,
        after_actions,
        threshold=0.08,
        label_lookup=label_lookup,
    )

    before_do_now_tests = {
        recommendation.name
        for recommendation in baseline_report.next_best_tests
        if recommendation.disposition == "worth_it_now"
    }
    after_do_now_tests = {
        recommendation.name
        for recommendation in updated_report.next_best_tests
        if recommendation.disposition == "worth_it_now"
    }

    tests_no_longer_needed = sorted(before_do_now_tests - after_do_now_tests)
    new_tests_now_worthwhile = sorted(after_do_now_tests - before_do_now_tests)

    decision_shift: list[str] = []
    if baseline_report.threshold_decision.action != updated_report.threshold_decision.action:
        decision_shift.append(
            f"Threshold framing changed from {baseline_report.threshold_decision.action.replace('_', ' ')} "
            f"to {updated_report.threshold_decision.action.replace('_', ' ')}."
        )
    if baseline_report.triage.urgency != updated_report.triage.urgency:
        decision_shift.append(
            f"Triage changed from {baseline_report.triage.urgency} to {updated_report.triage.urgency}."
        )

    summary_parts: list[str] = []
    if differential_shift:
        summary_parts.append("The differential moved after the update.")
    if mechanism_shift:
        summary_parts.append("The active physiology also shifted.")
    if new_tests_now_worthwhile or tests_no_longer_needed:
        summary_parts.append("Some tests changed in value.")
    if action_shift:
        summary_parts.append("The immediate action ranking also changed.")
    if not summary_parts:
        summary_parts.append("The update did not materially change the current reasoning state.")

    return ReassessmentDelta(
        available=True,
        from_label=from_label,
        to_label=to_label,
        summary=" ".join(summary_parts),
        differential_shift=differential_shift,
        mechanism_shift=mechanism_shift,
        decision_shift=decision_shift,
        action_shift=action_shift,
        tests_no_longer_needed=tests_no_longer_needed,
        new_tests_now_worthwhile=new_tests_now_worthwhile,
    )
