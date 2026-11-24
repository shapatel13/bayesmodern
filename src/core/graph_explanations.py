from __future__ import annotations

from core.models import (
    ActionRecommendation,
    ClinicalDecisionContext,
    DifferentialResult,
    ExplanationBlock,
    MechanismStateResult,
    OntologyTrace,
    TestRecommendation,
)
from core.ontology import PRIORIXOntology


def _present_finding_keys(context: ClinicalDecisionContext) -> set[str]:
    return {finding.key for finding in context.findings if finding.present}


def _first_nonempty_path(
    ontology: PRIORIXOntology,
    start_slug: str,
    target_slugs: list[str],
) -> str | None:
    for target_slug in target_slugs:
        paths = ontology.find_paths(start_slug, target_slug, max_depth=3)
        if not paths:
            continue
        formatted = ontology.formatted_path(paths[0])
        if formatted:
            return formatted
    return None


def build_mechanism_explanation(
    context: ClinicalDecisionContext,
    mechanism_result: MechanismStateResult,
    ontology: PRIORIXOntology,
) -> ExplanationBlock:
    if not mechanism_result.ranked:
        return ExplanationBlock(
            title="Mechanism explanation",
            summary="No mechanism layer explanation is available.",
            bullets=[],
        )

    top_states = mechanism_result.ranked[:2]
    present_keys = _present_finding_keys(context)
    bullets: list[str] = []
    for estimate in top_states:
        supported_targets = [
            contribution.finding_key
            for contribution in estimate.evidence_for[:3]
            if contribution.finding_key in present_keys
        ]
        path_note = _first_nonempty_path(ontology, estimate.slug, supported_targets)
        if path_note:
            bullets.append(path_note)
        elif estimate.evidence_for:
            labels = ", ".join(contribution.label for contribution in estimate.evidence_for[:2])
            bullets.append(f"{estimate.name} is supported by {labels}.")

    if context.renal_impairment and "bnp_elevated" in present_keys:
        bullets.append("Renal impairment modifies BNP interpretation, so BNP alone is not treated as decisive congestion evidence.")

    summary = mechanism_result.summary or "Mechanism layer explanation unavailable."
    return ExplanationBlock(
        title="Why these mechanisms fit",
        summary=summary,
        bullets=bullets,
    )


def build_graph_reasoning_notes(
    context: ClinicalDecisionContext,
    differential: DifferentialResult,
    mechanism_result: MechanismStateResult,
    next_tests: list[TestRecommendation],
    actions: list[ActionRecommendation],
    ontology: PRIORIXOntology,
) -> list[str]:
    notes: list[str] = []
    present_keys = _present_finding_keys(context)
    top_entry = differential.ranked[0] if differential.ranked else None
    runner_up = differential.ranked[1] if len(differential.ranked) > 1 else None
    top_mechanism = mechanism_result.ranked[0] if mechanism_result.ranked else None
    top_test = next_tests[0] if next_tests else None
    top_action = actions[0] if actions else None

    if top_entry is not None:
        target_findings = [
            contribution.finding_key
            for contribution in top_entry.evidence_for[:3]
            if contribution.finding_key in present_keys
        ]
        disease_path = _first_nonempty_path(ontology, top_entry.slug, target_findings)
        if disease_path:
            notes.append(disease_path)
        elif top_entry.why_included:
            notes.append(top_entry.why_included[0])

    if top_entry is not None and top_mechanism is not None:
        paths = ontology.find_paths(top_entry.slug, top_mechanism.slug, max_depth=2)
        if paths:
            notes.append(ontology.formatted_path(paths[0]))

    if runner_up is not None and top_entry is not None:
        overlaps = ontology.shared_findings(top_entry.slug, runner_up.slug)
        if overlaps:
            notes.append(
                f"{top_entry.name} stays above {runner_up.name} because both explain {', '.join(overlaps[:2])}, "
                f"but the stronger {top_entry.name.lower()} branch currently covers more of the active pattern."
            )

    if context.renal_impairment and "bnp_elevated" in present_keys:
        notes.append("CKD changes BNP interpretation, so the app leans on congestion, imaging, and hemodynamics instead of BNP alone.")

    if top_test is not None and top_entry is not None and runner_up is not None:
        clarified = {node_slug for node_slug in ontology.clarifying_tests([top_entry.slug, runner_up.slug])[:3]}
        if top_test.slug in clarified:
            notes.append(
                f"{top_test.name} is prioritized because it clarifies the main live fork between {top_entry.name} and {runner_up.name}."
            )

    if top_action is not None and top_action.favored_because:
        notes.append(f"{top_action.name} is favored because {top_action.favored_because[0].rstrip('.')}.")
    if top_action is not None and top_action.disfavored_because:
        notes.append(f"The main caution against {top_action.name} is that {top_action.disfavored_because[0].rstrip('.')}.")

    deduped: list[str] = []
    seen: set[str] = set()
    for note in notes:
        normalized = note.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def build_ontology_trace(
    differential: DifferentialResult,
    mechanism_result: MechanismStateResult,
    next_tests: list[TestRecommendation],
    actions: list[ActionRecommendation],
    ontology: PRIORIXOntology,
) -> OntologyTrace:
    top_entry = differential.ranked[0] if differential.ranked else None
    runner_up = differential.ranked[1] if len(differential.ranked) > 1 else None
    top_mechanism = mechanism_result.ranked[0] if mechanism_result.ranked else None
    top_test = next_tests[0] if next_tests else None
    top_action = actions[0] if actions else None

    highlighted_nodes = [
        item
        for item in [
            top_entry.slug if top_entry else None,
            runner_up.slug if runner_up else None,
            top_mechanism.slug if top_mechanism else None,
            top_test.slug if top_test else None,
            top_action.slug if top_action else None,
        ]
        if item is not None
    ]

    highlighted_edges: list[str] = []
    if top_entry is not None and top_mechanism is not None:
        paths = ontology.find_paths(top_entry.slug, top_mechanism.slug, max_depth=2)
        if paths:
            highlighted_edges.append(ontology.formatted_path(paths[0]))
    if top_test is not None and top_entry is not None:
        paths = ontology.find_paths(top_test.slug, top_entry.slug, max_depth=2)
        if paths:
            highlighted_edges.append(ontology.formatted_path(paths[0]))
    if top_action is not None and top_mechanism is not None:
        treatment_paths = ontology.find_paths(top_action.slug, top_mechanism.slug, max_depth=2)
        if treatment_paths:
            highlighted_edges.append(ontology.formatted_path(treatment_paths[0]))

    notes = [
        f"Clarifying tests available for top diagnoses: {', '.join(ontology.clarifying_tests([entry.slug for entry in differential.ranked[:2]])[:3]) or 'none'}."
    ]
    return OntologyTrace(
        highlighted_nodes=highlighted_nodes,
        highlighted_edges=highlighted_edges,
        notes=notes,
    )
