from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from core.bayes import bayes_update
from core.models import ClinicalFinding, FindingContribution, HypothesisEvidence


def lr_for_finding(finding: ClinicalFinding, evidence: HypothesisEvidence) -> float:
    if finding.present is None:
        return 1.0
    return evidence.lr.positive_lr if finding.present else evidence.lr.negative_lr


def contribution_direction(applied_lr: float) -> str:
    if applied_lr > 1.0:
        return "for"
    if applied_lr < 1.0:
        return "against"
    return "neutral"


def family_damping_weights(
    applied: Sequence[tuple[str, float]], alpha: float | None
) -> list[float]:
    """Exponent weights for (finding_key, applied LR) pairs under within-family damping.

    Findings in one physiological family (evidence/finding_families.py) read out a shared state, so treating them
    as independent given the disease double-counts it. Within each family the strongest |log LR| enters at full
    weight and every other at ``alpha`` (0 < alpha <= 1). ``alpha`` None or 1 means no damping. Weights act on
    log-LRs, so explanations stay additive in log-odds.
    """
    if alpha is None or alpha >= 1.0:
        return [1.0] * len(applied)
    from evidence.finding_families import family_of

    weights = [1.0] * len(applied)
    by_family: dict[str, list[int]] = {}
    for index, (key, lr) in enumerate(applied):
        if lr != 1.0:
            by_family.setdefault(family_of(key), []).append(index)
    for family, indices in by_family.items():
        if family == "other":
            continue
        ranked = sorted(indices, key=lambda i: (-abs(math.log(applied[i][1])), applied[i][0]))
        for i in ranked[1:]:
            weights[i] = alpha
    return weights


def update_probability_from_evidence(
    prior: float,
    findings_by_key: Mapping[str, ClinicalFinding],
    evidence_items: list[HypothesisEvidence],
    family_damping_alpha: float | None = None,
) -> tuple[float, list[FindingContribution]]:
    posterior = prior
    contributions: list[FindingContribution] = []
    matched = [
        (evidence, findings_by_key[evidence.finding_key])
        for evidence in evidence_items
        if evidence.finding_key in findings_by_key
    ]
    weights = family_damping_weights(
        [(evidence.finding_key, lr_for_finding(finding, evidence)) for evidence, finding in matched],
        family_damping_alpha,
    )
    for (evidence, finding), weight in zip(matched, weights):
        applied_lr = lr_for_finding(finding, evidence) ** weight
        posterior = bayes_update(posterior, applied_lr)
        contributions.append(
            FindingContribution(
                finding_key=evidence.finding_key,
                label=evidence.label,
                direction=contribution_direction(applied_lr),
                applied_lr=applied_lr,
                rationale=evidence.rationale,
                provenance_refs=evidence.provenance_refs,
                source_type=evidence.source_type,
            )
        )
    return posterior, contributions
