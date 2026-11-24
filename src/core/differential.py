from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from core.bayes import bayes_update, normalize_distribution, probability_to_odds, shannon_entropy
from core.calibration import classify_calibration
from core.likelihood_ratios import family_damping_weights, lr_for_finding, update_probability_from_evidence
from core.models import (
    ClinicalDecisionContext,
    DiagnosisHypothesis,
    DifferentialEntry,
    DifferentialResult,
    ProbabilityInterval,
)
from core.ontology import PRIORIXOntology
from core.policy import ReasoningPolicy, get_reasoning_policy
from core.uncertainty import normalize_sampled_distributions, sample_lr, sample_probability


def _symptom_coverage(context: ClinicalDecisionContext, hypothesis: DiagnosisHypothesis) -> float:
    present_keys = {finding.key for finding in context.findings if finding.present}
    if not present_keys:
        return 0.0
    supported = {evidence.finding_key for evidence in hypothesis.supporting_findings}
    return len(present_keys & supported) / len(present_keys)


def _apply_explaining_away(
    raw_posteriors: dict[str, float],
    coverages: Mapping[str, float],
    policy: ReasoningPolicy,
) -> dict[str, float]:
    ranked = sorted(raw_posteriors.items(), key=lambda item: item[1], reverse=True)
    if len(ranked) < 2:
        return raw_posteriors
    top_slug, top_posterior = ranked[0]
    adjusted = raw_posteriors.copy()
    for slug, posterior in ranked[1:]:
        overlap = min(coverages.get(top_slug, 0.0), coverages.get(slug, 0.0))
        adjustment = max(0.7, 1.0 - (top_posterior * overlap * policy.differential.overlap_penalty_strength))
        adjusted[slug] = posterior * adjustment
    adjusted[top_slug] = max(adjusted[top_slug], top_posterior)
    return normalize_distribution(adjusted)


def _contradiction_load(contributions: list) -> float:
    return sum(max(0.0, 1.0 - item.applied_lr) for item in contributions if item.direction == "against")


def _contextual_prior_multiplier(
    context: ClinicalDecisionContext,
    hypothesis: DiagnosisHypothesis,
    policy: ReasoningPolicy,
) -> float:
    multiplier = 1.0
    present_keys = {finding.key for finding in context.findings if finding.present}
    adverse_events = {event.strip().lower() for event in context.adverse_events}
    medications = {medication.strip().lower() for medication in context.medications}
    if hypothesis.dangerous and (context.hemodynamic_instability or context.critical_values_present):
        multiplier += policy.differential.dangerous_context_boost * max(hypothesis.urgency_weight, 0.5)
    if context.renal_impairment and hypothesis.slug == "heart_failure":
        multiplier += 0.05
    if {"altered_mental_status", "temporal_lobe_mri_pattern"} <= present_keys and hypothesis.slug in {
        "pe",
        "pneumonia",
        "heart_failure",
        "acs",
        "upper_gi_bleed",
    }:
        multiplier *= 0.18
    if hypothesis.slug == "upper_gi_bleed":
        if present_keys & {"active_gi_bleeding", "melena", "symptomatic_anemia"}:
            multiplier += 0.55
        if adverse_events & {"gi bleed", "melena", "symptomatic anemia"}:
            multiplier += 0.3
        if medications & {"warfarin", "heparin", "apixaban", "rivaroxaban", "dabigatran", "enoxaparin"}:
            multiplier += 0.15
    return multiplier


def _coverage_multiplier(coverage: float, policy: ReasoningPolicy) -> float:
    return 1.0 + (coverage * policy.differential.coverage_bonus_strength)


def _contradiction_multiplier(contradiction_load: float, policy: ReasoningPolicy) -> float:
    return 1.0 / (1.0 + (policy.differential.contradiction_penalty_strength * contradiction_load))


def _sample_hypothesis_posterior(
    context: ClinicalDecisionContext,
    hypothesis: DiagnosisHypothesis,
    rng: np.random.Generator,
    adjustment_factor: float = 1.0,
    family_damping_alpha: float | None = None,
) -> float:
    findings_by_key = {finding.key: finding for finding in context.findings}
    sampled_prior = sample_probability(hypothesis.prior, None, None, rng)
    posterior = sampled_prior
    matched = [
        (evidence, findings_by_key[evidence.finding_key])
        for evidence in hypothesis.supporting_findings + hypothesis.contradicting_findings
        if evidence.finding_key in findings_by_key and findings_by_key[evidence.finding_key].present is not None
    ]
    weights = family_damping_weights(
        [(evidence.finding_key, lr_for_finding(finding, evidence)) for evidence, finding in matched],
        family_damping_alpha,
    )
    for (evidence, finding), weight in zip(matched, weights):
        center = evidence.lr.positive_lr if finding.present else evidence.lr.negative_lr
        low = evidence.lr.positive_lr_low if finding.present else evidence.lr.negative_lr_low
        high = evidence.lr.positive_lr_high if finding.present else evidence.lr.negative_lr_high
        posterior = bayes_update(posterior, sample_lr(center, low, high, rng) ** weight)
    return posterior * adjustment_factor


class DifferentialEngine:
    def rank(
        self,
        context: ClinicalDecisionContext,
        hypotheses: list[DiagnosisHypothesis],
        samples: int = 500,
        seed: int = 17,
        policy: ReasoningPolicy | str | None = None,
        knowledge_graph: PRIORIXOntology | None = None,
        include_unlisted: bool = False,
        prior_source: str | None = None,
        apply_heuristic_multipliers: bool = True,
        family_damping_alpha: float | None = None,
    ) -> DifferentialResult:
        """Rank hypotheses.

        With ``include_unlisted`` the update is multinomial against an explicit reference class "other"
        (every diagnosis not in ``hypotheses``), whose prior is 1 - sum of the hypotheses' priors and whose
        likelihood ratio is 1 for every finding. Each named hypothesis scores prior x (product of its LRs) x
        its contextual adjustments; the LR product is recovered exactly as posterior odds / prior odds from
        the one-vs-rest update. Named posteriors then sum to 1 - unlisted_mass instead of 1.
        """
        resolved_policy = get_reasoning_policy(policy) if isinstance(policy, str) or policy is None else policy
        findings_by_key = {finding.key: finding for finding in context.findings}
        raw_posteriors: dict[str, float] = {}
        evidence_for: dict[str, list] = {}
        evidence_against: dict[str, list] = {}
        coverages: dict[str, float] = {}
        adjustment_factors: dict[str, float] = {}

        for hypothesis in hypotheses:
            posterior, support = update_probability_from_evidence(
                prior=hypothesis.prior,
                findings_by_key=findings_by_key,
                evidence_items=hypothesis.supporting_findings + hypothesis.contradicting_findings,
                family_damping_alpha=family_damping_alpha,
            )
            coverage = _symptom_coverage(context, hypothesis)
            adjusted_posterior = posterior
            if apply_heuristic_multipliers:
                adjusted_posterior *= _contextual_prior_multiplier(context, hypothesis, resolved_policy)
                adjusted_posterior *= _coverage_multiplier(coverage, resolved_policy)
                adjusted_posterior *= _contradiction_multiplier(_contradiction_load(support), resolved_policy)
                adjusted_posterior *= max(hypothesis.candidate_weight_multiplier, 0.0)
            raw_posteriors[hypothesis.slug] = adjusted_posterior
            adjustment_factors[hypothesis.slug] = adjusted_posterior / max(posterior, 1e-9)
            evidence_for[hypothesis.slug] = [item for item in support if item.direction == "for"]
            evidence_against[hypothesis.slug] = [item for item in support if item.direction == "against"]
            coverages[hypothesis.slug] = coverage

        unlisted_mass: float | None = None
        if include_unlisted:
            unlisted_prior = max(0.0, 1.0 - sum(hypothesis.prior for hypothesis in hypotheses))
            scores = {}
            for hypothesis in hypotheses:
                one_vs_rest = raw_posteriors[hypothesis.slug] / max(adjustment_factors[hypothesis.slug], 1e-12)
                lr_product = probability_to_odds(one_vs_rest) / max(probability_to_odds(hypothesis.prior), 1e-12)
                scores[hypothesis.slug] = hypothesis.prior * lr_product * adjustment_factors[hypothesis.slug]
            named_total = sum(scores.values())
            unlisted_mass = unlisted_prior / max(unlisted_prior + named_total, 1e-12)
            raw_posteriors = scores
        normalized = normalize_distribution(raw_posteriors)
        if apply_heuristic_multipliers:
            normalized = _apply_explaining_away(normalized, coverages, resolved_policy)
        named_share = 1.0 - unlisted_mass if unlisted_mass is not None else 1.0
        if named_share != 1.0:
            normalized = {slug: value * named_share for slug, value in normalized.items()}
        rng = np.random.default_rng(seed)
        sampled = [
            {
                hypothesis.slug: _sample_hypothesis_posterior(
                    context,
                    hypothesis,
                    rng,
                    adjustment_factor=adjustment_factors.get(hypothesis.slug, 1.0),
                    family_damping_alpha=family_damping_alpha,
                )
                for hypothesis in hypotheses
            }
            for _ in range(max(samples, resolved_policy.differential.sample_count))
        ]
        intervals = normalize_sampled_distributions(sampled)
        if named_share != 1.0:  # intervals are over the named set; rescale to the absolute scale
            intervals = {
                slug: ProbabilityInterval(mean=i.mean * named_share, low=i.low * named_share, high=i.high * named_share)
                for slug, i in intervals.items()
            }

        ranked_entries: list[DifferentialEntry] = []
        for hypothesis in hypotheses:
            interval = intervals.get(
                hypothesis.slug,
                ProbabilityInterval(
                    mean=normalized[hypothesis.slug],
                    low=normalized[hypothesis.slug],
                    high=normalized[hypothesis.slug],
                ),
            )
            ranked_entries.append(
                DifferentialEntry(
                    slug=hypothesis.slug,
                    name=hypothesis.name,
                    category=hypothesis.category,
                    prior=hypothesis.prior,
                    posterior=normalized[hypothesis.slug],
                    interval_low=interval.low,
                    interval_high=interval.high,
                    evidence_for=evidence_for[hypothesis.slug],
                    evidence_against=evidence_against[hypothesis.slug],
                    symptom_coverage=coverages[hypothesis.slug],
                    relevance_score=hypothesis.candidate_relevance_score,
                    fit_label=hypothesis.fit_label,
                    why_included=hypothesis.why_included,
                    explaining_away=self._explanations(hypothesis.slug, normalized, coverages, knowledge_graph=knowledge_graph),
                    calibration_state=classify_calibration(normalized[hypothesis.slug], interval.high - interval.low),
                    provenance_badges=self._provenance_badges(evidence_for[hypothesis.slug], evidence_against[hypothesis.slug]),
                )
            )

        ranked_entries.sort(key=lambda item: item.posterior, reverse=True)
        entropy_terms = {entry.slug: entry.posterior for entry in ranked_entries}
        if unlisted_mass is not None:
            entropy_terms["__unlisted__"] = unlisted_mass
        model_note = (
            f"Hybrid deterministic Bayesian differential with candidate coherence filtering, graph-aware structure, "
            f"Monte Carlo uncertainty, explaining-away, and reasoning policy `{resolved_policy.version}`."
        )
        if unlisted_mass is not None:
            model_note += (
                f" Open-world posterior: {unlisted_mass:.0%} of the probability lies outside the listed diagnoses"
                + (f" (priors: {prior_source})." if prior_source else ".")
            )
        return DifferentialResult(
            ranked=ranked_entries,
            posterior_mass_top3=sum(entry.posterior for entry in ranked_entries[:3]),
            posterior_entropy=shannon_entropy(entropy_terms),
            model_note=model_note,
            unlisted_mass=unlisted_mass,
            prior_source=prior_source,
        )

    @staticmethod
    def _explanations(
        slug: str,
        normalized: Mapping[str, float],
        coverages: Mapping[str, float],
        *,
        knowledge_graph: PRIORIXOntology | None = None,
    ) -> list[str]:
        top_slug = max(normalized, key=normalized.get)
        if slug == top_slug:
            return []
        overlap = min(coverages.get(slug, 0.0), coverages.get(top_slug, 0.0))
        if knowledge_graph is not None and slug in knowledge_graph.disease_overlaps(top_slug):
            shared = knowledge_graph.shared_findings(slug, top_slug)
            if shared:
                return [
                    f"{knowledge_graph.get_node(top_slug).name if knowledge_graph.get_node(top_slug) else top_slug} "
                    f"overlaps on {', '.join(shared[:2])} and currently explains more of the active pattern."
                ]
        if overlap > 0.25:
            return [f"{top_slug} covers overlapping findings and suppresses this hypothesis slightly."]
        return []

    @staticmethod
    def _provenance_badges(evidence_for: list, evidence_against: list) -> list[str]:
        refs: set[str] = set()
        source_types: set[str] = set()
        for item in evidence_for + evidence_against:
            refs.update(item.provenance_refs)
            source_types.add(item.source_type.replace("_", "-"))
        badges = [f"source:{source_type}" for source_type in sorted(source_types) if source_type]
        badges.extend(sorted(refs))
        return badges
