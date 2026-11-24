"""Stratum-specific likelihood ratios for test results (T6), with verified provenance.

Each stratum is its own finding key; the result parser emits exactly one stratum per resulted analyte, so a value
never also enters as the older binary finding (no double counting). A stratum row carries its LR as
``positive_lr`` (finding present = value falls in this stratum) and ``negative_lr = 1.0`` (the complementary stratum
is a separate finding).

Provenance tags in ``provenance_refs``:
- ``sourced:pmid:<id>``: number read from the cited abstract (2026-11-24, via NCBI E-utilities).
- ``estimated:<reason>``: not from a verified source; listed in docs/OWNER_REVIEW.md.

Verified sources:
- PMID 16738268, Stein PD et al., PIOPED II, NEJM 2006: CTA alone sensitivity 83%, specificity 96%.
- PMID 16234501, Wang CS et al., JAMA 2005 (Rational Clinical Examination, HF in ED dyspnea): BNP < 100 pg/mL
  negative LR 0.11 (95% CI 0.07-0.16); chest radiograph pulmonary venous congestion positive LR 12.0 (6.8-21.0);
  absence of cardiomegaly on chest radiograph negative LR 0.33 (0.23-0.48).
- PMID 15096330, Stein PD et al., Ann Intern Med 2004: ELISA D-dimer for PE sensitivity 0.95, negative LR 0.13
  (CL 0.03-0.58); positive LRs "in the general range of 1.5 to 2.5".
- PMID 24643601, Righini M et al., ADJUST-PE, JAMA 2014: age-adjusted cutoff = age x 10 ug/L at age >= 50.
"""

from __future__ import annotations

from core.models import HypothesisEvidence, LikelihoodRatioRange


def _stratum(key: str, label: str, lr: float, low: float | None, high: float | None, rationale: str,
             refs: list[str]) -> HypothesisEvidence:
    return HypothesisEvidence(
        finding_key=key, label=label,
        lr=LikelihoodRatioRange(positive_lr=lr, negative_lr=1.0, positive_lr_low=low, positive_lr_high=high),
        rationale=rationale, provenance_refs=refs,
    )


RESULT_EVIDENCE: dict[str, list[HypothesisEvidence]] = {
    "pe": [
        _stratum("d_dimer_below_cutoff", "D-dimer below (age-adjusted) cutoff", 0.13, 0.03, 0.58,
                 "A quantitative D-dimer below the cutoff strongly lowers the probability of PE.",
                 ["sourced:pmid:15096330", "sourced:pmid:24643601"]),
        _stratum("d_dimer_above_cutoff", "D-dimer above (age-adjusted) cutoff", 1.8, 1.5, 2.5,
                 "An elevated D-dimer only modestly raises the probability of PE.",
                 ["sourced:pmid:15096330", "sourced:pmid:24643601"]),
    ],
    "heart_failure": [
        _stratum("bnp_below_100", "BNP < 100 pg/mL", 0.11, 0.07, 0.16,
                 "A low BNP is the most useful single test against heart failure in ED dyspnea.",
                 ["sourced:pmid:16234501"]),
        _stratum("bnp_100_or_more", "BNP >= 100 pg/mL", 3.2, 2.2, 4.3,
                 "An elevated BNP supports heart failure.",
                 ["estimated:bnp_ge_100_lr_positive_not_in_abstract"]),
        _stratum("ntprobnp_below_300", "NT-proBNP < 300 pg/mL", 0.11, 0.07, 0.2,
                 "A low NT-proBNP argues against heart failure (assumed equivalent to BNP < 100).",
                 ["estimated:ntprobnp_rule_out_assumed_equivalent_to_bnp_100"]),
        _stratum("ntprobnp_300_or_more", "NT-proBNP >= 300 pg/mL", 3.2, 2.2, 4.3,
                 "An elevated NT-proBNP supports heart failure.",
                 ["estimated:ntprobnp_ge_300_lr_positive"]),
        _stratum("cxr_pulmonary_venous_congestion", "Chest radiograph: pulmonary venous congestion", 12.0, 6.8, 21.0,
                 "Pulmonary venous congestion on chest radiograph strongly supports heart failure.",
                 ["sourced:pmid:16234501"]),
        _stratum("cxr_no_cardiomegaly", "Chest radiograph: no cardiomegaly", 0.33, 0.23, 0.48,
                 "A normal heart size on chest radiograph argues against heart failure.",
                 ["sourced:pmid:16234501"]),
    ],
}


def provenance_state(evidence: HypothesisEvidence) -> str:
    """sourced / estimated / seed_only, from provenance refs (any catalog row, not only result strata)."""
    refs = evidence.provenance_refs
    if any(ref.startswith("sourced:") for ref in refs):
        return "sourced"
    if any(ref.startswith(("estimated:", "estimate:")) for ref in refs):
        return "estimated"
    return "seed_only"
