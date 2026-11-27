# Likelihood ratios computed from published sensitivity / specificity

Added 2026-11-26, after the Dec 2 freeze (tag `dec2-freeze`). **This is an evidence update, not a bug fix.** The
held-out numbers in RESULTS_DEC2.md were produced before it and are not re-run; only the dev splits (DiReCT `dev`,
SDBench `train`) are used to show the effect.

Code: `src/evidence/lr_sources.py` holds what each abstract reports and computes the LRs:

    LR+ = sensitivity / (1 - specificity)        LR- = (1 - sensitivity) / specificity

When a source reports one LR plus specificity (or sensitivity), the missing accuracy figure is back-solved:
sens = LR+ x (1 - spec), or spec = 1 - sens / LR+. If a side is not reported at all, it keeps its earlier catalog
value and the row is tagged `estimated:lr_<side>_not_in_source`. Every number was read from the abstract via NCBI
E-utilities. No citation here is unverified.

Applied as an overlay: finding rows in `LR_CATALOG` (end of `lr_catalog.py`) and test-level LRs in `TEST_CATALOG`
(end of `cost_catalog.py`). The app shows the source for each waterfall step, plus a full "Evidence sources" panel.

## Finding-level LRs

| Diagnosis | Finding | Reported | LR+ | LR- | Before | PMID |
|---|---|---|---|---|---|---|
| ACS | Pain radiation | spec 0.96, LR+ 2.6 (1.8-3.7) | 2.6 | 0.93 | 2.1 / 0.8 | 26547467 |
| ACS | ECG ischemia | spec 0.91, LR+ 3.6 (1.6-5.7) | 3.6 | 0.74 | 3.6 / 0.55 | 26547467 |
| ACS | Pleuritic / positional / reproducible pain (new) | LR 0.2-0.3 | 0.25 | 1.0 (not reported) | n/a | 16304077 |
| Heart failure | Reduced EF (bedside echo) | LR+ 4.1 (2.4-7.2) | 4.1 | 0.6 (est.) | 3.8 / 0.6 | 26910112 |
| Heart failure | Crackles | LR- 0.51 (0.37-0.70) | 2.0 (est.) | 0.51 | 2.0 / 0.7 | 16234501 |
| Heart failure | CXR pulmonary edema (new) | LR+ 4.8 (3.6-6.4) | 4.8 | 1.0 (not reported) | n/a | 26910112 |
| Heart failure | Lung-ultrasound B-lines (new) | LR+ 7.4 (4.2-12.8), LR- 0.16 (0.05-0.51) | 7.4 | 0.16 | n/a | 26910112 |
| Heart failure | NT-proBNP <= 300 ng/L | sens 97.9%, spec 46.2% (two dichotomies, see below) | 0.045 | stratum | 0.11 (est.) | 42888496 |
| Heart failure | NT-proBNP 300 to age threshold | as above | 0.335 | stratum | n/a | 42888496 |
| Heart failure | NT-proBNP >= age threshold (450 / 900 / 1,800) | sens 85.9%, spec 82.0% | 4.77 | stratum | 3.2 (est., >= 300) | 42888496 |
| PE | RV strain (TTE) | sens 0.53, spec 0.83 | 3.12 | 0.57 | 3.2 / 0.65 | 28495379 |
| Bacterial meningitis | Neck stiffness | sens 0.30, LR+ 0.94 | 0.94 | 1.03 | **3.6 / 0.55** | 12060874 |
| Upper GI bleed | Melena | LR+ 5.1-5.9 | 5.5 | 0.55 (est.) | 5.5 / 0.55 | 22416103 |
| Upper GI bleed | BUN:creatinine > 30 (new) | LR+ 7.5 (2.8-12.0) | 7.5 | 1.0 (not reported) | n/a | 22416103 |
| Pyelonephritis / urosepsis | Dysuria | LR+ 1.5, LR- 0.5 | 1.5 | 0.5 | 2.6 / 0.74 | 12020306 |
| Pyelonephritis / urosepsis | Flank pain (back pain proxy) | LR+ 1.6, LR- 0.8 | 1.6 | 0.8 | 3.1 / 0.7 | 12020306 |

## Test-level LRs (used to value tests before ordering)

| Test | Diagnosis | Reported | LR+ | LR- | Before | PMID |
|---|---|---|---|---|---|---|
| ECG | ACS | spec 0.91, LR+ 3.6 | 3.6 | 0.74 | 3.4 / 0.5 | 26547467 |
| NT-proBNP (age thresholds) | Heart failure | sens 0.859, spec 0.820 | 4.77 | 0.17 | 3.1 / 0.3 | 42888496 |
| Bedside echo (RV strain) | PE | sens 0.53, spec 0.83 | 3.12 | 0.57 | 1.7 / 0.88 | 28495379 |
| CT pulmonary angiogram | PE | sens 0.83, spec 0.96 (CTA alone) | 20.8 | 0.18 | 8.0 / 0.1 | 16738268 |
| D-dimer (ELISA) | PE | LR+ 1.5-2.5, LR- 0.13 (0.03-0.58) | 1.8 | 0.13 | 2.2 / 0.2 | 15096330 |

## NT-proBNP strata

The meta-analysis reports two dichotomies: rule-out at <= 300 ng/L (sens 97.9%, spec 46.2%) and age-dependent
rule-in thresholds (sens 85.9%, spec 82.0%). The three strata follow from the differences:
P(stratum | HF) / P(stratum | no HF) = 0.021/0.462, 0.120/0.358, 0.859/0.180. The age-dependent figures come from a
14,410-patient subset, so the middle stratum is approximate. Parsed in `sequential/result_parser.py` with the
patient's age. The VOI policy values the NT-proBNP order with the test-level dichotomy (4.77 / 0.17).

## Caveats

- Catalog LRs are disease-versus-rest. Most sources compare the disease against the other diagnoses in a selected
  population (ED dyspnea, suspected meningitis, GI bleeding). Complaint-conditioned priors keep the populations
  roughly aligned, but spectrum differences remain.
- **Neck stiffness** (Thomas 2002): the reference standard was CSF pleocytosis (any meningitis), not bacterial
  meningitis specifically. Nuchal rigidity did not discriminate. The catalog's earlier 3.6 was an unsourced
  estimate. The LP-first behaviour in the meningitis demo still holds, driven by fever, altered mental status and
  the can't-miss rule.
- **Pain radiation**: the source defines this as radiation to both arms; the extractor fires on either arm or the
  jaw, so LR+ may be overstated for one-sided radiation.
- **Urinary LRs** come from uncomplicated UTI in women, not urosepsis.
- **Free-text "B-lines"** still maps to `crackles` in the extractor (same pulmonary-edema signal; avoids counting it
  twice). The sourced `lus_b_lines` LR applies only when the echo / ultrasound result parser reads a B-line
  pattern. Mapping free text to the new key moved a mixed HF + GI-bleed test case from HF 0.70 to 0.95: correlated
  findings were multiplied as if independent.

## Looked at, not used

- Devillé 2004 (urine dipstick): reports diagnostic odds ratios only; no sens/spec pair for the strata used.
- Pickering 2017 (hs-TnT single measurement): assay mismatch with MIMIC's conventional troponin T.
- Marchello 2019 (pneumonia) and Attia 1999 (meningitis RCE): composite rules the extractor doesn't produce.
- PIOPED II clinical abstract: no extractable figures for the findings in question.

## Effect on the dev splits (held-out sets not re-run)

| | Before | After |
|---|---|---|
| DiReCT dev, in-scope top-1 / top-3 | 81.8% / 98.2% | 81.8% / 100% |
| DiReCT dev, Brier / ECE | 0.582 / 0.305 | 0.582 / 0.303 |
| DiReCT dev, out-of-scope silent confident errors | 6.3% | 8.0% |
| SDBench train cost curve, VOI at lambda = 0 | 34.5% at $1,404 | 31.0% at $1,323 |
| SDBench train, all-class Brier (lambda 2e-6 to 2e-4) | 0.320-0.324 | 0.315-0.320 |

Neutral within the confidence intervals. The changes make the numbers defensible, not the scores higher. The small rise in
out-of-scope confident errors comes from stronger sourced positive LRs and is reported, not tuned away.

## Coverage after this change

102 finding rows: 22 sourced (was 6), 44 estimated, 36 seed only. The remaining estimated and seed-only rows have no
verified sensitivity/specificity yet. See OWNER_REVIEW.md.
