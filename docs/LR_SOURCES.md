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


## Round 2 (2026-11-27): wider search, approximate values accepted

The owner asked for approximate values where exact ones are not available. A second tier was added:
`approximate:<url>` provenance means the number comes from a secondary summary (review page, teaching site or
web-search summary of a named study) and the original paper was not read. The app shows it as its own texture
(horizontal lines) and its own tier in the sources table.

Sourced (read in the abstract via NCBI E-utilities):

| Diagnosis | Finding / test | Reported | LR+ | LR- | Before | PMID |
|---|---|---|---|---|---|---|
| PE | Hemodynamic instability (shock) | pooled LR 4.07 | 4.07 | 0.82 (est.) | 1.8 / 0.82 | 18089542 |
| PE | Hemoptysis | pooled LR 1.62 | 1.62 | 0.88 (est.) | 2.0 / 0.88 | 18089542 |
| PE | Unilateral calf symptoms (leg swelling) | pooled LR 2.11 | 2.11 | 0.76 (est.) | 2.6 / 0.76 | 18089542 |
| PE | Dyspnea | absence: LR 0.521 | 1.4 (est.) | 0.52 | 1.4 / 0.88 | 18089542 |
| ACS | Troponin positive; test: troponin | conventional assay sens 0.72, spec 0.95 | 14.4 | 0.29 | 4.5 / 0.4 | 25295240 |
| Pyelonephritis / urosepsis | Nitrite positive | LR+ 7.5-24.5 (lower bound used) | 7.5 | 0.8 (est.) | 2.4 / 0.8 | 23859578 |
| Pyelonephritis / urosepsis | Pyuria | negative LE LR- 0.2 | 3.0 (est.) | 0.2 | 3.0 / 0.68 | 23859578 |

Approximate (secondary summaries; page recorded in the code and shown in the app):

| Diagnosis | Finding / test | Value used | LR+ | LR- | Before | Page |
|---|---|---|---|---|---|---|
| ACS | Pressure-like ("typical") chest pain | Fanaroff 2015 via summary | 1.9 | 0.52 | 2.2 / 0.7 | umem.org pearl 1770 |
| ACS | Diaphoresis | Fanaroff via summary (1.3-1.4) | 1.4 | 0.8 (est.) | 1.9 / 0.8 | aafp.org 2018 od2 |
| ACS | Hemodynamic instability (SBP < 100) | Fanaroff via summary, CI 0.98-15 | 3.9 | 0.86 (est.) | 1.75 / 0.86 | umem.org pearl 1770 |
| Pneumonia | Fever (> 37.8 C) | Metlay 1997 via UW tables | 1.2 | 0.66 | 2.1 / 0.5 | depts.washington.edu/physdx |
| Pneumonia | Crackles | pooled LR+ 3.2 (CCJM 2017); LR- Metlay range midpoint | 3.2 | 0.75 | 2.5 / 0.7 | ccjm.org 84/12/943 |
| Pneumonia | Lung opacity; test: chest radiograph | CXR vs CT sens 0.435, spec 0.93 | 6.2 | 0.61 | 3.8 / 0.52 (test 3.0 / 0.4) | PMC3556231 |
| Heart failure | Elevated JVP | most conservative of 3.9-9.7 | 3.9 | 0.68 (est.) | 2.6 / 0.68 | georgetown bedside page |
| Pyelonephritis / urosepsis | Test: urinalysis | LE or nitrite sens 0.75, spec 0.82 (lower bounds) | 4.2 | 0.30 | 3.2 / 0.38 | aafp.org 2005 p933 |
| HSV encephalitis | Timed negative CSF HSV PCR | PCR sens 0.96, spec 0.99 -> LR of a negative | 0.04 | n/a | 0.04 | litfl.com |
| HSV encephalitis | Test: repeat CSF HSV PCR | LR+ 0.96/0.01 | 96 | 0.25 (kept) | 10 / 0.25 | litfl.com |
| HSV encephalitis | Temporal-lobe MRI pattern | MRI sens ~0.80, spec 100% (one cohort, capped at 0.95) | 16 | 0.21 | 2.6 / 0.86 | PMC5021199 |

Considered and not used:
- **Meningitis fever** (Attia 1999 via summary: sens 85%, spec "around 45%"): the specificity was only in a
  search summary, not on a page I read. Applying it (LR 1.55 / 0.33) also took the lumbar puncture out of first place
  for fever + neck stiffness + photophobia. Dropped.
- **HSV no-pleocytosis**: 16-24% of HSV encephalitis has a normal initial CSF cell count (two cohorts), but no
  specificity was found, so no LR can be computed.
- **HSV EEG**: summary gives sens 84%, spec 32% for any EEG abnormality, but the catalog finding is "no classic
  temporal features", a different test.
- **Renal ultrasound**: the pooled POCUS values (2.85 / 0.39, PMID 29427476) are for kidney stones, not obstruction.
- **Blood cultures, endoscopy, CSF Gram stain**: only yields or sensitivities found, no specificity.
- **PE tachycardia, pleuritic pain, fever, hypoxemia**: West 2007 says these have LRs "near one" without giving them.
- **Metabolic encephalopathy and medication-toxicity rows**: modelling constructs with no published sens/spec.

Behaviour changes, accepted and flagged:
- Troponin (LR+ 14.4) now ties the ECG for first test in chest pain; tests accept either order. The "ECG within
  10 minutes" guideline is a protocol, not a value-of-information result, and is not modelled.
- The HSV MRI pattern (16) is far stronger than the non-HSV row (2.2, still estimated). The HSV gold case (two
  negative PCRs) still moves away from HSV, because the corrected negative-PCR LR (0.04) is applied.

Effect on the dev splits (previous commit vs round 2):

| | Round 1 | Round 2 |
|---|---|---|
| DiReCT dev, in-scope top-1 / top-3 | 81.8% / 100% | 81.8% / 98.2% |
| DiReCT dev, Brier / ECE | 0.582 / 0.303 | 0.584 / 0.269 |
| DiReCT dev, out-of-scope silent confident errors | 8.0% | 8.9% |
| SDBench train (vignette), in-scope top-1 / ECE | 37.9% / 0.240 | 34.5% / 0.216 |
| SDBench train cost curve, VOI at lambda = 0 | 31.0% at $1,323 | 34.5% at $1,265 |
| SDBench train cost curve, VOI at lambda 5e-6 to 1e-4 | 27.6% / 24.1% at $736-$1,031 | 31.0% at $752-$1,088 |
| SDBench train cost curve, VOI at lambda 5e-4 to 1e-3 | 17.2% at ~$605 | 13.8% at ~$604 |
| SDBench train cost curve, all-class Brier (mid-grid) | ~0.316 | ~0.332 |
| SDBench train cost curve, out-of-scope confident error (mid-grid) | 6.2% | 6.2-7.0% |

Calibration improves on DiReCT and on SDBench vignettes; accuracy is flat to slightly lower (one case on each split). On the
SDBench cost curve, the sequential policy gains one case across most of the grid for $15-$60 more per case, loses one case at
the cheapest end, and its all-class Brier is slightly worse. All differences are one case on n = 29 in scope; none is outside noise.

## Coverage after this change

102 finding rows: 29 sourced, 9 approximate (38 with a published value; was 6 before 2026-11-26), 40 estimated, 24 seed only. The remaining estimated and seed-only rows have no
verified sensitivity/specificity yet. See OWNER_REVIEW.md.
