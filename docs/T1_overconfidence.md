# T1: Why is the 70-90% bin overconfident? (dev splits only)

Open-world mode (empirical priors + explicit unlisted class). Dev splits only: DiReCT `dev`, SDBench `train` (opening vignette). Aggregates only; cells with n < 30 are flagged or pooled.

## A. H1, double counting: top-1 calibration by max_family_count

`max_family_count` = the largest number of applied findings (present or explicitly absent) in one physiological family (src/evidence/finding_families.py). If correlated findings were driving overconfidence, the gap should grow with this count.

| dataset | stratum | cases | top-1 ECE | top-1 70-90% bin |
|---|---|---|---|---|
| DiReCT dev | 0-1 | 67 | 0.051 | pred 0.82 / obs 0.85 [0.58, 0.96], gap -0.02, n=13 (small cell) |
| DiReCT dev | 2 | 56 | 0.046 | pred 0.80 / obs 0.82 [0.52, 0.95], gap -0.02, n=11 (small cell) |
| DiReCT dev | 3+ | 44 | 0.134 | pred 0.80 / obs 0.60 [0.36, 0.80], gap +0.20, n=15 (small cell) |
| SDBench train | 0+ | 157 | 0.092 | pred 0.77 / obs 0.50 [0.29, 0.71], gap +0.27, n=18 (small cell) |
| Pooled dev | 0-1 | 222 | 0.064 | pred 0.80 / obs 0.62 [0.44, 0.77], gap +0.18, n=29 (small cell) |
| Pooled dev | 2 | 58 | 0.053 | pred 0.80 / obs 0.85 [0.58, 0.96], gap -0.05, n=13 (small cell) |
| Pooled dev | 3+ | 44 | 0.134 | pred 0.80 / obs 0.60 [0.36, 0.80], gap +0.20, n=15 (small cell) |

## B. H2, stacked heuristics: ablation

`off` disables the contextual, coverage, contradiction and candidate-weight multipliers and explaining-away (setting `heuristic_multipliers_enabled=False`); the Bayesian update and priors are unchanged.

| dataset | multipliers | cases | all-class Brier | all-class ECE | all-class 70-90% bin |
|---|---|---|---|---|---|
| DiReCT dev | on | 167 | 0.334 | 0.005 | pred 0.81 / obs 0.74 [0.59, 0.85], gap +0.07, n=39 |
| DiReCT dev | off | 167 | 0.321 | 0.006 | pred 0.82 / obs 0.80 [0.66, 0.90], gap +0.01, n=41 |
| SDBench train | on | 157 | 0.280 | 0.013 | pred 0.77 / obs 0.50 [0.29, 0.71], gap +0.27, n=18 (small cell) |
| SDBench train | off | 157 | 0.277 | 0.010 | pred 0.79 / obs 0.60 [0.41, 0.77], gap +0.19, n=25 (small cell) |
| Pooled dev | on | 324 | 0.308 | 0.009 | pred 0.80 / obs 0.67 [0.54, 0.78], gap +0.13, n=57 |
| Pooled dev | off | 324 | 0.300 | 0.007 | pred 0.81 / obs 0.73 [0.61, 0.82], gap +0.08, n=66 |

## Conclusion

**Both hypotheses have support; H2 is stronger and acts first.**

- **H2 (stacked heuristics): supported.** Turning the multipliers off improves every pooled calibration measure
  (all-class Brier 0.308 -> 0.300, all-class ECE 0.009 -> 0.007, 70-90% gap +0.13 -> +0.08, n = 57-66). On
  DiReCT the 70-90% gap essentially closes (+0.07 -> +0.01, n ~ 40). Accuracy doesn't suffer: DiReCT top-1
  0.80 -> 0.82 (PE 0.54 -> 0.62); SDBench top-1 0.41 -> 0.38, which is one pneumonia case of 29 and within noise.
- **H1 (double counting): suggestive on DiReCT, not established.** Notes with 3+ applied findings in one family
  have top-1 ECE 0.134 versus ~0.05 for 0-2. Their 70-90% bin gap is +0.20 versus ~-0.02, but every one of these
  bins has n < 30 (flagged).
- **SDBench's remaining gap is not double counting.** Opening vignettes carry almost no findings (all cases pool
  into one stratum), yet the 70-90% bin is still overconfident (gap +0.19 with multipliers off, n = 25, small
  cell). That points to the priors and labels, not the likelihoods: ICD-coded principal diagnoses in the prior
  table versus SDBench's LLM-extracted diagnosis labels, plus the ambiguous-label exclusions. To revisit after
  Dec 2 (prior recalibration against the benchmark's label definition).

**Decision for T2:** retire the heuristic multipliers in the open-world default (H2), keeping them only in legacy
closed-world mode. Then fit family damping alpha on dev with 5-fold CV (H1) and keep it only if it reduces the
CV 70-90% gap without hurting Brier.
