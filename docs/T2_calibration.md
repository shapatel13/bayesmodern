# T2: family-damping calibration fit (dev only, 5-fold CV)

Cases: 320 (DiReCT dev + SDBench train, open-world default, multipliers off). Folds by case-id hash; alpha chosen per fold by minimizing per-case log-loss on the other four folds.

## In-sample by alpha (for orientation; selection uses CV only)

| alpha | log-loss | all-class Brier | all-class ECE | 70-90% gap | in-scope top-1 |
|---|---|---|---|---|---|
| 1.0 | 0.6341 | 0.2881 | 0.0051 | +0.026 (n=63) | 0.667 |
| 0.7 | 0.6367 | 0.2894 | 0.0041 | +0.039 (n=63) | 0.667 |
| 0.5 | 0.6402 | 0.2913 | 0.0065 | +0.047 (n=65) | 0.667 |
| 0.3 | 0.6454 | 0.2942 | 0.0062 | +0.061 (n=65) | 0.667 |
| 0.15 | 0.6505 | 0.2970 | 0.0064 | +0.049 (n=64) | 0.667 |

## Cross-validated

Alpha chosen per fold: ['1.0', '1.0', '1.0', '1.0', '1.0']

| | log-loss | all-class Brier | all-class ECE | 70-90% gap | in-scope top-1 |
|---|---|---|---|---|---|
| no damping (alpha=1) | 0.6341 | 0.2881 | 0.0051 | +0.026 (n=63) | 0.667 |
| CV-selected damping | 0.6341 | 0.2881 | 0.0051 | +0.026 (n=63) | 0.667 |

Paired bootstrap, CV log-loss minus no-damping log-loss: +0.0000 [95% CI +0.0000, +0.0000].

## Conclusion

**Family damping is not supported; it stays implemented but off (`family_damping_alpha=None`).** Every CV fold
selects alpha = 1. On aggregate, damping makes log-loss and the 70-90% gap slightly worse, so the H1 signal from T1
(the 3+ family stratum on DiReCT, small cells) doesn't generalize to a global fix.

**The overconfidence is resolved by T1's H2 fix plus the two-complaint prior mixture (T3).** On the same 324 dev
cases versus the pre-T1 default (multipliers on, single-complaint priors):

| | pre-T1 default | current default |
|---|---|---|
| all-class Brier | 0.308 | 0.288 |
| all-class ECE | 0.009 | 0.005 |
| 70-90% bin gap | +0.13 (n=57) | +0.026 (n=63) |

T2's done-criteria are met: Brier and ECE are no worse and the 70-90% gap is smaller. Temperature scaling isn't
needed. Full latent-state routing (T2a) stays on the post-Dec 2 list in case richer cases (CDM) re-expose double
counting.
