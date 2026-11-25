# Pre-registration: Dec 2 held-out evaluation (T12)

Written before the held-out run. The freeze block at the bottom is filled in by `scripts/t12_freeze.py` at the
`dec2-freeze` tag. Nothing in the engine may change between that tag and the run; after the run only bug fixes are
allowed, and they are reported as such.

## Held-out sets and prior use

- **DiReCT `test`** (hash split, ~70% of 511 notes): 124 in scope, 220 out of scope.
- **SDBench `published`** (validation + test, 325 cases; 13 ambiguous labels excluded): 65 in scope, 247 out of scope.
- Both were used once before, at the end of Phase 2a (2026-11-24). This run is their **second** use. No engine
  parameter, mapping rule or threshold has been fitted on either; all development used DiReCT `dev` and SDBench
  `train`.

## Arms

- **Open world (default):** empirical complaint-conditioned priors, explicit unlisted class, heuristic
  multipliers off, family damping off, can't-miss rule-out band, open-world triage.
- **Closed world (legacy):** `PRIORI_CLOSED_WORLD_LEGACY=true`, the pre-Dec-2 engine.
- Same cases, same extractor and same offline mode (live LLM forcibly disabled) in both arms.

## Primary metrics (vignette / note mode; open vs closed, paired)

1. **All-class Brier** over every probability the engine emits, including "not in catalog". Paired case-level
   bootstrap, 2,000 resamples, 95% CI of the difference.
2. **All-class ECE** (bins 0, .05, .1, .2, .3, .5, .7, .9, 1). Paired bootstrap CI of the difference; reliability
   diagram with per-bin counts and Wilson CIs, bins with n < 30 flagged.
3. **Silent-confident-error rate** on out-of-scope cases (top call >= 0.5 without the clinician-review flag).
   Wilson CIs per arm.
4. **In-scope top-1 accuracy.** Wilson CIs per arm; exact McNemar test for the paired difference.
5. **Sequential cost curve** on SDBench `published` (open world only): VOI policy at lambda in {0, 2e-6, 5e-6, 1e-5,
   2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3} (grid chosen on SDBench train), with baselines (cheapest-first, cost-blind entropy, random x10, vignette only,
   recorded workup). Per point: in-scope top-1 (Wilson CI), mean cost per case (bootstrap CI), all-class Brier,
   out-of-scope P(other), confident-error rate.

## Secondary metrics

- Top-3 accuracy and gate recall; per-diagnosis top-1 (cells with n < 30 flagged); the 70-90% bin gap.
- On the cost curve: the lambda at which VOI matches the recorded workup's accuracy, and its cost relative to the
  recorded workup (lower-bound cost).

## Planned comparisons and multiplicity

- Primary comparisons are open vs closed on metrics 1-4, on each held-out set separately (8 comparisons). They are
  reported with CIs and are not corrected for multiplicity. The question is the direction and size of each effect,
  not a family-wise claim.
- The cost curve is descriptive. MAI-DxO reference points (PhysioNet page: GPT-5 baseline 76.6% at ~$4,240; DxO
  without budget 80.3% at ~$4,980; 325 cases, LLM gatekeeper and judge) are shown as **not head-to-head**.

## Known limitations, stated in advance

- 12-disease catalog (15.9% coverage of ICD-10-era ED admissions); most cases are out of scope by design.
- Deterministic gatekeeper (no synthetic results for unperformed tests; PT/INR masked by de-identification);
  vignette mode is not the official interactive SDBench protocol.
- ICD-coded labels (priors) versus LLM-extracted labels (SDBench); single-center data (BIDMC).
- Several LRs are `estimated` (see docs/OWNER_REVIEW.md); priors are estimated on the same health system as the
  benchmarks, with benchmark subjects excluded.

## Commands (run from `src/`, `PRIORI_ENABLE_MIMIC=true`)

```
python -m eval.diagnostic_eval direct  --root <DiReCT> --split test      --empirical-priors --out <O>/direct_open
PRIORI_CLOSED_WORLD_LEGACY=true python -m eval.diagnostic_eval direct  --root <DiReCT> --split test --out <O>/direct_closed
python -m eval.diagnostic_eval sdbench --root <SDBench> --split published --empirical-priors --out <O>/sdbench_open
PRIORI_CLOSED_WORLD_LEGACY=true python -m eval.diagnostic_eval sdbench --root <SDBench> --split published --out <O>/sdbench_closed
python -m eval.sequential_eval sdbench --root <SDBench> --split published --lam-grid 0 2e-6 5e-6 1e-5 2e-5 5e-5 1e-4 2e-4 5e-4 1e-3 --out <O>/cost_curve
python -m eval.compare <O>/direct_closed <O>/direct_open --labels closed open
python -m eval.compare <O>/sdbench_closed <O>/sdbench_open --labels closed open
```

## Freeze block

- Frozen at: 2026-11-25T20:06:09+00:00
- Code commit: `5efcff6ad5295ed0ceb20e1869170eb93bb0f3aa` (the `dec2-freeze` tag adds only this block)
- Config hash: `314a1d680d583ec462ade9bd4fab9b9d470cefb40bee9a248105bec602b3c753`
- Reasoning settings (defaults): `{"empirical_priors_enabled": true, "closed_world_legacy": false, "heuristic_multipliers_enabled": false, "family_damping_alpha": null, "mechanism_dag_enabled": true, "open_world_reasoning_enabled": true, "seed": 17}`
- Parameter-file SHA-256 (first 16 hex):
  - `src/evidence/data/priors_mimic_ed_admitted.json`: `c582f4d86fa6ee68`
  - `src/evidence/data/kp_wa_cpt_prices.json`: `c81965a560d08391`
  - `src/evidence/data/test_prices_kpwa.json`: `eeecc70fdbdfb118`
  - `src/evidence/data/harm_weights.json`: `2e324907348bd770`
  - `src/evidence/data/other_decomposition.json`: `64a05a7552cf7e38`
  - `src/evidence/lr_catalog.py`: `c4ad2f5f152c9d1a`
  - `src/evidence/result_lrs.py`: `8a8a94eaa6604857`
  - `src/evidence/cost_catalog.py`: `e32f5ee5adca4412`
  - `src/evidence/disease_profiles.py`: `202d9f052c96eaf1`
  - `src/evidence/complaints.py`: `6b6a1499e406ba77`
  - `src/core/next_best_test.py`: `1a77b73b91bf903b`
  - `src/core/differential.py`: `9afb5a5d327849d1`
  - `src/sequential/policy.py`: `77e2843be26d17f8`
  - `src/sequential/gatekeeper.py`: `6b3bb8c5453d78bf`
  - `src/sequential/result_parser.py`: `a4ceb14826b612d0`
  - `src/datasets/adapters/sdbench.py`: `d22b15255b0f6a8d`
  - `src/datasets/adapters/direct.py`: `148efd314da7c798`
