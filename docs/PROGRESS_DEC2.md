# Dec 2 progress log

Branch `dec2-sequential` (from `phase0-stabilize` @ 23472e5). Not pushed.

## Setup (2026-11-24)
- Branch created. Price file moved to gitignored `data/external/`. `docs/OWNER_REVIEW.md` started.

## T1 overconfidence diagnosis (done)
- Added `heuristic_multipliers_enabled` (default True, unchanged) plus harness flag `--no-heuristic-multipliers`; `finding_families.py`; `eval/stats.py` (Wilson CI, reliability, ECE, Brier, bin gap, paired bootstrap, exact McNemar); per-case `max_family_count` in eval records.
- Result (`docs/T1_overconfidence.md`): H2 supported. Multipliers off: pooled dev Brier 0.308 -> 0.300, ECE 0.009 -> 0.007, 70-90% gap +0.13 -> +0.08; DiReCT top-1 0.80 -> 0.82. H1 suggestive on DiReCT (3+ family stratum ECE 0.134 vs ~0.05), small cells. SDBench gap is prior/label-driven, not likelihood-driven.
- Next: T2 = retire multipliers in the open-world default, then CV-fitted family damping.

## T3 open-world default + decision layer (done)
- `empirical_priors_enabled=True` by default; `PRIORI_CLOSED_WORLD_LEGACY=true` restores closed-world exactly (validator: hand-set priors, multipliers on, no damping). Heuristic multipliers off in open-world mode (T1).
- Open-world mode exposed unsafe decision-layer behaviour (meningitis triad: every test "unnecessary"; GI bleed 0.6% despite melena). Fixes: two-complaint prior mixture; can't-miss rule-out band (1% <= p < 18% -> most sensitive test cost-exempt and "worth it now"); open-world triage on can't-miss probability; family damping implemented (alpha fit pending, T2).
- Tests are now hermetic (tests/conftest.py blocks .env and live LLM). `tests/legacy_closed_world/` holds 18 closed-world goldens. 3 default-mode assertions rewritten as direction checks. 239 passed.

## T2 calibration fix (done)
- 5-fold CV over alpha in {1.0, 0.7, 0.5, 0.3, 0.15} on 324 dev cases: every fold picks alpha = 1, so family damping stays off. Overconfidence is resolved by the multiplier retirement plus the prior mixture: 70-90% gap +0.13 -> +0.026, Brier 0.308 -> 0.288, ECE 0.009 -> 0.005. See docs/T2_calibration.md.
