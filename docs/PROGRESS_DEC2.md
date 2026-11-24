# Dec 2 progress log

Branch `dec2-sequential` (from `phase0-stabilize` @ 23472e5). Not pushed.

## Setup (2026-11-24)
- Branch created. Price file moved to gitignored `data/external/`. `docs/OWNER_REVIEW.md` started.

## T1 overconfidence diagnosis (done)
- Added `heuristic_multipliers_enabled` (default True, unchanged) plus harness flag `--no-heuristic-multipliers`; `finding_families.py`; `eval/stats.py` (Wilson CI, reliability, ECE, Brier, bin gap, paired bootstrap, exact McNemar); per-case `max_family_count` in eval records.
- Result (`docs/T1_overconfidence.md`): H2 supported. Multipliers off: pooled dev Brier 0.308 -> 0.300, ECE 0.009 -> 0.007, 70-90% gap +0.13 -> +0.08; DiReCT top-1 0.80 -> 0.82. H1 suggestive on DiReCT (3+ family stratum ECE 0.134 vs ~0.05), small cells. SDBench gap is prior/label-driven, not likelihood-driven.
- Next: T2 = retire multipliers in the open-world default, then CV-fitted family damping.
