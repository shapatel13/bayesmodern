# Dec 2 held-out results (T12)

Run once from tag `dec2-freeze` (code 5efcff6, config hash 314a1d680d58), exactly as pre-registered in
`docs/PREREG_DEC2.md`. **This is the second use of both held-out sets** (first: end of Phase 2a, 2026-11-24). No
engine change was made after the freeze; only reporting and figure code changed.

## Primary metrics: open world vs closed world (paired)

| | DiReCT test (336 unique notes: 124 in scope, 212 out) | SDBench published, opening vignette (312: 65 in, 247 out) |
|---|---|---|
| All-class Brier | 1.031 -> **0.373**, delta -0.658 [-0.736, -0.578] | 1.244 -> **0.299**, delta -0.945 [-1.027, -0.858] |
| All-class ECE | 0.094 -> **0.007**, delta -0.086 [-0.095, -0.074] | 0.128 -> **0.010**, delta -0.118 [-0.126, -0.107] |
| OOS silent confident errors | 21.7% [16.7, 27.7] -> **8.0%** [5.1, 12.5] | 0.4% [0.1, 2.3] -> 0.0% [0.0, 1.5] |
| In-scope top-1 | 60.5% [51.7, 68.6] -> **72.6%** [64.1, 79.7]; McNemar p = 0.004 (5 vs 20 discordant) | 32.3% [22.2, 44.4] -> **47.7%** [36.0, 59.6]; McNemar p = 0.076 (8 vs 18) |

Paired bootstrap, 2,000 resamples; Wilson CIs; exact McNemar.

## Primary metric 5: sequential cost curve (SDBench published, open world)

| Policy | In-scope top-1 [95% CI] | Mean cost per case [95% CI] |
|---|---|---|
| Opening vignette only | 13.8% [7.5, 24.3] | $300 |
| History & exam | 30.8% [20.9, 42.8] | $600 |
| **VOI, lambda = 2e-4** | **40.0%** [29.0, 52.1] | **$651** [$635, $668] |
| VOI, lambda = 0 (most testing) | 40.0% [29.0, 52.1] | $1,196 [$1,063, $1,339] |
| Cost-blind information gain, 1 / 8 tests | 40.0% / 44.6% | $1,293 / $5,198 |
| Cheapest test first, 4 / 8 tests | 30.8% / 35.4% | $1,864 / $3,210 |
| Random order, 8 tests (10 seeds) | 35.5% (seed range 30.8-44.6) | $5,401 (range $4,041-$6,601) |
| Recorded workup (all recorded results revealed; information ceiling) | 43.1% [31.8, 55.2] | >= $3,296 (lower bound) |

**Reading:** the VOI policy reaches 40% in-scope accuracy, 93% of this engine's information ceiling, at $651 per case.
That is about a fifth of the recorded workup's lower-bound cost, and the cost-blind policy needs about twice the cost
($1,293) for the same accuracy. CIs are wide (65 in-scope cases). Reference only, not head-to-head (LLM gatekeeper and
judge, all diseases): GPT-5 baseline 76.6% at ~$4,240; DxO without budget 80.3% at ~$4,980 (PhysioNet page).

## Secondary and caveats

- Top-3 is unchanged (DiReCT 0.96 -> 0.95; SDBench 0.78 -> 0.77); gate recall unchanged (0.99; 0.78).
- Per diagnosis (cells < 30 flagged): SDBench ACS 0.10 -> 0.80 (n=10), HF 0.08 -> 0.92 (n=12), pneumonia 0.80 -> 0.40
  (n=20; closed world called pneumonia by default), PE 0/10 in both (no vignette can lift PE over "other").
- **Residual overconfidence:** the 70-90% bin on SDBench open world: predicted 0.80, observed 0.57 (n = 49),
  consistent with the T1 diagnosis (ICD-coded prior labels vs SDBench's LLM-extracted labels).
- Sequential mode raises the out-of-scope confident-error rate to 4-7% (vignette 0.4%): positive tests sometimes push
  out-of-scope cases to a confident named call.

## Deviations and data notes (reported, not fixed)

- The DiReCT closed-world arm wrote no output on its first parallel launch (stderr not captured). Rerunning the
  identical command completed with 0 errors; it was the arm's only completed run.
- 8 DiReCT notes are filed under two category folders (all out of scope). Unpaired per-run summaries count them twice
  (344 rows); the paired analysis above uses 336 unique notes.
- Figures: artifacts/figures/reliability_direct_test.*, reliability_sdbench_published.*, cost_curve_sdbench_published.*,
  coverage_curve.*, waterfall_/icon_array_demo-chest-pain-older-man.*.
