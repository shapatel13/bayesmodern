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

## T4 prices (done)
- Source: Kaiser Permanente WA Central Hospital standard charges (the file SDBench's costing README names), in gitignored data/external/. SHA-256 e038cec6defd67253182d17647f11f0143c00d90390df73d7ccf344c89ca2914, Last-Modified 2026-11-20, retrieved 2026-11-24.
- src/evidence/data/test_prices_kpwa.json: 21/21 catalog tests priced (manual CPT, exact lookup, median Gross Charge). Visit convention from SDBench's harness source: $300 x (rounds + 1), opening encounter charged.
- Engine costs use these prices; the hand-entered costs in cost_catalog.py remain as the fallback when the snapshot is absent. Actual-workup vocabulary: 66.9% of instances priced (docs/T4_workup_vocabulary.md, names with n >= 30 only).

## T14 synthetic demo cases (draft done; owner edits)
- Three cases in apps/research_console/demo_cases/: (a) PE -> engine orders D-dimer first; (c) older-man chest pain -> ECG then troponin; (b) dyspnea with hypotension -> engine orders BNP/CXR before bedside ultrasound (engine gap, logged).

## T5 deterministic gatekeeper (done)
- Moved to src/sequential/gatekeeper.py. Actions: `visit` or a test slug; status `resulted` / `not_in_record` (charged, LR = 1). Imaging/procedure reports lose their Indication / History / Clinical information / Reason-for-exam sections. Never returns case-level diagnosis fields. Deterministic. Schema probe in docs/T5_schema.md (key paths, types, counts; headers with n >= 30).

## T6 result parser (done)
- src/sequential/result_parser.py + src/evidence/result_lrs.py. Stratum findings replace binary ones for D-dimer (age-adjusted cutoff, unit normalization) and BNP / NT-proBNP; report-text parsers for CXR (venous congestion, cardiomegaly, consolidation, effusion; negation-aware; orders ignored) and echo (LVEF, RV dilation); CTPA reuses the extractor pattern.
- Verified citations: PIOPED II (CTA alone 83% / 96%, PMID 16738268), Wang 2005 JAMA RCE (PMID 16234501), Stein 2004 D-dimer (PMID 15096330), ADJUST-PE (PMID 24643601), Lessler 2010 testing threshold 1.4% (PMID 20061065). Unverified values are marked `estimated` and listed in OWNER_REVIEW.md. 253 passed.

## T7 VOI policy + T8 runner (code done; full runs NOT yet done)
- src/sequential/policy.py: accuracy-gain VOI, P(r|d) = LR x q with derived reference rates and sum-to-1 checks, two-step lookahead over the top 5, deterministic tie-breaks; cost = chargemaster price + $300 round.
- src/eval/cost_curve.py, via `python -m eval.sequential_eval sdbench --lam-grid ...`: VOI over the lambda grid plus baselines (cheapest, entropy, random x10, vignette, actual workup) in a process pool; Wilson / bootstrap CIs; MAI-DxO markers from the verified PhysioNet page only (GPT-5 76.6% at ~$4,240; DxO no budget 80.3% at ~$4,980). The plan's "73.2% at $2,634" marker was not found on that page and is omitted.
- Smoke test (4 train cases): runs end to end, no errors. Check first: at lambda = 0, VOI committed right after the history & physical on these (out-of-scope) cases. Verify it orders tests on in-scope cases in the full train run.

## T7 fix (policy LRs) + T9 statistics (done)
- VOI policy now values CTA, D-dimer, NT-proBNP and troponin results with the same catalog LR rows the engine applies; it previously used the generic test LRs, which nearly never test. Demo cases: chest pain -> troponin; suspected PE -> CTPA (lambda <= 3e-5); hypotensive dyspnea (HF 0.95) -> commit (a pure accuracy objective doesn't value safety tests; noted for the talk).
- eval/compare.py adds a paired section when both runs have per-case records: Wilson CIs, exact McNemar, paired-bootstrap deltas for all-class Brier and ECE, OOS silent-error CIs. Example (T1, DiReCT dev): multiplier retirement Brier delta -0.012 [-0.020, -0.003]; McNemar p = 1.0.

## T11 coverage curve (done)
- scripts/t11_coverage.py (one 0.23 GB query; benchmark subjects excluded; ICD-10-era principal diagnoses for consistent categories). 83,115 admissions: PRIORI-X's 12 diagnoses cover 15.9%; the top 12 / 50 / 100 categories cover 27% / 57% / 73%.
- Largest "other" categories: sepsis without a coded source (A41), ischemic stroke (I63), AKI (N17), hip fracture (S72), cholecystitis (K80), subdural hematoma (S06), diabetes with hyperglycemia (E11), bowel obstruction (K56), cellulitis (L03), post-procedural infection (T81), diverticulitis (K57), atrial fibrillation (I48).
- Committed: src/evidence/data/other_decomposition.json (n >= 30, rest folded into "rare") and artifacts/figures/coverage_curve.png/.svg.

## T10 research console (must-haves done; nice-to-haves cut)
- apps/research_console/dec2_demo.py (`streamlit run apps/research_console/dec2_demo.py`), offline on the synthetic demo cases. Panels: top 3 + "not in catalog" with the prior source and reference population; most likely / must not miss (harm weights in src/evidence/data/harm_weights.json, owner review); recommended test with replayable ordering; evidence waterfall in log-odds with provenance textures and a reconciling "competition" step; provenance share; icon array with the "not in catalog" breakdown (prior only); test value-versus-price chart; what would change my mind.
- View models in src/ui/dec2_views.py; tests include a headless Streamlit AppTest render. Visual check in the browser pane not done (pane unavailable).
- Cut per the plan's cut order: threshold strip (T10.7), clinician-first mode (T10.8).

## T8 train run (done; development split only)
- 157 scored cases (29 in scope), 21 configurations, 0 errors, ~5 s per job. VOI at lambda = 0: in-scope top-1 31.0% [17-49%] at $1,359 per case. Recorded-workup ceiling (all recorded results revealed): 34.5% at >= $3,043. Cost-blind entropy reaches 24.1% only by $2,012+; cheapest-first <= 24.1% up to $3,210; random <= ~26% up to ~$5,400; history & exam alone 17.2% at $600; vignette 3.4% at $300. So on dev the VOI policy reaches ~90% of the information ceiling at ~45% of the recorded-workup cost (wide CIs).
- Sequential mode raises the OOS confident-error rate (vignette 0.8% -> ~5-7%): positive tests sometimes push out-of-scope cases into a confident named call (e.g. troponin in demand ischemia). Reported, not tuned.
- Fixes before the freeze: random-baseline cost CI now shows the range across seeds; lambda grid refined with 2e-6 and 5e-6 (gap between $999 and $1,359), chosen on train and written into PREREG.

## T12 freeze + held-out run, T13 figures (done)
- Frozen at tag dec2-freeze; held-out run once as pre-registered. Results with CIs and paired tests in docs/RESULTS_DEC2.md. Headline: all-class Brier 1.03 -> 0.37 (DiReCT) and 1.24 -> 0.30 (SDBench); ECE 0.094 -> 0.007 and 0.128 -> 0.010; DiReCT top-1 60.5% -> 72.6% (McNemar p = 0.004); SDBench VOI 40% at $651 vs recorded workup 43% at >= $3,296.
- Five figure sets in artifacts/figures/. The results table lives in RESULTS_DEC2.md (markdown, not an image).

## LRs from published sensitivity / specificity (2026-11-26/27, after the freeze; evidence update, not a bug fix)
- src/evidence/lr_sources.py: 18 entries from 9 abstracts verified via NCBI E-utilities; LR+ = sens/(1-spec), LR- = (1-sens)/spec, with back-solving when one LR plus sens or spec is reported. Overlay on LR_CATALOG and TEST_CATALOG. Sourced finding rows 6 -> 22 of 102. Full table: docs/LR_SOURCES.md.
- NT-proBNP: three age-aware strata (0.045 / 0.335 / 4.77). BUN:creatinine > 30 (extractor and SDBench BMP). Result parser reads CXR pulmonary edema and lung-ultrasound B-lines.
- App: the evidence waterfall now has a "where each number comes from" table (finding, applied LR, provenance, sens, spec, LR+, LR-, citation with PMID, population, caveat), and a full "Evidence sources" panel. Checked in the browser pane.
- Dev splits only (held-out sets not re-run), HEAD vs this change, open-world default:
  - DiReCT dev (167; 55 in scope): top-1 81.8% -> 81.8%; top-3 98.2% -> 100%; Brier 0.582 -> 0.582; ECE 0.305 -> 0.303. Out-of-scope silent confident errors 6.3% -> 8.0% (regression; positive sourced LRs push a few OOS cases into a confident named call).
  - SDBench train, vignette mode: identical in scope; OOS confident rate 0.8% -> 0.0%.
  - SDBench train cost curve: VOI at lambda = 0, top-1 34.5% at $1,404 -> 31.0% at $1,323; lambda >= 2e-6 unchanged in accuracy, cost within $20; all-class Brier 0.323 -> 0.318 across the middle of the grid. CIs fully overlap; net effect on dev is neutral.
- Tests: 271 pass. Changed assertions listed in OWNER_REVIEW.md.

## Approximate LR tier, round 2 (2026-11-27, after the freeze)
- 20 more entries in src/evidence/lr_sources.py: 8 sourced (PMID abstracts) and 12 approximate (secondary summaries, URL recorded, tier "approximate"). Findings with a published value 22 -> 38 of 102. Test-level values for hs-troponin, CXR, urinalysis, repeat HSV PCR. Meningitis fever value dropped (specificity unconfirmed).
- App: approximate tier gets its own hatch and caption share; sources table shows the tier.
- Dev splits only, round 1 vs round 2:
  - DiReCT dev: top-1 81.8% -> 81.8%; top-3 100% -> 98.2%; Brier 0.582 -> 0.584; ECE 0.303 -> 0.269; OOS silent confident errors 8.0% -> 8.9%.
  - SDBench train vignette: in-scope top-1 37.9% -> 34.5%; ECE 0.240 -> 0.216.
  - SDBench train cost curve: VOI at lambda = 0, 31.0% at $1,323 -> 34.5% at $1,265; lambda 5e-6 to 1e-4, 27.6%/24.1% -> 31.0% for $15-$60 more; lambda >= 5e-4, 17.2% -> 13.8%; all-class Brier ~0.316 -> ~0.332. One case on n = 29 in scope each way; CIs fully overlap.
- Behaviour change: troponin now ties or precedes the ECG for chest pain (sourced LR+ 14.4). Flagged in OWNER_REVIEW.md.
- Tests: 272 pass.

## Beyond either/or: 5 steps (2026-11-28, after the freeze; development splits only)
1. Catalog 12 -> 27 diagnoses (src/evidence/catalog_expansion.py; docs/CATALOG_EXPANSION.md). Priors rebuilt from MIMIC-IV-ED (catalog covers 27.4% of admitted principal diagnoses, was 15.4%). 11 new sourced LRs (PubMed abstracts), 2 approximate, 108 estimated.
2. Comorbidity DAG (src/evidence/comorbidity_dag.py): clinical edge directions, MIMIC-IV co-coding strengths (scripts/build_comorbidity_edges.py; 28 of 32 edges estimated from data, age-adjusted). 32% of admitted ED stays carry >= 2 catalog acute diagnoses.
3. Joint multi-label inference with a physiology layer (src/core/comorbidity.py), exact enumeration, 1-30 ms/case.
4. Expected-loss tests and Pauker-Kassirer treatment sets (src/core/expected_loss.py, decision_losses.json); `loss@d` policy in eval/cost_curve.py.
5. Validation (src/eval/multilabel_eval.py, scripts/build_direct_multilabel.py), demo page, figures. Results: docs/COMORBIDITY_MODEL.md. Headline: co-existing conditions found 45.6% (joint, calibrated) vs 8.9% (single label) at precision 35% vs 64%; original-scope DiReCT top-1 81.8% -> 78.2% (2 cases); expected-loss policy does not beat VOI on top-1 but narrows the treatment set.
- Tests: 318 pass (8 new in tests/unit/test_comorbidity.py).
- Finalized (2026-11-28): one demo, `streamlit run apps/research_console/priorix_demo.py` (open-world differential, joint conditions, treatment thresholds, harm-based next test with step-through results, causal graph, explained-by, evidence sources; 7 synthetic cases incl. 4 comorbidity cases in apps/research_console/demo_cases_comorbidity/). Joint base rates calibrated (x0.65, fitted on DiReCT dev). New-diagnosis test LRs used only by the loss layer. Presentation brief for slide-making: docs/PRESENTATION_BRIEF.md.
