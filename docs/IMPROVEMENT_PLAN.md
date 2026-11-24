# PRIORI-X Improvement Plan (2026-11-24)

## Where things stand

| Area | Current state |
|---|---|
| Diseases / tests / latent states | 12 / 21 / 12 |
| Likelihood ratios | 88 rows, all `hard_coded`; 46 of 88 cite only `estimate:` (unsourced) |
| LR registry files | 5 curated + 22 seed rows |
| Priors | hand-set contextual adjustments, no empirical pretest probabilities |
| Costs | hand-entered, unsourced |
| Evaluation | 2 benchmark cases (Brier 0.32, ECE 0.56), 12 demo cases, 1 reviewed case |
| Tests | 163 pass / 2 fail (next-test ranking goldens: LP vs CSF panel; blood cultures vs repeat Hgb) |
| Git | last commit 2026-04-12; ~1,300 uncommitted lines + 5 new core modules since |

The Bayesian machinery is sound. The binding constraint is the evidence it runs on (priors, LRs, costs) and
the absence of a real evaluation. The Lightning loop optimizes prompts, but prompts only touch extraction and
open-world proposals, not the posterior math.

## Guiding principle

Statistics learns the evidence; Lightning learns the extraction and the policy knobs.
- Priors and LRs are estimated from data with provenance and uncertainty, never learned by prompt search.
- Lightning gets two well-defined targets: extraction F1 against gold annotations, and the next-test policy
  against a cost-versus-accuracy reward.
- AGENTS.md still holds: reusable observation primitives, no disease-specific prompt logic.

## Data sources, mapped to the job each does

| Job | Source | Access | Notes |
|---|---|---|---|
| Empirical priors P(dx \| complaint, age, sex) | MIMIC-IV-ED (`mimiciv_ed.triage`, `diagnosis`, `edstays`) | BigQuery, working now | 425k ED stays, 158k admitted, linkable to hosp |
| Spectrum-matched, threshold-stratified lab LRs | MIMIC-IV hosp `labevents` + `diagnoses_icd`, restricted to the presenting complaint | BigQuery, working now | e.g. BNP for HF *among dyspnea presentations*, not all admissions |
| LR transportability check | eICU-CRD (multi-center) | BigQuery, working now | external validation of MIMIC-derived LRs |
| Extraction gold standard + disease KGs | MIMIC-IV-Ext-DiReCT | already local | 511 physician-annotated notes: observation, rationale, diagnosis |
| Cost-aware sequential benchmark | MIMIC-IV-Ext-SDBench v1.0.0 (Nori et al., *Science* 2026) | PhysioNet, request access | 488 cases; harness tracks workup cost; MAI-DxO comparison |
| Abdominal-pain module + sequential eval | MIMIC-IV-Ext-CDM v1.1 (Hager et al., *Nat Med* 2024) | PhysioNet, request access | 2,400 cases, 4 diseases, labs/imaging served on request |
| Silver-standard cases at scale | MIMIC-IV-Note `discharge`, `radiology` | BigQuery, working now | 332k discharge notes, 2.3M radiology reports |
| Policy sandbox, full-posterior calibration | DDXPlus (`aai530-group6/ddxplus`) | HF, CC-BY | 1.3M synthetic patients with a ground-truth differential distribution; synthetic, so not used for clinical LRs |
| Out-of-scope / humility tests | MedCaseReasoning (`zou-lab`, 14.5k), DiagnosisArena (915), CUPCase (3.6k) | HF, MIT/Apache | measures whether the system flags what it doesn't know |
| Test prices | CMS Clinical Lab Fee Schedule + Physician Fee Schedule | public | replaces hand-entered costs with sourced ones |

## Phases

### Phase 0: Stabilize (1-2 days)
1. Adjudicate the 2 failing ranking tests. If the cost-aware reorder is intended, update the goldens with a rationale.
2. Commit the uncommitted work on a branch in reviewable chunks.
3. Record a baseline metrics snapshot.

### Phase 1: An evaluation harness before any tuning (week 1-2)
- Freeze held-out test splits before touching evidence.
- Metrics: in-scope top-1 and top-3 accuracy; Brier, log-loss and ECE on the posterior; can't-miss-diagnosis
  recall; out-of-scope flag rate (selective risk); cost-versus-accuracy Pareto frontier for next-test.
- Order: DiReCT (local, start now), then CDM, then SDBench (after DUA), with DDXPlus as the sandbox.

### Phase 2: Data-driven evidence (week 2-6), the core upgrade
- 2a **Priors** from MIMIC-IV-ED by chief complaint, age band and sex, mapped ICD to PRIORI-X disease keys.
- 2b **LRs** from MIMIC-IV hosp, estimated within the presenting-complaint population (spectrum bias), stratified
  by threshold rather than dichotomized, shrunk toward literature values, and tagged `estimated:mimic-iv` with CIs.
  Correct for **verification bias** (tests are ordered only when the disease is suspected) using inverse-probability
  weighting on test ordering. This is a causal-inference problem inside diagnosis, and it is where minicausal's
  machinery transfers directly.
- 2c **Costs** from the CMS fee schedules, with source and year.
- 2d **Coverage** from 12 to about 40 diseases, prioritized by ED volume times can't-miss severity. Use the DiReCT
  KGs for structure and add CDM's abdominal module (appendicitis, cholecystitis, diverticulitis, pancreatitis).

### Phase 3: Retarget self-improvement (week 5-8)
- Lightning optimizes the extraction prompt; reward = observation F1 against DiReCT annotations.
- Lightning and the deterministic optimizer tune next-test policy weights (cost λ, information gain, safety);
  reward = accuracy minus cost on CDM and SDBench, pre-trained on DDXPlus.
- Promotion gates unchanged: held-out validation plus safety, no online learning.

### Phase 4: Close the causal loop (week 8+)
`thresholds.py` (Pauker-Kassirer test and treatment thresholds) needs treatment benefit and harm. Source those from
identifiability-gated effect estimates produced by minicausal (with E-values) instead of hard-coding them. That is
the concrete point where the Bayesian and causal halves become one system.

## Compliance flags
- **LLM APIs and MIMIC.** PhysioNet's responsible-use guidance restricts sending credentialed data to third-party
  online LLM services. Any run of the OpenAI extraction path over MIMIC-derived text (DiReCT, CDM, SDBench, Note)
  must use an approved no-retention deployment (Azure OpenAI, Bedrock or Vertex with review opt-out) or a local model.
  The offline keyword extractor is unaffected.
- SDBench and CDM each need their own PhysioNet access request and DUA signature, even with existing credentialing.
- Keep minicausal's rules: dry-run before BigQuery spend, aggregates only in chat and logs, PHI cache gitignored.

## Student-sized workstreams
1. Evaluation harness and calibration (Phase 1)
2. Empirical priors from MIMIC-IV-ED (2a)
3. LR estimation with verification-bias correction (2b), the most publishable piece
4. Cost model from CMS schedules plus a value-of-information study (2c, Phase 3)
5. Lightning extraction and policy optimization (Phase 3)
6. Clinician-facing interface and human-factors testing
