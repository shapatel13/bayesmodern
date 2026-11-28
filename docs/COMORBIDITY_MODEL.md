# Beyond either/or: catalog expansion, comorbidity DAG, joint inference, expected loss (2026-11-28)

Five steps, done after the Dec 2 freeze. The frozen held-out results in RESULTS_DEC2.md are unchanged and were not
re-run; everything below is measured on the development splits (DiReCT dev, SDBench train) only.

| Step | What | Where |
|---|---|---|
| 1 | Catalog 12 -> 27 diagnoses (25 single-label + 2 complication-only) | `src/evidence/catalog_expansion.py`, `docs/CATALOG_EXPANSION.md` |
| 2 | Comorbidity DAG: clinical directions, MIMIC-IV strengths | `src/evidence/comorbidity_dag.py`, `scripts/build_comorbidity_edges.py` |
| 3 | Joint (multi-label) inference with a physiology layer | `src/core/comorbidity.py` |
| 4 | Expected-loss (Bayes risk) tests and treatment thresholds | `src/core/expected_loss.py`, `src/evidence/data/decision_losses.json` |
| 5 | Validation + demo | `src/eval/multilabel_eval.py`, `apps/research_console/priorix_demo.py` |

## Why

Diagnosis is not either/or. Among 155,539 adult ED stays admitted to hospital in MIMIC-IV (benchmark patients
excluded), **32% carry two or more of the catalog's acute diagnoses** and 61% at least one (acute HF codes only;
GERD/peptic ulcer counted only as principal). A COPD flare raises the work of breathing, which raises myocardial
oxygen demand, causes demand ischemia, worsens diastolic function and adds pulmonary congestion on top of the flare.
The single-label engine is a multinomial: those conditions compete for one unit of probability. It stays the
primary ranking (and the benchmark scorer); the joint model runs alongside it and answers "which set?".

## Step 2: the DAG

Three node types: diseases (binary), mechanisms (binary latent physiology), findings (observed).

Mechanisms: systemic inflammation, airflow obstruction, hypoperfusion, increased work of breathing (WOB), raised
LV filling pressure / congestion, myocardial injury.

The clinician's chain is an explicit path:

    COPD flare -> airflow obstruction -> work of breathing -> demand ischemia -> congestion -> crackles / B-lines / CXR edema / BNP
                                                         demand ischemia -> myocardial injury -> troponin

Who decides what (same rule as the causal workbench: the DAG is never automatic):
- **Direction**: clinical judgment, written next to each edge with its rationale. Co-coding is symmetric and cannot
  orient an edge. Where causation runs both ways (AF <-> HF) one direction is kept for acyclicity and recorded.
- **Strength, disease -> disease (32 edges)**: MIMIC-IV co-coding, all diagnosis positions, within age bands
  (18-39, 40-64, 65-79, 80+), pooled noisy-OR activation w = 1 - (1 - P(child | parent)) / (1 - P(child | no parent)),
  plus a Mantel-Haenszel risk ratio. 28 of 32 edges had >= 30 co-coded stays; the other 4 use the stated fallback.
  Examples: AF -> HF 0.28, ACS -> HF 0.25, HF -> AKI 0.23, COPD flare -> HF 0.20, DKA -> AKI 0.39,
  pneumonia -> AKI 0.17, gallstone disease -> pancreatitis 0.09. Co-coding is association, not causation (shared
  causes such as age are partly removed by the stratification, not fully).
- **Strength, disease -> mechanism and mechanism -> finding**: estimated (clinical judgment), provenance
  `estimate:comorbidity_dag_v1`, listed in `src/evidence/comorbidity_dag.py` for owner review.
- **Base rates**: P(condition coded anywhere | presenting complaint) from the same MIMIC query (multi-label priors;
  the single-label priors use the principal diagnosis only).

## Step 3: joint inference

Every conditional is a noisy-OR with a leak: P(child | parents) = 1 - (1 - leak) x prod(1 - w) over active parents.
Inference is **exact**: all 2^N states of the disease + mechanism nodes in the case (N <= 18; typically 10-15) are
enumerated in numpy (1-30 ms per case).

- Disease -> finding activations are back-solved from the existing LR catalog (sensitivity and specificity from
  LR+ and LR-), so both engines run on the same evidence. Findings that read out a physiological state (crackles,
  B-lines, CXR edema, JVP, BNP, troponin, wheeze, fever, ...) attach to the mechanism instead, so they count once.
  This is the principled replacement for naive-Bayes double counting (and for the family-damping heuristic).
- Explaining away is automatic: once congestion is explained (by HF, or by demand ischemia after a COPD flare),
  crackles stop pushing pneumonia. The app reports, per finding, which node explains it.
- Which diseases enter: the single-label candidates (by posterior), plus complications their edges point to
  (demand ischemia, AKI, AF, HF, COPD flare). Demand ischemia and AKI are complication-only: they are reported by the
  joint model but do not compete for the single label (on dev they took the label from the principal diagnosis:
  creatinine in HF -> "AKI", troponin in HF/PE -> "demand ischemia").

Output: P(present) for each condition and mechanism, the most probable combinations, per-finding explanations, and
the active causal edges. The existing single-label engine is not changed by this module.

## Step 4: expected loss

    R(p) = sum_d min(p_d x miss_d, (1 - p_d) x over_d)        treat d  <=>  p_d > t_d = over_d / (over_d + miss_d)
    net value of a test = [R(p) - E_result R(p | result)] - price / (dollars per harm unit) - test harm
    test harm = radiation x 2 + contrast nephrotoxicity x 2 + invasiveness x 6 + bleeding x 6 + logistics x 0.5

- miss_d / over_d (harm of missing vs needlessly treating) are estimates in `decision_losses.json`, e.g. PE 60 / 8
  (t = 12%), meningitis 95 / 3 (t = 3%), GERD 3 / 0.5. Owner review pending.
- The decision is a treatment SET, one threshold per condition (Pauker & Kassirer, NEJM 1980), so "treat the COPD
  flare and the heart failure" is a natural output.
- The predictive distribution of each test result comes from the joint model's exact state posterior, so a test's
  value accounts for comorbidity (troponin is worth less when demand ischemia already explains a rise).
- Higher price or higher test risk lowers net value one-for-one; testing stops when no test has positive net value.
  `dollars per harm unit` is the single exchange rate swept to trace a cost curve.

## Step 5: results (development splits only; held-out sets not touched)

### Coverage
- MIMIC-IV-ED admitted stays whose principal diagnosis is in the catalog: 15.4% -> 27.4% ("other" 0.846 -> 0.726).
- DiReCT dev cases that can be scored: 55 -> 129 (COPD, asthma, AF, aortic dissection, stroke, epilepsy, GERD,
  peptic ulcer / gastritis now in scope). SDBench train in scope: 29 -> 47.

### Single-label engine (DiReCT dev, open world, empirical priors)

| | Before (12 dx) | After (25 single-label dx) |
|---|---|---|
| Original 12-diagnosis cases (n = 55), top-1 / top-3 | 81.8% / 98.2% | 78.2% / 98.2% |
| Newly in-scope cases (n = 74), top-1 / top-3 | not scorable | 32.4% / 47.3% |
| All in-scope, top-1 / ECE | 81.8% / 0.269 (n = 55) | 51.9% / 0.158 (n = 129) |
| Out-of-scope silent confident errors | 8.9% (n = 112) | 7.9% (n = 38) |

SDBench train (vignette): original-scope top-1 35.7% (n = 28; was 34.5%, n = 29), new diagnoses 31.6% (n = 19).
The original-scope drop is 2 cases of 55; leave-one-out over every new diagnosis did not localize it to one
diagnosis (it was 4 cases before the trigger rules were tightened: asthma 2, pneumothorax 1, DKA 1). Performance on
the new diagnoses is low and is the main next target: their LRs are mostly estimates.

### Joint model, multi-label (DiReCT dev, 151 notes linked to their admission's ICD codes, 4,077 note x diagnosis pairs)

Final model: base rates scaled by 0.65 (calibration in the large; see below). Uncalibrated values in brackets.

| | Joint (calibrated) [uncalibrated] | Single label | Prior only |
|---|---|---|---|
| Co-existing (secondary) conditions found, threshold 0.3 | **45.6%** [50.6%] | 8.9% | 2.5% |
| Co-existing conditions found, threshold 0.5 | 29.1% [40.5%] | 5.1% | 1.3% |
| Precision, threshold 0.3 / 0.5 | 35.1% / 55.9% [28.4% / 48.4%] | 63.6% / 76.9% | 70.6% / 100% |
| False-positive rate at 0.3 | 4.0% [6.0%] | 0.7% | 0.1% |
| Flags per note at 0.3 (true conditions per note: 1.14) | 1.60 [2.17] | 0.51 | 0.11 |
| AUROC (all pairs) | 0.842 [0.843] | 0.837 | 0.816 |
| Brier | 0.0333 [0.0363] | 0.0308 | 0.0364 |
| Mean predicted vs observed prevalence | 5.3% vs 4.2% [6.4%] | 1.9% vs 4.2% | 3.3% vs 4.2% |

The joint model finds about 5x more of the coded co-existing conditions than the single-label engine, at lower
precision; ranking quality (AUROC) is preserved. The 0.65 base-rate scale is one parameter fitted on this same dev
split (uncalibrated mean 6.4% vs observed 4.2%), so the calibrated row is mildly optimistic. ICD coding is an imperfect
reference: chronic conditions coded during the stay count as "present".

### Expected-loss policy (SDBench train, deterministic gatekeeper; n = 157, 47 in scope; calibrated joint model)

| Policy | Top-1 [95% CI] | Mean cost | True dx above its treatment threshold | Treatments per case |
|---|---|---|---|---|
| VOI (accuracy gain), lambda 2e-5 | 34.0% [22.2, 48.3] | $1,026 | 51.1% | 3.4 |
| VOI, lambda 1e-4 | 34.0% [22.2, 48.3] | $757 | 51.1% | 3.4 |
| Expected loss, $250 / harm unit | 23.4% [13.6, 37.2] | $1,014 | 51.1% | 3.3 |
| Expected loss, $1,000 / harm unit | 27.7% [16.9, 41.8] | $1,807 | 55.3% | 2.6 |

Honest reading: the expected-loss policy optimizes harm, not top-1 accuracy. At $1,000 per harm unit it narrows the
treatment set (2.6 vs 3.4 conditions per case) while putting the true diagnosis above its threshold at least as often
(+2 cases of 47, within noise), and it spends more ($1,807 vs $1,026) and loses top-1 accuracy (27.7% vs 34.0%).
It is a decision framework to show and discuss, not an accuracy win. (This run had the new-diagnosis test LRs in the
shared test catalog; they now live only in the loss layer, which leaves the VOI rows as in the earlier run: 34.0% at
$1,017 / $750.) Earlier uncalibrated run: docs history, commit 68e26be.

### Figures
`artifacts/figures/comorbidity/`: single_vs_joint.png, edge_strengths.png, multilabel_validation.png
(`scripts/comorbidity_figures.py`). Demo: `streamlit run apps/research_console/priorix_demo.py`.
