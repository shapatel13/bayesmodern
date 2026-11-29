# PRIORI-X: presentation brief

*Hand this file to a slide-making assistant. It contains the story, the novelty, the numbers (with their status),
the demo script and a slide-by-slide outline with figure files. All numbers come from the project's own evaluation
files; do not round them further or add numbers that are not here.*

---

## 1. One-paragraph summary

**PRIORI-X is a Bayesian diagnostic engine that reasons the way a careful clinician does, in the open.** It turns a
case description into probabilities over 27 acute diagnoses **plus an explicit "not in my catalog" probability**.
It recognizes that a patient can have several conditions at once (a COPD flare *and* heart failure *and* demand
ischemia). It chooses the next test by asking which one most reduces the expected harm of what we will do next,
counting the test's price and its own risks. Every number it uses is traceable to a published sensitivity and
specificity or is flagged as an estimate. Its priors come from 155,539 real emergency-department admissions
(MIMIC-IV). It runs deterministically with no language model in the reasoning path, so it is auditable, reproducible
and keeps credentialed patient data off third-party services.

Suggested title: **"Beyond either/or: Bayesian diagnosis that knows what it doesn't know, sees more than one disease,
and counts the cost."** Alternative: **"From diagnosis to decision."**

---

## 2. The problem (why this matters)

1. **Diagnostic AI is usually closed-world.** It must pick one of the diagnoses it knows, so it is confidently wrong
   whenever the truth is something else.
2. **Real patients are not either/or.** In MIMIC-IV, **32% of adults admitted from the ED carry two or more of the
   catalog's acute diagnoses at once** (61% carry at least one). A COPD flare raises the work of breathing, which
   raises myocardial oxygen demand, causes demand ischemia, worsens diastolic function and adds pulmonary edema on
   top of the flare. A single-label classifier has to split one unit of probability between them.
3. **Tests cost money and carry risk, and accuracy is not the goal.** The goal is to treat the right things and
   avoid harm. Large-language-model diagnosticians are strong but opaque and expensive per case, and usually cannot
   show where their numbers come from.

---

## 3. What PRIORI-X does (five capabilities)

1. **Open-world differential.** Probabilities over 27 diagnoses plus "not in catalog", with priors conditioned on
   the presenting complaint, age and sex, learned from 155,539 MIMIC-IV-ED admissions.
2. **Evidence with provenance.** Each finding moves the probability by a likelihood ratio,
   LR+ = sensitivity / (1 - specificity), LR- = (1 - sensitivity) / specificity. Each LR is tagged *sourced* (read in
   the PubMed abstract), *approximate* (published value from a secondary summary) or *estimated* (clinical judgment,
   flagged for review). The app shows the source of every step.
3. **More than one disease at once (comorbidity DAG).** A causal graph links diseases, physiology and findings:
   COPD flare -> work of breathing -> demand ischemia -> congestion -> pulmonary edema; pneumonia -> COPD flare / AF /
   AKI; AF -> heart failure; heart failure -> AKI; and 28 more. Directions come from clinical knowledge; strengths are
   estimated from MIMIC-IV co-coding. Exact inference gives the probability of each condition *and* of each
   combination, and says which condition explains each finding.
4. **Decisions, not just diagnoses (expected loss).** Each condition has a treatment threshold
   (Pauker-Kassirer: treat when P > harm of needless treatment / (that + harm of missing it)), so the output is a
   *set* of treatments. The next test is the one that most lowers expected harm net of its price and its risks
   (radiation, contrast, invasiveness, bleeding); testing stops when no test pays for itself.
5. **Cost-aware sequential diagnosis.** Step through a case: order a test, see the result, watch all probabilities
   update, see the running cost.
6. **A reader that teaches itself, behind a gate.** The only learning part is the note reader's phrase lexicon.
   A proposer (an offline span learner, or Microsoft Agent Lightning's automatic prompt optimization, APO) suggests
   phrases from synthetic training notes; a phrase ships only after a precision screen, a synthetic holdout, and a
   local check on real notes that no language model ever sees. The probabilities and likelihood ratios never train.

---

## 4. What is novel (state as "to our knowledge, the combination is new"; do not claim "first")

- **Open-world calibration as a first-class output**: an explicit "not in catalog" probability with empirical
  priors from a large ED cohort, evaluated on out-of-scope cases (does it stay humble?).
- **A hybrid causal model**: clinician-specified edge directions + data-estimated edge strengths
  (age-adjusted MIMIC-IV co-coding) + a latent physiology layer. It goes beyond naive Bayes (findings count once,
  explaining away is automatic) and beyond black-box multi-label classifiers (every edge has a rationale).
- **Joint multi-condition inference that is exact and fast** (all states enumerated; 1-30 ms per case).
- **Harm-based test selection with treatment sets**, where a dearer or riskier test must avoid more harm to be
  ordered: a decision-theoretic loss, not an accuracy proxy.
- **Provenance on every number**, visible to the clinician.
- **Self-improvement that cannot leak or regress**: the learner and any LLM see only synthetic notes; real notes
  are used only as a local pass/fail gate (aggregates, cells < 30 suppressed). In its first round the gate rejected
  four phrase groups that looked right on synthetic notes but hurt real ones.
- **No LLM in the reasoning path**: deterministic, reproducible, cheap to run, and credentialed data never leaves
  the machine. (LLMs could sit at the edges, e.g. reading free text, without touching the reasoning.)

---

## 5. How it works (one diagram's worth)

```
case text ──> finding extractor (deterministic, negation-aware)
                │
                ├──> single-label engine: P(dx_1..dx_25, "not in catalog")       [open-world multinomial, MIMIC priors]
                │
                └──> joint comorbidity model: P(each condition present), P(combinations)
                       diseases  ─┐                                               [exact noisy-OR Bayesian network]
                       physiology ├─ DAG (clinical directions, MIMIC strengths)
                       findings  ─┘
                                 │
                                 └──> expected-loss layer: treatment set + next test (or stop)
```

Data: MIMIC-IV-ED 2.2 + MIMIC-IV 3.1 (PhysioNet, credentialed; aggregate counts only, cells < 30 suppressed,
benchmark patients excluded from all estimation). Benchmarks: MIMIC-IV-Ext-DiReCT (511 annotated discharge notes)
and MIMIC-IV-Ext-SDBench (sequential diagnosis cases). Development and held-out splits were fixed in advance; the
Dec 2 results were pre-registered and run once from a frozen tag.

---

## 6. Results we can be proud of

### 6a. Pre-registered, held-out (frozen engine, run once; 12-diagnosis catalog)

**Calibration: the probabilities mean what they say** (open world vs closed world, paired):

| | DiReCT test (336 notes) | SDBench published (312 cases) |
|---|---|---|
| All-class Brier score | 1.031 -> **0.373** | 1.244 -> **0.299** |
| Calibration error (ECE) | 0.094 -> **0.007** | 0.128 -> **0.010** |
| Out-of-scope cases answered confidently and wrongly, without a review flag | 21.7% -> **8.0%** | 0.4% -> 0.0% |
| In-scope top-1 accuracy | 60.5% -> **72.6%** (McNemar p = 0.004) | 32.3% -> **47.7%** (p = 0.076) |

**Cost-aware testing** (SDBench published, 65 in-scope cases; CIs wide):

| Strategy | Accuracy | Cost per case |
|---|---|---|
| Opening vignette only | 13.8% | $300 |
| **PRIORI-X value-of-information policy** | **40.0%** | **$651** |
| Cost-blind information gain (same accuracy) | 40.0% | $1,293 |
| Clinicians' recorded workup (all results revealed) | 43.1% | >= $3,296 |

Message: **93% of the engine's information ceiling at about one fifth of the recorded workup's cost.**
Reference only, not head-to-head (different gatekeeper, judge and disease set): published LLM agents reach about
77-80% at about $4,200-5,000 per case.

### 6b. New this week (development data only; held-out sets not touched)

- **Coverage nearly doubled**: catalog 12 -> 27 diagnoses, chosen to fill the largest gaps the coverage analysis
  found (stroke, AKI, cholecystitis, AF, DKA, ...). Share of admitted ED patients whose principal diagnosis is in the
  catalog: **15.4% -> 27.4%**. Scorable DiReCT development cases: 55 -> 129.
- **The comorbidity structure is real and measurable**: 32% of admitted ED patients have >= 2 catalog acute
  conditions. Age-adjusted edge strengths from 155,539 stays: DKA -> AKI 0.39, AF -> heart failure 0.28,
  ACS -> heart failure 0.25, heart failure -> AKI 0.23, COPD flare -> heart failure 0.20.
- **Finding co-existing conditions**: on 151 DiReCT development notes checked against every ICD code of the
  admission, the joint model identifies **45.6% of co-existing conditions vs 8.9% for the single-label engine
  (5x)**, with a 4% false-positive rate; ranking quality (AUROC 0.842 vs 0.837) is preserved.
- **Evidence base**: about 50 likelihood ratios now trace to a published sensitivity/specificity (e.g. Rational
  Clinical Examination reviews for aortic dissection, stroke, cholecystitis; Cochrane reviews for lipase and
  pneumothorax ultrasound), each shown with its citation in the app.

---

### 6c. Self-improvement, with the gate doing its job (development data only)

- **Why the reader**: on DiReCT development notes, cases the engine gets wrong have half the supporting evidence
  extracted of cases it gets right (1.35 vs 2.69 findings that favour the true diagnosis; 62 misses, 67 hits). The
  bottleneck is reading, not the arithmetic.
- **Round 1 (offline proposer)**: 80 candidate phrases from 45 synthetic training notes; 66 pass the rules and the
  precision screen. On 25 unseen synthetic notes, finding recall rises **57% -> 92% with zero false findings**.
- **Real notes decide**: on DiReCT development (local only), all 66 phrases together would have *lowered* top-1
  (51.9% -> 49.6%; original scope 78.2% -> 74.5%). The gate removed the four phrase groups responsible (JVD, crackles,
  dyspnea, venous congestion) on one half and confirmed on the other. The adopted version (lex-v2, 59 phrases) leaves
  top-1 unchanged (51.9%, original scope 78.2%), log loss slightly better (2.926 -> 2.922), confident out-of-catalog
  errors unchanged (7.9%). On shorthand notes it changes the answer (demo: GI bleed 0% -> 88%).
- **Agent Lightning**: integrated as a proposer (Agent Lightning 0.3, APO, WSL2). A free dry run drove the rollouts
  and rewards end to end; one paid rehearsal ran 25 scored rollouts but returned no usable phrases (version lex-v1,
  rejected). It is wired in and gated, not yet a source of gains.
- **Also tried and rejected by the same gate**: ConText-style negation rules (medspaCy's algorithm): top-1 unchanged,
  log loss worse, confident out-of-catalog errors 7.9% -> 10.5%. Kept off.

## 7. Honest limitations (put on one slide; this audience will respect it)

- The new diagnoses run mostly on **estimated** LRs; top-1 accuracy on the newly scorable cases is 32% (vs 78% on the
  original 12 diagnoses, which dropped 2 cases of 55 with the expansion). They are the next target for sourcing.
- The joint model is still somewhat **over-inclusive** (precision 35% at threshold 0.3; it predicts a 5.3% mean
  prevalence vs 4.2% observed after a one-parameter calibration fitted on the same development split).
- The **expected-loss policy is a decision framework, not an accuracy win**: on SDBench development cases it narrows
  the treatment set (2.6 vs 3.4 conditions per case) and treats the true diagnosis at least as often (55% vs 51%), but
  costs more ($1,807 vs $1,026) and has lower top-1 accuracy (28% vs 34%).
- Harm values and many DAG strengths are clinical estimates awaiting review; ICD codes are an imperfect reference.
- Self-improvement so far makes the reader **safer to extend, not more accurate** on real notes: the adopted
  phrases help shorthand notes but do not move DiReCT top-1. The gate reuses the development split (the frozen test
  sets are untouched), so repeated rounds could overfit it.
- Retrospective, single-center data (MIMIC-IV, BIDMC). Research prototype, not a clinical decision tool.

---

## 8. Live demo (about 4 minutes)

Start: `streamlit run apps/research_console/priorix_demo.py` from the repository root (offline, synthetic cases).

1. **"COPD flare, or heart failure? (both)"**. Point at section 1: grey bars (single label) force a choice, with the
   COPD flare at 80% and heart failure squeezed; blue bars (joint model) show COPD flare and heart failure *both*
   likely, plus the inferred physiology (airflow obstruction, work of breathing, congestion). Section 2: both are
   above their treatment thresholds, so treat both. Click **Order** on the recommended test; watch the probabilities
   and the cost update.
2. Open **3. Why -> Causal graph**: the COPD flare -> work of breathing -> demand ischemia -> congestion chain.
   Then **Which condition explains each finding**: crackles are explained by congestion, not pneumonia.
   Then **Where the numbers come from**: citation, sensitivity, specificity for each step.
3. **"Chest pain: dissection must not be anticoagulated"**. Tearing pain and a pulse deficit put aortic dissection
   above its (low) treatment threshold; order troponin (negative, ACS falls), then chest radiograph (widened
   mediastinum). The harm-based policy stops when no test pays for itself.
4. **"GI bleed with demand ischemia"**. A rising troponin is attributed to demand ischemia from anemia and
   hypotension rather than to a coronary plaque: the point is that anticoagulating for "ACS" would be harmful.
5. Move the **value of avoiding one unit of harm** slider: cheaper settings order fewer tests.
6. **"Shorthand note: what the self-taught reader adds"**. Switch **Learned reader** off: the hand-written reader
   sees almost nothing and puts >99% outside the catalog. Switch it on: 'melanotic', 'coffee-ground emesis',
   'hypotensive', 'meloxicam' become findings and upper GI bleed leads at 88%. Scroll to **4. How it learns**: the
   version history, and the four phrase groups the real notes rejected.

---

## 9. Slide outline (13 slides)

| # | Title | Content | Visual |
|---|---|---|---|
| 1 | Beyond either/or | Title, one-line pitch | none |
| 2 | Diagnosis is not either/or | 32% have >= 2 conditions; COPD -> WOB -> ischemia -> edema story | simple chain diagram |
| 3 | Three failures of diagnostic AI | closed world, single label, cost-blind / opaque | three icons |
| 4 | PRIORI-X in one picture | pipeline from section 5 | redraw the diagram |
| 5 | Knowing what it doesn't know | open-world calibration results (6a table 1) | artifacts/figures/reliability_direct_test.png |
| 6 | Every number has a source | waterfall with provenance textures | artifacts/figures/waterfall_demo-chest-pain-older-man.png |
| 7 | Cost-aware testing | 40% at $651 vs >= $3,296 | artifacts/figures/cost_curve_sdbench_published.png |
| 8 | Closing the coverage gap | 12 -> 27 diagnoses; 15.4% -> 27.4% coverage | artifacts/figures/coverage_curve.png |
| 9 | The comorbidity DAG | clinical directions + MIMIC strengths | artifacts/figures/comorbidity/edge_strengths.png |
| 10 | One label, or several? | COPD + edema example; treatment thresholds | artifacts/figures/comorbidity/single_vs_joint.png |
| 11 | Finding co-existing conditions | 45.6% vs 8.9% | artifacts/figures/comorbidity/multilabel_validation.png |
| 12 | It learns, and refuses to learn the wrong thing | reader bottleneck (1.35 vs 2.69); 57% -> 92% synthetic recall; real-note gate rejects JVD/crackles; lex-v2 adopted with no regression; Agent Lightning as proposer | demo section 4 screenshot |
| 13 | Limitations and next steps | section 7; next: source the new LRs, external validation on eICU, clinician review | none |

Speaker-note themes: honesty about uncertainty is a feature; the model shows its work; the clinician decides.

---

## 10. Glossary for the slide writer

- **Likelihood ratio (LR)**: how much a finding multiplies the odds of a disease.
- **Open world / "not in catalog"**: probability reserved for diagnoses the system does not model.
- **Brier score / ECE**: calibration measures; lower is better.
- **DAG**: directed acyclic graph, a causal diagram.
- **Noisy-OR**: each cause independently has a chance of producing an effect.
- **Treatment threshold (Pauker-Kassirer)**: the probability above which treating has lower expected harm than not.
- **Value of information**: how much a test is expected to improve the decision, net of what it costs.
- **MIMIC-IV / DiReCT / SDBench**: de-identified hospital database (Beth Israel Deaconess) and two benchmarks built on it.
