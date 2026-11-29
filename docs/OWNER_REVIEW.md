# Owner review log

One line per clinical judgment call, changed test assertion, mapping rule, or unverified value.
Format: **[status]** item (file:line) - what to check. Status: OPEN until the owner signs off.

## Data-handling disclosure (2026-11-24)
- **[OPEN]** Before the Dec 2 plan's section 0 rules, this session printed some derived values from credentialed files to the LLM chat: the distinct SDBench `final_diagnosis` strings (to review mapping rules), SDBench test names with counts as low as 4, DiReCT category/diagnosis folder names with counts < 30, MIMIC-IV-ED chief-complaint strings with n >= 100, and the first lines of the local DiReCT/SDBench README files. No note text, vignettes, ages or identifiers. From now on only aggregate output with n >= 30 is read.

## Clinical judgment calls
- **[OPEN]** AMS counts toward neuro-infectious context only with fever or a neuro-specific finding (src/core/next_best_test.py:63).
- **[OPEN]** Blood-culture boost in renal context needs an infection signal, not instability alone (src/core/next_best_test.py:119).
- **[OPEN]** Can't-miss cost exemption: urgency >= 0.9, 0.18 <= p < 0.9, high-burden tests only (src/core/next_best_test.py:264).
- **[OPEN]** Mechanism-coupling floor changed so it never raises a prior (src/core/mechanism_coupling.py:59).
- **[OPEN]** Complaint taxonomy, 25 categories (src/evidence/complaints.py:19).
- **[OPEN]** ICD -> slug mapping for priors; K92.2 (unspecified GI hemorrhage) mapped to "other"; sepsis resolved to source infection (scripts/build_ed_priors.py:49).
- **[OPEN]** SDBench diagnosis mapping and ambiguous/out-of-scope rules (src/datasets/adapters/sdbench.py:29).
- **[OPEN]** DiReCT category -> slug mapping (src/datasets/adapters/direct.py:24).
- **[OPEN]** HPI workup-sentence filter in the gatekeeper (src/eval/sdbench_gatekeeper.py:37).
- **[OPEN]** PRIORI-X test -> CPT mapping; CSF autoimmune panel priced as 8 x 86255; bedside echo and PLR/LVOT VTI priced as limited TTE (src/evidence/pricing.py:28).

## Changed test assertions
- **[OPEN]** tests/unit/test_extraction_runtime.py:144 - completed-test slug `lp` -> `lumbar_puncture`.
- **[OPEN]** tests/unit/test_mechanism_dag.py:54 - "bedside_echo in top 3" replaced with "PT/INR, type & screen or EGD in top 3" plus "no neuro-infectious test in top 5".

## Unverified values
- **[RESOLVED 2026-11-24]** PIOPED II CTPA row verified against PMID 16738268 (CTA alone: sensitivity 83%, specificity 96%; not CTA-CTV). Now tagged `sourced:pmid:16738268`.
- **[OPEN]** Finding families (10) used for T1/T2 double-counting analysis and damping (src/evidence/finding_families.py:16). Three families were added beyond the plan's seven: myocardial_ischemia, venous_thromboembolism, renal_metabolic.
- **[OPEN]** Can't-miss rule-out band: for urgency >= 0.9 diagnoses with 1% <= p < 18%, the most sensitive test (largest 1/LR-) is cost-exempt and "worth it now" (src/core/next_best_test.py:308). The 1% threshold is `estimated`, anchor verified: average CTPA testing threshold 1.4% (Lessler et al., Ann Emerg Med 2010, PMID 20061065). The 1% value for can't-miss diagnoses in general is still `estimated`.
- **[OPEN]** Open-world triage: emergent if unstable or critical values; urgent if can't-miss probability >= 10%; expedited if >= 1% (src/core/triage.py:49). Thresholds are `estimated`.
- **[OPEN]** Two-complaint prior mixture: the prior is an equal mixture of the first two presenting complaints' cells (src/evidence/empirical_priors.py:60). Melena phrasings ("dark/black/maroon/tarry stools") added to the gi_bleed complaint.
- **[OPEN]** Open-world mode retires the heuristic multipliers (T1/T2 evidence) (src/utils/config.py:70).
- **[OPEN]** Clinical concern: under honest priors, several `estimated` LRs are too weak to move rare can't-miss diagnoses. Most notable is temporal_lobe_mri_pattern (LR+ 2.2-2.6 for HSV / non-HSV encephalitis), where the HSV gold case now ranks autoimmune encephalitis at ~1%. These need sourced values; none were raised without a source.

## Changed test assertions (T3 open-world default)
- **[OPEN]** tests/unit/test_hsv_encephalitis_regression.py:61 - "CSF autoimmune panel first" became "encephalitis in top 3, no cardiopulmonary test first" (the exact golden is in tests/legacy_closed_world).
- **[OPEN]** tests/unit/test_open_world_reasoning.py:65 - "meningitis ranked first" became "meningitis in top 2, LP first and worth it now, triage at least expedited".
- **[OPEN]** tests/unit/test_open_world_reasoning.py:153 - the confident-curated case changed from the PE triad to a classic ACS presentation.

## Engineering findings
- **[OPEN]** From the repo root, `.env` enables live OpenAI calls. Tests that built default Settings were calling OpenAI with their synthetic vignettes. tests/conftest.py now blocks .env and live-LLM variables for all tests. No credentialed data was affected: every evaluation and prior-building path forces the live LLM off. Never run the app on MIMIC text with this .env.

## Price matching (T4)
- **[OPEN]** src/evidence/data/test_prices_kpwa.json: all 21 tests priced by hand-assigned CPT, then exact CPT lookup. Ambiguous choices: lumbar_puncture uses 62270 (median of 4 rows including an "ER FEE" variant) plus CSF cell count, protein and glucose; csf_autoimmune_panel = 8 x 86255 (panel size assumed); bedside_echo and plr_lvot_vti priced as limited TTE (93308); type_screen = 86900 + 86901 + 86850; cxr = 2-view (71046).
- **[OPEN]** Actual-workup pricing: keyword -> CPT rules (src/evidence/pricing.py ACTUAL_TEST_PATTERNS) price 66.9% of SDBench test instances; 30.2% stay unpriced (rare names, reviewable locally), 2.9% are non-billable. Actual-workup cost is reported as a lower bound.

## Synthetic demo cases (T14)
- **[OPEN]** apps/research_console/demo_cases/*.json: three synthetic cases written from clinical knowledge (no patient record). Please review the wording and results.
- **[OPEN]** Engine gap shown by demo (b): for hypotensive dyspnea the engine reaches HF ~95% from the history & exam alone and orders BNP/CXR before bedside ultrasound. Standard practice in undifferentiated shock is ultrasound first. Candidate fix after Dec 2: prioritize the shock mechanism clarifier (bedside echo) when hypotension is present.

## Result-parser LRs (T6)
- Sourced (read from abstracts via NCBI E-utilities on 2026-11-24): D-dimer below/above the age-adjusted cutoff for PE, LR 0.13 / 1.8 (range 1.5-2.5) (PMIDs 15096330, 24643601); BNP < 100 for HF, LR 0.11 (PMID 16234501); CXR pulmonary venous congestion for HF, LR+ 12.0 (PMID 16234501); no cardiomegaly on CXR, LR 0.33 (PMID 16234501).
- **[OPEN]** Estimated, needs sources: BNP >= 100 LR+ 3.2; NT-proBNP < 300 LR 0.11 (assumed equivalent to BNP < 100) and >= 300 LR+ 3.2 (src/evidence/result_lrs.py). MIMIC reports NT-proBNP, so the NT-proBNP rows are the ones actually used on SDBench.
- **[OPEN]** Not added for lack of a verified source: troponin strata (binary troponin_positive kept), lactate, creatinine and WBC strata, procalcitonin, B-lines, IVC plethora, pulmonary edema on CXR.
- **[OPEN]** PT/INR is masked ("___") by MIMIC de-identification in discharge summaries, so it never results in SDBench sequential runs.
- **[OPEN]** MAI-DxO budgeted marker (73.2% at $2,634) from the plan not found on the PhysioNet SDBench page; omitted until a source is verified.
- **[OPEN]** Must-not-miss harm weights (src/evidence/data/harm_weights.json), seeded from the existing urgency weights.
- **[OPEN]** Extractor: added "radiating/radiates to the/his/her left/right arm/jaw/shoulder" phrases; "radiating to the left arm" was previously missed (src/llm/extraction.py).

## LRs computed from published sensitivity / specificity (2026-11-26, after the freeze; evidence update)
Full table and caveats: docs/LR_SOURCES.md. Code: src/evidence/lr_sources.py (overlay on LR_CATALOG and TEST_CATALOG).
- **[OPEN]** 18 source entries from 9 verified abstracts. Sourced finding rows went from 6 to 22 of 102. Test-level LRs are now sourced for ECG (ACS), NT-proBNP (HF), bedside echo (PE), CT angiogram (PE) and D-dimer (PE).
- **[OPEN]** Largest correction: **neck stiffness for bacterial meningitis went from 3.6 (unsourced estimate) to 0.94** (Thomas 2002, PMID 12060874; reference standard was CSF pleocytosis, not bacterial meningitis specifically). The meningitis demo still orders LP first. Please confirm you accept this source for the bacterial-meningitis row.
- **[OPEN]** NT-proBNP now has three age-aware strata (<= 300; 300 to 450/900/1,800 by age; above), LRs 0.045 / 0.335 / 4.77, derived from two dichotomies in one 2026 meta-analysis (PMID 42888496). This replaces the estimated two-stratum rows. The middle stratum is approximate (see LR_SOURCES.md).
- **[OPEN]** Half-sourced rows: where an abstract reports only LR+ or only LR-, the other side keeps its earlier value, tagged `estimated:` (reduced_ef LR-, crackles LR+, melena LR-). New rows with an unreported LR- use 1.0 (no update when the finding is absent).
- **[OPEN]** New findings: pleuritic chest pain against ACS (0.25), CXR pulmonary edema (4.8) and lung-ultrasound B-lines (7.4 / 0.16) for HF, and BUN:creatinine > 30 for upper GI bleed (7.5), which comes from the extractor (BUN and creatinine in the same note) and from the SDBench BMP.
- **[OPEN]** Free-text "B-lines" still maps to `crackles`. Mapping it to the new sourced key multiplied two correlated signs as if independent and moved a mixed HF + GI-bleed test case from HF 0.70 to 0.95. The new key applies only to echo/ultrasound results parsed in sequential mode. Correlated-finding handling (family damping is implemented but off) is the real fix.
- **[OPEN]** Population mismatch: the urinary LRs come from uncomplicated UTI in women, applied to pyelonephritis/urosepsis; the pain-radiation LR is for radiation to both arms, but the extractor fires on either arm or the jaw.
- **[OPEN]** Still without verified sens/spec: 44 estimated and 36 seed-only finding rows. Priorities: temporal-lobe MRI pattern (HSV), troponin strata, lactate, procalcitonin.
- **[OPEN]** Changed test assertions: tests/unit/test_registry_integration.py now expects the sourced D-dimer LR+ 1.8 (was 2.2); tests/unit/test_result_parser.py covers the three NT-proBNP strata.

## LR sourcing round 2: approximate values (2026-11-27, owner request)
- **[OPEN]** New provenance tier `approximate:<url>`: values from secondary summaries (original paper not read). 20 more entries: 8 sourced from abstracts, 12 approximate. Findings with a published value: 22 -> 38 of 102 (29 sourced, 9 approximate). Details and pages: docs/LR_SOURCES.md.
- **[OPEN]** Troponin: conventional assay sens 0.72 / spec 0.95 (PMID 25295240) gives LR+ 14.4, up from 4.5. Troponin now ties the ECG as first test in chest pain. Changed assertions: tests/unit/test_open_world_reasoning.py and tests/legacy_closed_world/test_legacy_open_world_reasoning.py now accept ECG and troponin in either order. Decide whether to add an "ECG first in chest pain" protocol rule.
- **[OPEN]** HSV temporal-lobe MRI pattern: approximate LR+ 16 (spec 100% in one small cohort, capped at 0.95). Please review; the non-HSV temporal encephalitis row (2.2) is still estimated.
- **[OPEN]** Meningitis fever value was dropped (specificity not seen on any page; it also removed LP-first for fever + neck stiffness + photophobia).
- **[OPEN]** Legacy closed-world bleed test widened from top 4 to top 5 (urinalysis now edges past type and screen in legacy mode only; the default mode is unchanged).
- **[OPEN]** Bug found and fixed before commit: the negative HSV PCR finding briefly received the test's LR+ instead of its LR-.

## 2026-11-28: catalog expansion, comorbidity DAG, expected loss (all OPEN)

- **[OPEN]** 15 new diagnoses (docs/CATALOG_EXPANSION.md). 108 of their LR rows are clinical estimates (`estimate:catalog_expansion_v1`); 11 sourced (Klompas 2002 dissection, Goldstein 2005 stroke, Brigo 2012 tongue bite, Trowbridge 2003 cholecystitis, Straus 2002 COPD), 2 approximate (Cochrane lipase, Cochrane pneumothorax ultrasound). Please review the estimated rows, especially AF (LR+ 6 because the extractor cannot tell AF history from the presenting rhythm) and the GERD/peptic-ulcer rows.
- **[OPEN]** Trigger rules: a new diagnosis enters a case only with a disease-specific trigger. Asthma needs wheeze or prolonged expiration (history alone pulled HF/pneumonia cases on dev); pneumothorax needs imaging; DKA needs ketones or Kussmaul breathing; dissection opens on tearing pain, pulse deficit, abnormal mediastinum, CT flap or sudden onset.
- **[OPEN]** Demand ischemia and AKI are complication-only: reported by the joint model, never the single label. ICD I21.A1 / I24.8 (type 2 MI) now maps to demand ischemia instead of ACS in the priors.
- **[OPEN]** DiReCT mapping: Gastritis and Peptic Ulcer Disease -> peptic_ulcer_gastritis; "COPD Asthma" -> COPD flare; Epilepsy (incl. non-epileptic seizure) -> seizure. Diabetes, Hypertension, Cardiomyopathy stay out of scope.
- **[OPEN]** DAG edge directions (src/evidence/comorbidity_dag.py), in particular AF -> HF kept and HF -> AF dropped for acyclicity; COPD flare -> HF as a direct edge in addition to the WOB -> demand ischemia -> congestion path.
- **[OPEN]** Mechanism strengths and mechanism -> finding activations are estimates (`estimate:comorbidity_dag_v1`).
- **[OPEN]** Multi-label base rates count acute/unspecified HF codes anywhere (chronic stable HF codes excluded) and GERD/peptic ulcer only as principal; AF codes cannot separate chronic from acute AF, so P(AF) means "AF present", not "AF needing acute treatment".
- **[OPEN]** Decision losses (src/evidence/data/decision_losses.json): harm of missing vs needlessly treating each diagnosis, the treatment thresholds they imply, the test-harm weights, and the exchange rate of $1,000 per harm unit.

## 2026-11-29: learned reader (lexicon ratchet), ConText rules (all OPEN)

- **Adopted lex-v2** (`src/evidence/data/learned_lexicon.json`, 59 phrases, all synthetic-derived). The gate ran
  backward elimination on DiReCT dev half A and confirmed on half B. Please review the phrases, especially `dm`,
  `insulin` (diabetes history) and `hypotensive` (hemodynamic instability). Turn off with `PRIORI_LEARNED_LEXICON=off`.
- **Data rules**: real notes are read only by the local gate, which reports rates over the whole half (n >= 30).
  Adopted phrases are synthetic spans, but *which* of them survive depends on the dev notes. Please confirm that
  this selection is acceptable under the DUA.
- **Agent Lightning APO proposer: removed.** Two paid stage-only runs (25 scored rollouts each) produced 0 accepted
  phrases (lex-v1, lex-v3 rejected): the offline learner had already used up the synthetic training notes, and APO's
  one edit per round rewrote the format. `learning/lightning_lexicon.py` was deleted; `ratchet.run(proposals=...)`
  still accepts phrases from any source behind the same gates. The other Lightning work in `src/agent/` is unchanged.
- **ConText rules** (`PRIORI_CONTEXT_RULES`, off): failed the gate (log loss 2.926 -> 2.951; confident
  out-of-catalog errors 7.9% -> 10.5%).
- **Conformal prediction sets**: not adopted. The gold diagnosis gets ~0 probability in ~22% of dev half A cases,
  so 80-90% coverage needs the whole candidate list (~6.5 labels).
- **Prompt registry**: the active LLM extraction prompt is `apo-prompt_420241b212f6`, whose template is the test
  fixture text "Mirrored candidate". Unit tests appear to have written to the runtime registry. It only matters
  when live LLM extraction is on; please restore a real prompt before using that path.
