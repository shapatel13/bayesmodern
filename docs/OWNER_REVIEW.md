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
- **[OPEN]** PIOPED II CTPA LR+ 20.8 / LR- 0.18 (sensitivity 83%, specificity 96%, CTA alone) entered from memory (src/evidence/lr_catalog.py:65). Verify (T6).
- **[OPEN]** Finding families (10) used for T1/T2 double-counting analysis and damping (src/evidence/finding_families.py:16). Three families were added beyond the plan's seven: myocardial_ischemia, venous_thromboembolism, renal_metabolic.
