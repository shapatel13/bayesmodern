"""Sourced likelihood ratios computed from published sensitivity / specificity (verified 2026-11-26).

Each entry stores what the cited abstract actually reports (read via NCBI E-utilities) and computes the LRs here:

    LR+ = sensitivity / (1 - specificity)          LR- = (1 - sensitivity) / specificity

Methods:
- ``sens_spec``: both reported; both LRs computed.
- ``reported_lr``: the abstract reports the LR directly (itself computed by the authors from sens/spec).
- ``lr_and_spec``: LR+ and specificity reported; sensitivity = LR+ x (1 - spec), then LR- computed.
- ``lr_and_sens``: LR+ and sensitivity reported; specificity = 1 - sens / LR+, then LR- computed.
- ``lrneg_and_sens``: LR- and sensitivity reported; specificity = (1 - sens) / LR-, then LR+ computed.
- ``strata``: P(stratum | disease) and P(stratum | no disease) derived from two reported dichotomies.

A side the source doesn't report keeps the previous catalog value, tagged ``estimated:``.

Two tiers. ``sourced``: the numbers were read in the cited abstract (NCBI E-utilities). ``approximate``
(2026-11-27, owner request: approximate values are acceptable): numbers from secondary summaries, review pages
or web-search summaries of the named study; the page is recorded in ``url``, and the original paper was not read.
Approximate rows carry ``approximate:<url>`` provenance and are shown as such in the app. Applied as an overlay on
LR_CATALOG and on test-level LRs in TEST_CATALOG. Every value here is listed in docs/LR_SOURCES.md.

Caveat that applies throughout: catalog LRs are disease-versus-rest, while most studies compare the disease with the
other diagnoses in a *selected* population (e.g. ED dyspnea, suspected meningitis, GI bleeding). The engine's priors
are conditioned on the presenting complaint, which keeps the populations roughly aligned, but spectrum differences
remain.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SourcedLR:
    diagnosis: str
    finding_key: str               # catalog finding key, or "test:<slug>" for a test-level LR
    method: str
    pmid: str
    citation: str
    population: str
    sensitivity: float | None = None
    specificity: float | None = None
    reported_lr_pos: float | None = None
    reported_lr_neg: float | None = None
    lr_pos_ci: tuple[float, float] | None = None
    lr_neg_ci: tuple[float, float] | None = None
    label: str | None = None       # for new findings
    caveat: str = ""
    new_row: bool = False
    tier: str = "sourced"          # "sourced" (read in the abstract) or "approximate" (secondary summary / web)
    url: str = ""                  # where an approximate value was read

    def ref(self) -> str:
        if self.tier == "sourced":
            return f"sourced:pmid:{self.pmid}"
        return f"approximate:{self.url or 'pmid:' + self.pmid}"

    def where(self) -> str:
        parts = [f"PMID {self.pmid}"] if self.pmid else []
        if self.url:
            parts.append(self.url)
        return ", ".join(parts)

    def lrs(self) -> tuple[float | None, float | None]:
        sens, spec = self.sensitivity, self.specificity
        if self.method == "sens_spec":
            return sens / (1 - spec), (1 - sens) / spec
        if self.method == "reported_lr":
            return self.reported_lr_pos, self.reported_lr_neg
        if self.method == "lr_and_spec":
            sens = self.reported_lr_pos * (1 - spec)
            return self.reported_lr_pos, (1 - sens) / spec
        if self.method == "lr_and_sens":
            spec = 1 - sens / self.reported_lr_pos
            return self.reported_lr_pos, (1 - sens) / spec
        if self.method == "lrneg_and_sens":
            spec = (1 - sens) / self.reported_lr_neg
            return sens / (1 - spec), self.reported_lr_neg
        raise ValueError(self.method)


FANAROFF = "Fanaroff AC et al. Does this patient with chest pain have ACS? JAMA 2015;314:1955-65 (Rational Clinical Examination)"
SWAP = "Swap CJ, Nagurney JT. Value and limitations of chest pain history. JAMA 2005;294:2623-9"
MARTINDALE = "Martindale JL et al. Diagnosing acute heart failure in the ED: systematic review and meta-analysis. Acad Emerg Med 2016;23:223-42"
WANG = "Wang CS et al. Does this dyspneic patient in the ED have congestive heart failure? JAMA 2005;294:1944-56"
EJHF = "Diagnostic accuracy of NT-proBNP thresholds in dyspneic ED patients (meta-analysis, 31 studies, 26,948 patients). Eur J Heart Fail 2026"
FIELDS = "Fields JM et al. Transthoracic echocardiography for diagnosing PE: systematic review and meta-analysis. J Am Soc Echocardiogr 2017;30:714-23"
THOMAS = "Thomas KE et al. Diagnostic accuracy of Kernig's sign, Brudzinski's sign, and nuchal rigidity in adults with suspected meningitis. Clin Infect Dis 2002;35:46-52"
SRYGLEY = "Srygley FD et al. Does this patient have a severe upper GI bleed? JAMA 2012;307:1072-9 (Rational Clinical Examination)"
BENT = "Bent S et al. Does this woman have an acute uncomplicated UTI? JAMA 2002;287:2701-10 (Rational Clinical Examination)"
PIOPED = "Stein PD et al. Multidetector CT for acute PE (PIOPED II). NEJM 2006;354:2317-27"
STEIN_DD = "Stein PD et al. D-dimer for the exclusion of acute VTE and PE: systematic review. Ann Intern Med 2004;140:589-602"

SOURCED_LRS: tuple[SourcedLR, ...] = (
    # --- ACS -------------------------------------------------------------------------------------------------
    SourcedLR("acs", "pain_radiation", "lr_and_spec", "26547467", FANAROFF, "ED patients with suspected ACS",
              specificity=0.96, reported_lr_pos=2.6, lr_pos_ci=(1.8, 3.7),
              caveat="Source definition is radiation to BOTH arms; the extractor fires on radiation to either arm or the "
                     "jaw, so LR+ may be overstated for one-sided radiation."),
    SourcedLR("acs", "ecg_ischemia", "lr_and_spec", "26547467", FANAROFF, "ED patients with suspected ACS",
              specificity=0.91, reported_lr_pos=3.6, lr_pos_ci=(1.6, 5.7), caveat="'Any evidence of ischemia' on ECG."),
    SourcedLR("acs", "test:ecg", "lr_and_spec", "26547467", FANAROFF, "ED patients with suspected ACS",
              specificity=0.91, reported_lr_pos=3.6, lr_pos_ci=(1.6, 5.7)),
    SourcedLR("acs", "pleuritic_chest_pain", "reported_lr", "16304077", SWAP, "patients with suspected ACS",
              reported_lr_pos=0.25, reported_lr_neg=1.0, lr_pos_ci=(0.2, 0.3), label="Pleuritic chest pain",
              caveat="Abstract reports LRs 0.2-0.3 for stabbing, pleuritic, positional or reproducible pain; midpoint "
                     "used; LR- not reported (set to 1).", new_row=True),
    # --- heart failure ---------------------------------------------------------------------------------------
    SourcedLR("heart_failure", "reduced_ef", "reported_lr", "26910112", MARTINDALE, "ED dyspnea",
              reported_lr_pos=4.1, lr_pos_ci=(2.4, 7.2), caveat="Bedside echocardiography; LR- not in abstract."),
    SourcedLR("heart_failure", "crackles", "reported_lr", "16234501", WANG, "ED dyspnea",
              reported_lr_neg=0.51, lr_neg_ci=(0.37, 0.70), caveat="Absence of rales; LR+ not in abstract."),
    SourcedLR("heart_failure", "cxr_pulmonary_edema", "reported_lr", "26910112", MARTINDALE, "ED dyspnea",
              reported_lr_pos=4.8, reported_lr_neg=1.0, lr_pos_ci=(3.6, 6.4), label="Chest radiograph: pulmonary edema",
              caveat="LR- not in abstract (set to 1).", new_row=True),
    SourcedLR("heart_failure", "lus_b_lines", "reported_lr", "26910112", MARTINDALE, "ED dyspnea",
              reported_lr_pos=7.4, reported_lr_neg=0.16, lr_pos_ci=(4.2, 12.8), lr_neg_ci=(0.05, 0.51),
              label="Lung ultrasound: B-line pattern", new_row=True),
    SourcedLR("heart_failure", "test:bnp", "sens_spec", "42888496", EJHF, "ED dyspnea (NT-proBNP)",
              sensitivity=0.859, specificity=0.820,
              caveat="Age-dependent NT-proBNP thresholds (450 / 900 / 1,800 ng/L for <50 / 50-75 / >=75 years); MIMIC "
                     "reports NT-proBNP."),
    # --- PE ----------------------------------------------------------------------------------------------------
    SourcedLR("pe", "rv_strain", "sens_spec", "28495379", FIELDS, "suspected PE",
              sensitivity=0.53, specificity=0.83, lr_pos_ci=(0.45 / 0.26, 0.61 / 0.10), lr_neg_ci=(0.39 / 0.90, 0.55 / 0.74),
              caveat="'Right heart strain' on transthoracic echo; CI bounds computed from the sens/spec CI bounds."),
    SourcedLR("pe", "test:bedside_echo", "sens_spec", "28495379", FIELDS, "suspected PE",
              sensitivity=0.53, specificity=0.83),
    SourcedLR("pe", "test:cta_pe", "sens_spec", "16738268", PIOPED, "suspected PE", sensitivity=0.83, specificity=0.96,
              caveat="CTA alone (not CTA-CTV)."),
    SourcedLR("pe", "test:d_dimer", "reported_lr", "15096330", STEIN_DD, "suspected PE",
              reported_lr_pos=1.8, reported_lr_neg=0.13, lr_pos_ci=(1.5, 2.5), lr_neg_ci=(0.03, 0.58),
              caveat="ELISA / quantitative rapid ELISA; abstract gives LR+ 'in the general range of 1.5 to 2.5'."),
    # --- bacterial meningitis -------------------------------------------------------------------------------------
    SourcedLR("bacterial_meningitis", "neck_stiffness", "lr_and_sens", "12060874", THOMAS,
              "297 adults with suspected meningitis", sensitivity=0.30, reported_lr_pos=0.94,
              caveat="Nuchal rigidity did not discriminate (LR+ 0.94). Reference standard: CSF pleocytosis (any "
                     "meningitis), not bacterial meningitis specifically."),
    # --- upper GI bleed -------------------------------------------------------------------------------------------
    SourcedLR("upper_gi_bleed", "melena", "reported_lr", "22416103", SRYGLEY, "patients with GI bleeding (upper vs lower)",
              reported_lr_pos=5.5, lr_pos_ci=(5.1, 5.9), caveat="Patient-reported melena, LR range 5.1-5.9; LR- not in abstract."),
    SourcedLR("upper_gi_bleed", "bun_creatinine_ratio_gt_30", "reported_lr", "22416103", SRYGLEY,
              "patients with GI bleeding (upper vs lower)", reported_lr_pos=7.5, reported_lr_neg=1.0, lr_pos_ci=(2.8, 12.0),
              label="BUN:creatinine ratio > 30", caveat="LR- not in abstract (set to 1).", new_row=True),
    # --- urinary infection ------------------------------------------------------------------------------------------
    SourcedLR("pyelonephritis_urosepsis", "dysuria", "reported_lr", "12020306", BENT,
              "women with symptoms of acute uncomplicated UTI", reported_lr_pos=1.5, reported_lr_neg=0.5,
              lr_pos_ci=(1.2, 2.0), lr_neg_ci=(0.3, 0.7), caveat="Population is uncomplicated UTI in women, not urosepsis."),
    SourcedLR("pyelonephritis_urosepsis", "flank_pain", "reported_lr", "12020306", BENT,
              "women with symptoms of acute uncomplicated UTI", reported_lr_pos=1.6, reported_lr_neg=0.8,
              lr_pos_ci=(1.2, 2.1), lr_neg_ci=(0.7, 0.9), caveat="Back pain used as the proxy for flank pain (CVA tenderness LR+ 1.7)."),
)

WEST = "West J, Goodacre S, Sampson F. Clinical features in the diagnosis of acute PE: systematic review. QJM 2007;100:763-9"
ALSALEH = "Al-Saleh A et al. High-sensitivity vs conventional troponin for acute MI: systematic review. CMAJ Open 2014;2:E199-207"
MEISTER = "Meister L et al. History, examination and laboratory testing for adult female UTI. Acad Emerg Med 2013;20:631-45"
FANAROFF_WEB = FANAROFF + " - value from secondary summaries, not read in the abstract"

SOURCED_LRS = SOURCED_LRS + (
    # --- sourced: read in the abstract ---------------------------------------------------------------------------
    SourcedLR("pe", "hemodynamic_instability", "reported_lr", "18089542", WEST, "suspected PE", reported_lr_pos=4.07,
              caveat="Pooled LR for shock; LR- not in abstract."),
    SourcedLR("pe", "hemoptysis", "reported_lr", "18089542", WEST, "suspected PE", reported_lr_pos=1.62,
              caveat="LR- not in abstract."),
    SourcedLR("pe", "unilateral_calf_symptoms", "reported_lr", "18089542", WEST, "suspected PE", reported_lr_pos=2.11,
              caveat="Pooled LR for leg swelling (leg pain 1.60); LR- not in abstract."),
    SourcedLR("pe", "dyspnea", "reported_lr", "18089542", WEST, "suspected PE", reported_lr_neg=0.521,
              caveat="Absence of any dyspnoea; LR+ not in abstract."),
    SourcedLR("acs", "troponin_positive", "sens_spec", "25295240", ALSALEH, "ED suspected acute MI",
              sensitivity=0.72, specificity=0.95,
              caveat="Conventional troponin at presentation (MIMIC reports conventional troponin T). Reference is acute MI; "
                     "troponin also rises in HF, PE and sepsis, so specificity against an admitted population is lower."),
    SourcedLR("acs", "test:hs_troponin", "sens_spec", "25295240", ALSALEH, "ED suspected acute MI",
              sensitivity=0.72, specificity=0.95, caveat="Conventional assay values; see troponin_positive."),
    SourcedLR("pyelonephritis_urosepsis", "nitrite_positive", "reported_lr", "23859578", MEISTER,
              "ED women with suspected UTI", reported_lr_pos=7.5,
              caveat="Lower bound of the reported 7.5-24.5; population is UTI, not urosepsis; LR- not in abstract."),
    SourcedLR("pyelonephritis_urosepsis", "pyuria", "reported_lr", "23859578", MEISTER, "ED women with suspected UTI",
              reported_lr_neg=0.2, caveat="Negative leukocyte esterase LR- 0.2; LR+ not in abstract for any pyuria."),
    # --- approximate: secondary summaries (original paper not read) -----------------------------------------------
    SourcedLR("acs", "pressure_chest_pain", "reported_lr", "26547467", FANAROFF_WEB, "ED suspected ACS",
              reported_lr_pos=1.9, reported_lr_neg=0.52, lr_pos_ci=(0.94, 2.9), tier="approximate",
              url="https://umem.org/educational_pearls/1770/", caveat="'Typical chest pain'."),
    SourcedLR("acs", "diaphoresis", "reported_lr", "26547467", FANAROFF_WEB, "ED suspected ACS", reported_lr_pos=1.4,
              tier="approximate", url="https://www.aafp.org/afp/2018/0801/od2",
              caveat="Summaries give LR+ 1.3-1.4 (AAFP: < 2, not useful); Body 2010 found observed sweating aOR 5.2."),
    SourcedLR("acs", "hemodynamic_instability", "reported_lr", "26547467", FANAROFF_WEB, "ED suspected ACS",
              reported_lr_pos=3.9, lr_pos_ci=(0.98, 15.0), tier="approximate", url="https://umem.org/educational_pearls/1770/",
              caveat="Systolic BP < 100 mm Hg; very wide CI."),
    SourcedLR("pneumonia", "fever", "reported_lr", "9356004", "Metlay JP et al. JAMA 1997;278:1440-5 (via UW evidence tables)",
              "patients with suspected pneumonia", reported_lr_pos=1.2, reported_lr_neg=0.66, tier="approximate",
              url="https://depts.washington.edu/physdx/pulmonary/evid1.html", caveat="Temperature > 37.8 C."),
    SourcedLR("pneumonia", "crackles", "reported_lr", "", "Shellenberger RA et al. Diagnostic value of the physical "
              "examination in patients with dyspnea. Cleve Clin J Med 2017;84:943-50 (pooled, 4 studies); LR- from Metlay "
              "range 0.62-0.87", "patients with suspected pneumonia", reported_lr_pos=3.2, reported_lr_neg=0.75,
              tier="approximate", url="https://www.ccjm.org/content/84/12/943"),
    SourcedLR("pneumonia", "lung_opacity", "sens_spec", "", "Self WH et al. CXR vs CT for pneumonia in the ED (PMC3556231)",
              "ED adults imaged with CXR and CT", sensitivity=0.435, specificity=0.93, tier="approximate",
              url="https://pmc.ncbi.nlm.nih.gov/articles/PMC3556231",
              caveat="Reference standard is CT; other studies report CXR sensitivity 38-76%."),
    SourcedLR("pneumonia", "test:cxr", "sens_spec", "", "Self WH et al. CXR vs CT for pneumonia in the ED (PMC3556231)",
              "ED adults imaged with CXR and CT", sensitivity=0.435, specificity=0.93, tier="approximate",
              url="https://pmc.ncbi.nlm.nih.gov/articles/PMC3556231"),
    SourcedLR("heart_failure", "elevated_jvp", "reported_lr", "16234501", WANG + " (table value via secondary summary)",
              "ED dyspnea", reported_lr_pos=3.9, tier="approximate", url="https://goodybedside.georgetown.domains/?p=17",
              caveat="Secondary summaries range 3.9-9.7 (CCJM 2017: 9.7 at 8 cm, for raised filling pressure); the most "
                     "conservative ED-dyspnea value used; LR- kept."),
    SourcedLR("pyelonephritis_urosepsis", "test:urinalysis", "sens_spec", "", "Ramakrishnan K, Scheid DC. Diagnosis and "
              "management of acute pyelonephritis in adults. Am Fam Physician 2005;71:933-42",
              "UTI (leukocyte esterase or nitrite positive)", sensitivity=0.75, specificity=0.82, tier="approximate",
              url="https://www.aafp.org/pubs/afp/issues/2005/0301/p933.html",
              caveat="Reported range sens 75-84%, spec 82-98%; lower bounds used; for UTI, not pyelonephritis specifically."),
    SourcedLR("hsv_encephalitis", "hsv_pcr_negative_timed", "reported_lr", "", "CSF HSV PCR sensitivity 96%, specificity "
              "99% (LITFL summary)", "suspected HSV encephalitis", reported_lr_pos=round(0.04 / 0.99, 4), tier="approximate",
              url="https://litfl.com/?p=191753",
              caveat="The finding is a NEGATIVE PCR, so its LR when present is the test's LR- = (1 - 0.96) / 0.99 = 0.04."),
    SourcedLR("hsv_encephalitis", "test:repeat_hsv_pcr_csf", "reported_lr", "", "CSF HSV PCR sensitivity 96%, specificity "
              "99% (LITFL summary)", "suspected HSV encephalitis", reported_lr_pos=96.0, tier="approximate",
              url="https://litfl.com/?p=191753",
              caveat="LR+ = 0.96 / 0.01. LR- of a repeat test kept at 0.25 (dependence on the first negative)."),
    SourcedLR("hsv_encephalitis", "temporal_lobe_mri_pattern", "sens_spec", "", "Prospective Aetiological Study of "
              "Encephalitis imaging analysis (UK), Clin Radiol: MRI sensitivity ~80%, specificity 100% at days 3-10",
              "patients with encephalitis", sensitivity=0.80, specificity=0.95, tier="approximate",
              url="https://pmc.ncbi.nlm.nih.gov/articles/PMC5021199",
              caveat="Reported specificity 100% in one small cohort; capped at 0.95. Measures a neuroradiologist's HSV "
                     "read; temporal involvement also occurs in autoimmune limbic encephalitis (Chow 2015)."),
)


# Round 3 (2026-11-28): values for the catalog expansion (evidence/catalog_expansion.py). Sourced rows were read in
# the abstract via NCBI E-utilities on 2026-11-28.
KLOMPAS = "Klompas M. Does this patient have an acute thoracic aortic dissection? JAMA 2002;287:2262-72 (Rational Clinical Examination)"
GOLDSTEIN = "Goldstein LB, Simel DL. Is this patient having a stroke? JAMA 2005;293:2391-402 (Rational Clinical Examination)"
TROWBRIDGE = "Trowbridge RL et al. Does this patient have acute cholecystitis? JAMA 2003;289:80-6 (Rational Clinical Examination)"
STRAUS_COPD = "Straus SE et al. Accuracy of history, wheezing, and forced expiratory time in the diagnosis of COPD. J Gen Intern Med 2002;17:684-8"
SOURCED_LRS = SOURCED_LRS + (
    SourcedLR("aortic_dissection", "pulse_deficit", "lr_and_sens", "11980527", KLOMPAS, "suspected acute aortic dissection",
              sensitivity=0.31, reported_lr_pos=5.7,
              caveat="Abstract reports 31% with pulse deficits or BP differentials and LR+ 5.7; specificity back-solved."),
    SourcedLR("aortic_dissection", "focal_neurologic_finding", "lr_and_sens", "11980527", KLOMPAS,
              "suspected acute aortic dissection", sensitivity=0.17, reported_lr_pos=6.6,
              caveat="Abstract reports LR+ 6.6-33.0; the lower bound is used."),
    SourcedLR("aortic_dissection", "sudden_onset_pain", "lrneg_and_sens", "11980527", KLOMPAS,
              "suspected acute aortic dissection", sensitivity=0.84, reported_lr_neg=0.3, lr_neg_ci=(0.2, 0.5),
              caveat="Absence of sudden onset: LR- 0.3; LR+ back-solved from sensitivity 84%."),
    SourcedLR("aortic_dissection", "cxr_abnormal_mediastinum", "lrneg_and_sens", "11980527", KLOMPAS,
              "suspected acute aortic dissection", sensitivity=0.90, reported_lr_neg=0.3, lr_neg_ci=(0.2, 0.4),
              caveat="A normal aorta and mediastinum on CXR: LR- 0.3; LR+ back-solved from sensitivity 90%."),
    SourcedLR("aortic_dissection", "test:cxr", "lrneg_and_sens", "11980527", KLOMPAS,
              "suspected acute aortic dissection", sensitivity=0.90, reported_lr_neg=0.3, lr_neg_ci=(0.2, 0.4),
              caveat="Chest radiograph abnormal (aorta or mediastinum) in 90%; a normal film: LR- 0.3."),
    SourcedLR("aortic_dissection", "diastolic_murmur", "lr_and_sens", "11980527", KLOMPAS,
              "suspected acute aortic dissection", sensitivity=0.28, reported_lr_pos=1.4, lr_pos_ci=(1.0, 2.0)),
    SourcedLR("stroke", "facial_droop_arm_drift_speech", "reported_lr", "15900010", GOLDSTEIN,
              "patients with neurologically relevant symptoms (prehospital / ED)", reported_lr_pos=5.5,
              reported_lr_neg=0.39, lr_pos_ci=(3.3, 9.1), lr_neg_ci=(0.25, 0.61),
              caveat="LR of >= 1 of facial paresis, arm drift, abnormal speech; LR of none 0.39."),
    SourcedLR("seizure", "tongue_bite", "sens_spec", "22770819", "Brigo F et al. Value of tongue biting in the differential "
              "diagnosis between epileptic seizures and syncope. Seizure 2012;21:568-72",
              "transient loss of consciousness: epileptic seizure vs syncope", sensitivity=0.33, specificity=0.96,
              lr_pos_ci=(2.97, 22.46), lr_neg_ci=(0.59, 0.82),
              caveat="Two studies pooled; the comparison group is syncope."),
    SourcedLR("cholecystitis", "murphy_sign", "reported_lr", "12503981", TROWBRIDGE, "suspected acute cholecystitis",
              reported_lr_pos=2.8, lr_pos_ci=(0.8, 8.6), caveat="95% CI includes 1; LR- not in the abstract."),
    SourcedLR("cholecystitis", "ruq_pain", "reported_lr", "12503981", TROWBRIDGE, "suspected acute cholecystitis",
              reported_lr_neg=0.4, lr_neg_ci=(0.2, 1.1), caveat="LR- of RUQ tenderness; 95% CI includes 1; LR+ estimated."),
    SourcedLR("copd_exacerbation", "copd_history", "reported_lr", "12220364", STRAUS_COPD,
              "adults referred for spirometry", reported_lr_pos=4.4,
              caveat="Adjusted LR for diagnosing COPD, not for an exacerbation; used as the nearest available estimate."),
    SourcedLR("copd_exacerbation", "wheeze", "reported_lr", "12220364", STRAUS_COPD, "adults referred for spirometry",
              reported_lr_pos=2.9, caveat="Adjusted LR for diagnosing COPD, not for an exacerbation."),
    SourcedLR("pancreatitis", "lipase_elevated", "sens_spec", "", "Rompianesi G et al. Serum amylase and lipase and urinary "
              "trypsinogen and amylase for diagnosis of acute pancreatitis. Cochrane Database Syst Rev 2017 (CD012010)",
              "suspected acute pancreatitis (admission sample)", sensitivity=0.79, specificity=0.89, tier="approximate",
              url="https://cochranelibrary.com/cdsr/doi/10.1002/14651858.CD012010.pub2/information",
              caveat="Lipase > 3x ULN; specificity CI 0.46-0.99 (imprecise)."),
    SourcedLR("pneumothorax", "pneumothorax_imaging", "sens_spec", "", "Chan KK et al. Chest ultrasonography versus "
              "supine chest radiography for diagnosis of pneumothorax in trauma patients in the ED. Cochrane 2020 (CD013031)",
              "ED trauma patients", sensitivity=0.91, specificity=0.99, tier="approximate",
              url="https://cochranelibrary.com/cdsr/doi/10.1002/14651858.CD013031.pub2/information",
              caveat="Ultrasound accuracy; a pneumothorax named on CT is near-definitive, on supine CXR less sensitive."),
)

# NT-proBNP strata from two dichotomies in PMID 42888496 (<=300 ng/L: sens 97.9%, spec 46.2%; age-dependent
# thresholds: sens 85.9%, spec 82.0%). P(stratum | HF) and P(stratum | no HF):
#   below 300:            0.021 / 0.462 -> LR 0.045
#   300 to age threshold: (0.979 - 0.859) / (0.820 - 0.462) = 0.120 / 0.358 -> LR 0.335
#   at or above threshold: 0.859 / 0.180 -> LR 4.77
# The age-dependent figures come from a 14,410-patient subset, so the strata are an approximation.
NTPROBNP_STRATA = {"ntprobnp_below_300": (0.021, 0.462), "ntprobnp_grey_zone": (0.120, 0.358),
                   "ntprobnp_above_age_threshold": (0.859, 0.180)}


def ntprobnp_age_threshold(age_years: int | None) -> float:
    if age_years is not None and age_years < 50:
        return 450.0
    if age_years is not None and age_years >= 75:
        return 1800.0
    return 900.0


def by_key() -> dict[tuple[str, str], SourcedLR]:
    return {(s.diagnosis, s.finding_key): s for s in SOURCED_LRS}
