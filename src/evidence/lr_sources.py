"""Sourced likelihood ratios computed from published sensitivity / specificity (verified 2026-11-26).

Each entry stores what the cited abstract actually reports (read via NCBI E-utilities) and computes the LRs here:

    LR+ = sensitivity / (1 - specificity)          LR- = (1 - sensitivity) / specificity

Methods:
- ``sens_spec``: both reported; both LRs computed.
- ``reported_lr``: the abstract reports the LR directly (itself computed by the authors from sens/spec).
- ``lr_and_spec``: LR+ and specificity reported; sensitivity = LR+ x (1 - spec), then LR- computed.
- ``lr_and_sens``: LR+ and sensitivity reported; specificity = 1 - sens / LR+, then LR- computed.
- ``strata``: P(stratum | disease) and P(stratum | no disease) derived from two reported dichotomies.

A side the source doesn't report keeps the previous catalog value, tagged ``estimated:``. Applied as an overlay on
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
