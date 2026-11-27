"""Deterministic, leakage-controlled gatekeeper over a MIMIC discharge summary (SDBench ``full_text``).

SDBench's official gatekeeper is an LLM that answers the agent's requests from the case record and synthesizes
plausible results for tests the record lacks. This one is deterministic and uses no LLM, which keeps credentialed
text off third-party services and makes every run reproducible. Differences to disclose:
- It returns only what the record contains. A test absent from the record returns "not available": the cost is
  still charged and no information is gained (``missing="no_info"``). Optionally ``missing="assume_normal"``
  treats an unperformed lab as normal, closer to SDBench's synthetic results.
- Lab results come back as structured findings, positive or negative, using the admission (earliest) value.
  Imaging, ECG and microbiology come back as their report paragraphs, read by PRIORI-X's own extractor.

Actions: ``visit`` (history & physical, one clinician visit) or a catalog test slug. A test absent from the record
returns status ``not_in_record``: it is charged and the engine treats it as uninformative (LR = 1), mirroring
SDBench's diagnostically neutral results for absent findings. Identical input gives identical output.

Leakage control: imaging/procedure reports are returned without their Indication / History / Clinical information /
Reason-for-exam sections, which reveal what the ordering clinician suspected. Never revealed are Discharge Diagnosis, Brief Hospital Course, discharge medications /
instructions / condition / disposition, procedures, service, the DISCHARGE LABS subsection and the discharge exam.
In the HPI, sentences describing workup or results ("in the ED", "showed", "troponin", "CT", ...) are removed so
that results must be ordered, and paid for, to be seen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.models import ClinicalFinding

TOP_LEVEL_SECTIONS: tuple[str, ...] = (
    "Case Summary", "Name", "Unit No", "Admission Date", "Discharge Date", "Date of Birth", "Sex", "Service",
    "Allergies", "Attending", "Chief Complaint", "Major Surgical or Invasive Procedure", "History of Present Illness",
    "Past Medical History", "Social History", "Family History", "Physical Exam", "Pertinent Results",
    "Brief Hospital Course", "Medications on Admission", "Discharge Medications", "Discharge Disposition", "Facility",
    "Discharge Diagnosis", "Discharge Condition", "Discharge Instructions", "Followup Instructions",
)
HISTORY_SECTIONS = ("Chief Complaint", "History of Present Illness", "Past Medical History", "Social History",
                    "Family History", "Medications on Admission", "Allergies", "Physical Exam")
_SECTION_RE = re.compile(
    r"(?m)^[ \t]*(" + "|".join(re.escape(name) for name in TOP_LEVEL_SECTIONS) + r")[ \t]*:"
)
_HPI_WORKUP = re.compile(
    r"\b(in the ed|in ed|ed course|the ed|emergency department|labs?\b|showed|revealed|demonstrated|notable for|"
    r"significant for|found to|diagnosed|concerning for|consistent with|positive for|negative for|was given|received|"
    r"started on|admitted|transferred|troponin|trop|bnp|d-?dimer|lactate|wbc|hgb|creat|\bcta\b|\bct\b|mri|cxr|"
    r"x-?ray|ultrasound|echo|ekg|ecg|culture|urinalysis|\bua\b|lumbar|\blp\b|egd|endoscopy|scan|imaging|"
    r"elevated|abnormal)\b"
)
_DISCHARGE_EXAM = re.compile(r"(?i)discharge (physical )?exam")
_DISCHARGE_LABS = re.compile(r"(?im)^.*discharge labs.*$")
_LAB_VALUE = re.compile(r"\b([A-Za-z][A-Za-z0-9()%]*)-([<>]?)(\d+(?:\.\d+)?)(\*?)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
IMAGING_CONTEXT_HEADERS = frozenset({"INDICATION", "HISTORY", "CLINICAL INFORMATION", "CLINICAL HISTORY",
                                     "REASON FOR EXAM", "REASON FOR EXAMINATION", "REASON"})
_REPORT_HEADER = re.compile(r"(?m)^[ \t]*([A-Z][A-Z /]{2,30}):")


def strip_report_context(report: str) -> str:
    """Drop Indication/History-type sections from an imaging or procedure report; keep everything else."""
    out, keep, last = [], True, 0
    for match in _REPORT_HEADER.finditer(report):
        if keep:
            out.append(report[last:match.start()])
        keep = match.group(1).strip() not in IMAGING_CONTEXT_HEADERS
        last = match.start()
    if keep:
        out.append(report[last:])
    return "".join(out).strip()


def split_sections(full_text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(full_text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(full_text)
        name = match.group(1)
        body = full_text[match.end():end].strip()
        sections[name] = (sections.get(name, "") + "\n" + body).strip() if name in sections else body
    return sections


def _admission_results(pertinent: str) -> str:
    """Pertinent Results without the discharge-labs subsection (it reveals the hospital course)."""
    match = _DISCHARGE_LABS.search(pertinent)
    if not match:
        return pertinent
    tail = pertinent[match.end():]
    resume = re.search(r"(?im)^\s*(imaging|micro|microbiology|studies|pertinent studies|ekg|ecg|echo|tte|ct|cxr)\b", tail)
    return pertinent[: match.start()] + (tail[resume.start():] if resume else "")


def _first_values(text: str) -> dict[str, tuple[float, bool, str]]:
    """Analyte -> (first value, abnormal flag, comparator). MIMIC writes e.g. 'cTropnT-0.08*' or 'Hgb-7.4*'."""
    values: dict[str, tuple[float, bool, str]] = {}
    for match in _LAB_VALUE.finditer(text):
        analyte = match.group(1).lower()
        if analyte not in values:
            values[analyte] = (float(match.group(3)), match.group(4) == "*", match.group(2))
    return values


def _all_values(text: str, analyte: str) -> list[float]:
    return [float(m.group(3)) for m in _LAB_VALUE.finditer(text) if m.group(1).lower() == analyte]


def _finding(key: str, label: str, present: bool) -> ClinicalFinding:
    return ClinicalFinding(key=key, label=label, present=present, source_type="user_supplied")


@dataclass
class Revealed:
    test: str
    available: bool
    text: str = ""
    findings: list[ClinicalFinding] = field(default_factory=list)
    values: dict[str, float] = field(default_factory=dict)  # raw numeric results for the result parser

    @property
    def status(self) -> str:
        return "resulted" if self.available else "not_in_record"


class Gatekeeper:
    def __init__(self, full_text: str, missing: str = "no_info"):
        if missing not in {"no_info", "assume_normal"}:
            raise ValueError("missing must be 'no_info' or 'assume_normal'")
        self.sections = split_sections(full_text)
        self.missing = missing
        self.results = _admission_results(self.sections.get("Pertinent Results", ""))
        self.labs = _first_values(self.results)
        self.paragraphs = [p.strip() for p in re.split(r"\n\s*\n", self.results) if p.strip()]

    # ------------------------------------------------------------------ history & exam (one clinician visit)
    def history_and_exam(self) -> str:
        parts = []
        for name in HISTORY_SECTIONS:
            body = self.sections.get(name, "")
            if not body:
                continue
            if name == "History of Present Illness":
                body = " ".join(s for s in _SENTENCE.split(body) if not _HPI_WORKUP.search(s.lower()))
            if name == "Physical Exam":
                cut = _DISCHARGE_EXAM.search(body)
                body = body[: cut.start()] if cut else body
            if body.strip():
                parts.append(f"{name}: {body.strip()}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------------------------------- tests
    def _lab(self, *names: str) -> tuple[float, bool] | None:
        for name in names:
            if name in self.labs:
                value, flag, _ = self.labs[name]
                return value, flag
        return None

    def _paragraphs(self, pattern: str) -> str:
        regex = re.compile(pattern, re.IGNORECASE)
        return "\n\n".join(strip_report_context(p) for p in self.paragraphs if regex.search(p[:300]))

    def act(self, action: str) -> Revealed:
        """One gatekeeper action: ``visit`` (history & physical) or a catalog test slug."""
        if action == "visit":
            text = self.history_and_exam()
            return Revealed("visit", bool(text), text)
        return self.order(action)

    def order(self, test: str) -> Revealed:
        handler = getattr(self, f"_test_{test}", None)
        revealed = handler() if handler else Revealed(test, False)
        if not revealed.available and self.missing == "assume_normal":
            return self._assume_normal(test)
        return revealed

    def _assume_normal(self, test: str) -> Revealed:
        normal = {
            "hs_troponin": [_finding("troponin_positive", "Troponin positive", False)],
            "bnp": [_finding("ntprobnp_below_300", "NT-proBNP < 300 pg/mL", True)],
            "d_dimer": [_finding("d_dimer_below_cutoff", "D-dimer below (age-adjusted) cutoff", True)],
            "cbc": [_finding("low_hemoglobin", "Low hemoglobin", False), _finding("leukocytosis", "Leukocytosis", False)],
            "basic_metabolic_panel": [_finding("hyponatremia", "Hyponatremia", False),
                                      _finding("hyperkalemia", "Hyperkalemia", False),
                                      _finding("creatinine_elevated", "Creatinine elevated", False)],
            "pt_inr": [_finding("supratherapeutic_inr", "Supratherapeutic INR", False)],
            "urinalysis": [_finding("pyuria", "Pyuria", False), _finding("nitrite_positive", "Nitrite positive", False)],
        }
        return Revealed(test, test in normal, text="(not performed; assumed normal)", findings=normal.get(test, []))

    def _test_hs_troponin(self) -> Revealed:
        lab = self._lab("ctropnt", "troponin", "trop", "ctropni", "troponint", "troponini")
        if lab is None:
            return Revealed("hs_troponin", False)
        value, _ = lab
        return Revealed("hs_troponin", True, f"Troponin T {value}",
                        [_finding("troponin_positive", "Troponin positive", value >= 0.04)])

    def _test_bnp(self) -> Revealed:
        # MIMIC reports NT-proBNP as "proBNP"; plain "BNP" is the B-type peptide. Stratified by the result parser.
        for analyte, kind in (("probnp", "ntprobnp"), ("ntprobnp", "ntprobnp"), ("bnp", "bnp")):
            lab = self._lab(analyte)
            if lab is not None:
                return Revealed("bnp", True, f"{'NT-proBNP' if kind == 'ntprobnp' else 'BNP'} {lab[0]:.0f}",
                                values={kind: lab[0]})
        return Revealed("bnp", False)

    def _test_d_dimer(self) -> Revealed:
        lab = self._lab("dimer", "d-dimer", "ddimer")
        if lab is None:
            return Revealed("d_dimer", False)
        return Revealed("d_dimer", True, f"D-dimer {lab[0]:.0f}", values={"d_dimer": lab[0]})

    def _test_cbc(self) -> Revealed:
        hgb, wbc = self._lab("hgb"), self._lab("wbc")
        if hgb is None and wbc is None:
            return Revealed("cbc", False)
        findings = []
        if hgb is not None:
            findings += [_finding("low_hemoglobin", "Low hemoglobin", hgb[0] < 10),
                         _finding("severe_anemia", "Severe anemia", hgb[0] < 8)]
        if wbc is not None:
            findings.append(_finding("leukocytosis", "Leukocytosis", wbc[0] >= 12))
        return Revealed("cbc", True, f"Hgb {hgb[0] if hgb else 'n/a'}, WBC {wbc[0] if wbc else 'n/a'}", findings)

    def _test_repeat_hemoglobin(self) -> Revealed:
        values = _all_values(self.results, "hgb")
        if len(values) < 2:
            return Revealed("repeat_hemoglobin", False)
        drop = values[0] - min(values[1:])
        return Revealed("repeat_hemoglobin", True, f"Hgb {values[0]} then {min(values[1:])}",
                        [_finding("low_hemoglobin", "Low hemoglobin", min(values) < 10),
                         _finding("active_gi_bleeding", "Active bleeding (falling hemoglobin)", drop >= 2.0)]
                        if drop >= 2.0 else [_finding("low_hemoglobin", "Low hemoglobin", min(values) < 10)])

    def _test_basic_metabolic_panel(self) -> Revealed:
        na, k, hco3, cr = self._lab("na", "sodium"), self._lab("k", "potassium"), self._lab("hco3", "co2"), self._lab("creat")
        if all(item is None for item in (na, k, hco3, cr)):
            return Revealed("basic_metabolic_panel", False)
        findings = []
        if na is not None:
            findings.append(_finding("hyponatremia", "Hyponatremia", na[0] < 130))
        if k is not None:
            findings.append(_finding("hyperkalemia", "Hyperkalemia", k[0] >= 5.5))
        if hco3 is not None:
            findings.append(_finding("metabolic_acidosis_signal", "Low bicarbonate", hco3[0] <= 20))
        if cr is not None:
            findings.append(_finding("creatinine_elevated", "Creatinine elevated", cr[0] >= 2.0))
        bun = self._lab("urean", "bun")
        if bun is not None and cr is not None and cr[0] > 0 and bun[0] / cr[0] > 30:
            findings.append(_finding("bun_creatinine_ratio_gt_30", "BUN:creatinine ratio > 30", True))
        return Revealed("basic_metabolic_panel", True, "BMP resulted", findings)

    def _test_repeat_creatinine(self) -> Revealed:
        values = _all_values(self.results, "creat")
        if len(values) < 2:
            return Revealed("repeat_creatinine", False)
        return Revealed("repeat_creatinine", True, f"Creatinine {values[0]} then {values[1]}",
                        [_finding("creatinine_elevated", "Creatinine elevated", max(values[:2]) >= 2.0)])

    def _test_pt_inr(self) -> Revealed:
        lab = self._lab("inr(pt)", "inr")
        if lab is None:
            return Revealed("pt_inr", False)
        return Revealed("pt_inr", True, f"INR {lab[0]}",
                        [_finding("supratherapeutic_inr", "Supratherapeutic INR", lab[0] >= 3.0)])

    def _test_urinalysis(self) -> Revealed:
        urine = [line for line in self.results.splitlines() if "URINE" in line]
        if not urine:
            return Revealed("urinalysis", False)
        text = " ".join(urine)
        leuk = re.search(r"Leuks?-(\w+)", text)
        nitr = re.search(r"Nitr(?:ite)?-(\w+)", text)
        wbc = re.search(r"\bWBC-(>?\d+)", text)
        pyuria = bool((leuk and leuk.group(1).upper() in {"MOD", "LG", "LGE", "LARGE"}) or
                      (wbc and int(wbc.group(1).lstrip(">")) > 10))
        findings = [_finding("pyuria", "Pyuria", pyuria)]
        if nitr:
            findings.append(_finding("nitrite_positive", "Nitrite positive", nitr.group(1).upper().startswith("POS")))
        return Revealed("urinalysis", True, "Urinalysis resulted", findings)

    def _text_test(self, test: str, pattern: str) -> Revealed:
        text = self._paragraphs(pattern)
        return Revealed(test, bool(text), text)

    def _test_cxr(self) -> Revealed:
        return self._text_test("cxr", r"chest \((pa|ap|portable|single)|\bcxr\b|chest radiograph|chest x-?ray")

    def _test_cta_pe(self) -> Revealed:
        return self._text_test("cta_pe", r"\bcta\b.*chest|ct angio.*chest|ctpa|pe protocol|chest .*w/contrast")

    def _test_ecg(self) -> Revealed:
        return self._text_test("ecg", r"\b(ekg|ecg|electrocardiogram)\b")

    def _test_blood_cultures(self) -> Revealed:
        return self._text_test("blood_cultures", r"blood culture")

    def _test_renal_bladder_ultrasound(self) -> Revealed:
        return self._text_test("renal_bladder_ultrasound", r"renal (u\.?s|ultra)|kidney|bladder (u\.?s|ultra)|retroperitoneal")

    def _test_upper_endoscopy(self) -> Revealed:
        return self._text_test("upper_endoscopy", r"\begd\b|endoscopy|esophagogastroduodenoscopy")

    def _test_lumbar_puncture(self) -> Revealed:
        return self._text_test("lumbar_puncture", r"\bcsf\b|lumbar puncture")

    def _test_repeat_hsv_pcr_csf(self) -> Revealed:
        return self._text_test("repeat_hsv_pcr_csf", r"\bhsv\b|herpes")

    def _test_csf_autoimmune_panel(self) -> Revealed:
        return self._text_test("csf_autoimmune_panel", r"autoimmune|nmda|paraneoplastic")

    def _test_bedside_echo(self) -> Revealed:
        text = self._paragraphs(r"\b(tte|echo|echocardiogra)")
        if not text:
            return Revealed("bedside_echo", False)
        findings = []
        ef = re.search(r"(?:lvef|ejection fraction)[^0-9]{0,30}(\d{1,2})", text, re.IGNORECASE)
        if ef:
            findings.append(_finding("reduced_ef", "Reduced ejection fraction", int(ef.group(1)) <= 40))
        if re.search(r"(right ventric|\brv\b)[^.]{0,60}(dilat|enlarg|hypokine|strain|pressure overload)", text, re.IGNORECASE):
            findings.append(_finding("rv_strain", "RV enlargement / strain", True))
        return Revealed("bedside_echo", True, text, findings)
