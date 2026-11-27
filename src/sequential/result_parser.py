"""Gatekeeper payload -> evidence findings (T6).

Numeric labs map to stratum findings with unit normalization (evidence/result_lrs.py holds the LRs and their
provenance). Report text maps to findings only when the test and the finding are named in the same sentence;
negation is handled; "rule out" and "history of" are ignored. Analytes without sourced strata keep the
gatekeeper's binary findings.
"""

from __future__ import annotations

import re

from core.models import ClinicalFinding
from sequential.gatekeeper import Revealed

_SENTENCE = re.compile(r"(?<=[.;])\s+|\n+")
_NEGATION = r"\b(no|without|negative for|free of|absence of|resolved)\b[^.;]{0,50}?"
_IGNORED = re.compile(r"(rule out|r/o|evaluate for|history of|h/o|concern for)")


def _finding(key: str, label: str, present: bool = True) -> ClinicalFinding:
    return ClinicalFinding(key=key, label=label, present=present, source_type="user_supplied")


def age_adjusted_d_dimer_cutoff(age_years: int | None) -> float:
    """ug/L FEU (= ng/mL). ADJUST-PE (PMID 24643601): age x 10 at age >= 50, else 500."""
    return 10.0 * age_years if age_years is not None and age_years >= 50 else 500.0


def normalize_d_dimer(value: float) -> float:
    """To ug/L FEU. Values <= 20 are taken as ug/mL or mg/L FEU (cutoff 0.5) and scaled x1000."""
    return value * 1000.0 if value <= 20 else value


def parse_d_dimer(value: float, age_years: int | None) -> list[ClinicalFinding]:
    below = normalize_d_dimer(value) < age_adjusted_d_dimer_cutoff(age_years)
    return [_finding("d_dimer_below_cutoff", "D-dimer below (age-adjusted) cutoff")] if below else \
        [_finding("d_dimer_above_cutoff", "D-dimer above (age-adjusted) cutoff")]


def parse_natriuretic(value: float, kind: str, age_years: int | None = None) -> list[ClinicalFinding]:
    if kind == "bnp":
        return [_finding("bnp_below_100", "BNP < 100 pg/mL")] if value < 100 else \
            [_finding("bnp_100_or_more", "BNP >= 100 pg/mL")]
    from evidence.lr_sources import ntprobnp_age_threshold

    if value <= 300:
        return [_finding("ntprobnp_below_300", "NT-proBNP <= 300 ng/L")]
    if value < ntprobnp_age_threshold(age_years):
        return [_finding("ntprobnp_grey_zone", "NT-proBNP between 300 ng/L and the age-dependent threshold")]
    return [_finding("ntprobnp_above_age_threshold", "NT-proBNP at or above the age-dependent threshold")]


def _sentence_state(text: str, positive: str) -> bool | None:
    """True / False / None for a finding named in a sentence of a report (negation-aware, orders ignored)."""
    states = []
    pattern = re.compile(positive)
    negated = re.compile(_NEGATION + "(" + positive + ")")
    for sentence in _SENTENCE.split(text.lower()):
        if not pattern.search(sentence) or _IGNORED.search(sentence):
            continue
        states.append(not negated.search(sentence))
    return None if not states else any(states)


def parse_chest_radiograph(text: str) -> list[ClinicalFinding]:
    findings = []
    congestion = _sentence_state(text, r"(pulmonary )?(vascular|venous) congestion|cephalization|vascular redistribution")
    if congestion:
        findings.append(_finding("cxr_pulmonary_venous_congestion", "Chest radiograph: pulmonary venous congestion"))
    lowered = text.lower()
    if re.search(r"\bno cardiomegaly|heart size (is )?(normal|within normal)|normal (cardiac silhouette|heart size)", lowered):
        findings.append(_finding("cxr_no_cardiomegaly", "Chest radiograph: no cardiomegaly"))
    elif _sentence_state(text, r"cardiomegaly|enlarged cardiac silhouette|heart (size )?is enlarged"):
        findings.append(_finding("cardiomegaly", "Cardiomegaly"))
    if _sentence_state(text, r"pulmonary edema|interstitial edema|alveolar edema"):
        findings.append(_finding("cxr_pulmonary_edema", "Chest radiograph: pulmonary edema"))
    for key, label, pattern in (("lung_opacity", "Lung opacity", r"consolidation|opacit|infiltrate|airspace disease"),
                                ("pleural_effusion", "Pleural effusion", r"pleural effusion|effusions?\b")):
        state = _sentence_state(text, pattern)
        if state is not None:
            findings.append(_finding(key, label, state))
    return findings


def parse_echo(text: str) -> list[ClinicalFinding]:
    findings = []
    ef = re.search(r"(?:lvef|ejection fraction)[^0-9]{0,30}(\d{1,2})", text, re.IGNORECASE)
    if ef:
        findings.append(_finding("reduced_ef", "Reduced ejection fraction", int(ef.group(1)) <= 40))
    b_lines = _sentence_state(text, r"b-?\s?lines?")
    if b_lines is not None:
        findings.append(_finding("lus_b_lines", "Lung ultrasound: B-line pattern", b_lines))
    rv = _sentence_state(text, r"(right ventric\w*|\brv\b)[^.;]{0,40}(dilat|enlarg|hypokines|strain|pressure overload)")
    if rv is not None:
        findings.append(_finding("rv_strain", "RV enlargement / strain", rv))
    return findings


def parse(revealed: Revealed, age_years: int | None = None) -> tuple[list[ClinicalFinding], str]:
    """Return (findings, residual_text). Residual text goes to the general extractor (e.g. ECG, micro reports)."""
    if not revealed.available:
        return [], ""
    values = getattr(revealed, "values", {}) or {}
    if revealed.test == "d_dimer" and "d_dimer" in values:
        return parse_d_dimer(values["d_dimer"], age_years), ""
    if revealed.test == "bnp" and values:
        kind, value = next(iter(values.items()))
        return parse_natriuretic(value, kind, age_years), ""
    if revealed.test == "cxr":
        return parse_chest_radiograph(revealed.text), ""
    if revealed.test == "bedside_echo":
        return parse_echo(revealed.text), ""
    if revealed.test == "cta_pe":
        from llm.extraction import extract_context_from_text  # CTPA pattern lives in the extractor

        context = extract_context_from_text("ctpa", revealed.text)
        return [f for f in context.findings if f.key == "ct_pulmonary_embolism"], ""
    if revealed.findings:
        return list(revealed.findings), ""
    return [], revealed.text
