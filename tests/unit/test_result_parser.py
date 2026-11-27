"""T6 result parser tests (synthetic strings only)."""

from __future__ import annotations

import pytest

from evidence.lr_catalog import LR_CATALOG
from evidence.result_lrs import RESULT_EVIDENCE, provenance_state
from sequential.gatekeeper import Revealed
from sequential.result_parser import (
    age_adjusted_d_dimer_cutoff,
    parse,
    parse_chest_radiograph,
    parse_d_dimer,
    parse_echo,
    parse_natriuretic,
)


def keys(findings):
    return {(f.key, f.present) for f in findings}


@pytest.mark.parametrize(("age", "cutoff"), [(None, 500), (35, 500), (49, 500), (50, 500), (72, 720), (85, 850)])
def test_age_adjusted_cutoff(age, cutoff):
    assert age_adjusted_d_dimer_cutoff(age) == cutoff


def test_d_dimer_strata_and_units():
    assert keys(parse_d_dimer(650, 72)) == {("d_dimer_below_cutoff", True)}   # 650 < 720 at age 72
    assert keys(parse_d_dimer(650, 40)) == {("d_dimer_above_cutoff", True)}   # 650 >= 500 at age 40
    assert keys(parse_d_dimer(0.4, 40)) == {("d_dimer_below_cutoff", True)}   # 0.4 ug/mL FEU -> 400 ug/L
    assert keys(parse_d_dimer(1.2, 40)) == {("d_dimer_above_cutoff", True)}


def test_natriuretic_strata():
    assert keys(parse_natriuretic(80, "bnp")) == {("bnp_below_100", True)}
    assert keys(parse_natriuretic(450, "bnp")) == {("bnp_100_or_more", True)}
    assert keys(parse_natriuretic(250, "ntprobnp")) == {("ntprobnp_below_300", True)}
    # Age-dependent threshold (PMID 42888496): 450 / 900 / 1,800 ng/L for <50 / 50-74 / >=75 years.
    assert keys(parse_natriuretic(600, "ntprobnp", 40)) == {("ntprobnp_above_age_threshold", True)}
    assert keys(parse_natriuretic(600, "ntprobnp", 60)) == {("ntprobnp_grey_zone", True)}
    assert keys(parse_natriuretic(1500, "ntprobnp", 80)) == {("ntprobnp_grey_zone", True)}
    assert keys(parse_natriuretic(3100, "ntprobnp", 80)) == {("ntprobnp_above_age_threshold", True)}
    assert keys(parse_natriuretic(3100, "ntprobnp")) == {("ntprobnp_above_age_threshold", True)}


def test_chest_radiograph_negation_and_orders():
    findings = keys(parse_chest_radiograph(
        "Mild pulmonary vascular congestion. Heart size is normal. No focal consolidation. Small left pleural effusion."
    ))
    assert ("cxr_pulmonary_venous_congestion", True) in findings
    assert ("cxr_no_cardiomegaly", True) in findings
    assert ("lung_opacity", False) in findings and ("pleural_effusion", True) in findings
    assert not keys(parse_chest_radiograph("Evaluate for pulmonary vascular congestion."))  # an order, not a result
    assert ("cardiomegaly", True) in keys(parse_chest_radiograph("Cardiomegaly with clear lungs."))


def test_echo_parsing():
    assert keys(parse_echo("LVEF approximately 20%. RV is dilated and hypokinetic.")) == {
        ("reduced_ef", True), ("rv_strain", True)}
    assert keys(parse_echo("Left ventricular ejection fraction 60%. Normal RV size.")) == {("reduced_ef", False)}


def test_parse_dispatch_uses_values_strata_and_residual_text():
    dimer = Revealed("d_dimer", True, "D-dimer 640", values={"d_dimer": 640})
    assert parse(dimer, age_years=70)[0][0].key == "d_dimer_below_cutoff"
    assert parse(Revealed("bnp", True, "NT-proBNP 120", values={"ntprobnp": 120}))[0][0].key == "ntprobnp_below_300"
    cta = parse(Revealed("cta_pe", True, "CTA chest: filling defects consistent with pulmonary embolism."))[0]
    assert keys(cta) == {("ct_pulmonary_embolism", True)}
    findings, residual = parse(Revealed("ecg", True, "ECG: ST depression in V4-V6."))
    assert findings == [] and "ST depression" in residual
    assert parse(Revealed("d_dimer", False)) == ([], "")  # not_in_record -> uninformative


def test_result_strata_are_in_the_catalog_with_verified_provenance():
    sourced_pmids = {"16738268", "16234501", "15096330", "24643601"}
    for diagnosis, rows in RESULT_EVIDENCE.items():
        catalog_keys = {e.finding_key for e in LR_CATALOG[diagnosis]}
        for row in rows:
            assert row.finding_key in catalog_keys
            assert row.lr.negative_lr == 1.0  # complementary stratum is its own finding
            if provenance_state(row) == "sourced":
                assert all(ref.split(":")[-1] in sourced_pmids for ref in row.provenance_refs if ref.startswith("sourced:"))
    ctpa = next(e for e in LR_CATALOG["pe"] if e.finding_key == "ct_pulmonary_embolism")
    assert provenance_state(ctpa) == "sourced" and abs(ctpa.lr.positive_lr - 0.83 / 0.04) < 0.1
