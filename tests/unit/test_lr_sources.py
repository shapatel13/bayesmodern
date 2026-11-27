"""Sourced LRs computed from published sensitivity / specificity (evidence/lr_sources.py)."""

import math

import pytest

from evidence.cost_catalog import TEST_CATALOG
from evidence.lr_catalog import LR_CATALOG
from evidence.lr_sources import NTPROBNP_STRATA, SOURCED_LRS, SourcedLR, by_key, ntprobnp_age_threshold
from evidence.result_lrs import provenance_state


def _row(dx, key):
    return next(r for r in LR_CATALOG[dx] if r.finding_key == key)


def test_lr_math_from_sensitivity_and_specificity():
    src = SourcedLR("pe", "x", "sens_spec", "1", "c", "p", sensitivity=0.83, specificity=0.96)
    pos, neg = src.lrs()
    assert pos == pytest.approx(0.83 / 0.04)
    assert neg == pytest.approx(0.17 / 0.96)


def test_lr_math_back_solves_missing_side():
    pos, neg = SourcedLR("acs", "x", "lr_and_spec", "1", "c", "p", specificity=0.96, reported_lr_pos=2.6).lrs()
    sens = 2.6 * 0.04
    assert (pos, neg) == (2.6, pytest.approx((1 - sens) / 0.96))
    pos, neg = SourcedLR("m", "x", "lr_and_sens", "1", "c", "p", sensitivity=0.30, reported_lr_pos=0.94).lrs()
    spec = 1 - 0.30 / 0.94
    assert neg == pytest.approx(0.70 / spec)


def test_every_source_has_pmid_and_finite_lrs():
    for src in SOURCED_LRS:
        assert src.citation and src.population and src.tier in {"sourced", "approximate"}
        assert (src.pmid.isdigit() if src.tier == "sourced" else (src.url.startswith("https://") or src.pmid.isdigit()))
        for value in src.lrs():
            assert value is None or (math.isfinite(value) and value > 0)


def test_overlay_replaces_catalog_rows_with_sourced_provenance():
    for (dx, key), src in by_key().items():
        if key.startswith("test:"):
            continue
        row = _row(dx, key)
        assert src.ref() in row.provenance_refs
        assert provenance_state(row) == src.tier
        pos, neg = src.lrs()
        if pos is not None:
            assert row.lr.positive_lr == pytest.approx(pos, abs=1e-4)
        if neg is not None:
            assert row.lr.negative_lr == pytest.approx(neg, abs=1e-4)


def test_unreported_side_is_marked_estimated():
    row = _row("heart_failure", "reduced_ef")
    assert "estimated:lr_negative_not_in_source" in row.provenance_refs
    assert _row("upper_gi_bleed", "melena").lr.positive_lr == 5.5


def test_approximate_tier_is_labelled():
    row = _row("hsv_encephalitis", "temporal_lobe_mri_pattern")
    assert provenance_state(row) == "approximate"
    assert row.lr.positive_lr == pytest.approx(16.0)


def test_neck_stiffness_correction_is_applied():
    assert _row("bacterial_meningitis", "neck_stiffness").lr.positive_lr == pytest.approx(0.94)


def test_test_level_overlay():
    assert TEST_CATALOG["cta_pe"].diagnosis_lrs["pe"].positive_lr == pytest.approx(0.83 / 0.04, abs=1e-3)
    assert TEST_CATALOG["d_dimer"].diagnosis_lrs["pe"].negative_lr == 0.13
    assert "sourced:pmid:42888496" in TEST_CATALOG["bnp"].provenance_refs
    assert TEST_CATALOG["hs_troponin"].diagnosis_lrs["acs"].positive_lr == pytest.approx(0.72 / 0.05, abs=1e-3)
    assert any(r.startswith("approximate:") for r in TEST_CATALOG["cxr"].provenance_refs)


def test_ntprobnp_strata_are_coherent():
    p_hf = sum(a for a, _ in NTPROBNP_STRATA.values())
    p_no = sum(b for _, b in NTPROBNP_STRATA.values())
    assert p_hf == pytest.approx(1.0, abs=1e-3) and p_no == pytest.approx(1.0, abs=1e-3)
    keys = {r.finding_key for r in LR_CATALOG["heart_failure"]}
    assert set(NTPROBNP_STRATA) <= keys and "ntprobnp_300_or_more" not in keys
    assert (ntprobnp_age_threshold(40), ntprobnp_age_threshold(60), ntprobnp_age_threshold(80)) == (450, 900, 1800)
