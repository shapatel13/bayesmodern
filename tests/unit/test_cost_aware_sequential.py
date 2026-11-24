"""Tests for chargemaster pricing, the can't-miss cost exemption, the SDBench gatekeeper and the sequential loop.

All clinical text here is synthetic; no credentialed data is read.
"""

from __future__ import annotations

import math

from core.models import ClinicalDecisionContext
from core.next_best_test import _cant_miss_cost_exemptions
from sequential.gatekeeper import Gatekeeper, split_sections
from eval.sequential_eval import UNLISTED, cut, run_case, summarize
from eval.diagnostic_eval import build_offline_orchestrator
from evidence.cost_catalog import TEST_CATALOG
from evidence.pricing import CLINICIAN_VISIT_COST, PRIORIX_TEST_CPTS, default_price_snapshot

SYNTHETIC_SUMMARY = """Case Summary: A 64-year-old man presents with chest pain.

Name: ___  Unit No: ___
Service: CARDIOLOGY

Chief Complaint:
Chest pain

History of Present Illness:
Mr. ___ is a 64-year-old man with crushing substernal chest pressure radiating to the left arm for two hours. He is diaphoretic. In the ED, troponin was elevated and he was found to have an NSTEMI.

Past Medical History:
Hypertension, hyperlipidemia.

Physical Exam:
ADMISSION EXAM: Vitals: T 98.4 HR 104 BP 150/90 RR 18 SpO2 97% RA. Diaphoretic.
DISCHARGE EXAM: comfortable.

Pertinent Results:
ADMISSION LABS:
___ 07:10PM BLOOD WBC-9.1 Hgb-13.9 Plt-250
___ 07:10PM BLOOD Na-139 K-4.1 HCO3-24 Creat-1.0
___ 07:10PM BLOOD cTropnT-0.85*

DISCHARGE LABS:
___ 06:00AM BLOOD Hgb-9.0* Creat-2.6*

IMAGING:
CHEST (PA AND LAT): No consolidation. No pleural effusion.

Brief Hospital Course:
NSTEMI treated with heparin and catheterization.

Discharge Diagnosis:
NSTEMI
"""


# ------------------------------------------------------------------------------------------------- pricing

def test_price_snapshot_prices_every_priorix_test_from_cpt_codes():
    prices = default_price_snapshot()
    for slug, cpts in PRIORIX_TEST_CPTS.items():
        expected = sum(prices.prices[cpt] * quantity for cpt, quantity in cpts)
        assert math.isclose(prices.priorix_test_cost(slug), expected)
    assert "Kaiser Permanente" in prices.source


def test_engine_uses_the_prices_it_is_billed_at():
    prices = default_price_snapshot()
    for slug in ("cta_pe", "lumbar_puncture", "upper_endoscopy", "bnp"):
        assert math.isclose(TEST_CATALOG[slug].direct_cost, round(prices.priorix_test_cost(slug), 2))
        assert "cost:kp_wa_chargemaster_gross" in TEST_CATALOG[slug].provenance_refs


def test_actual_test_names_map_to_cpt_or_are_reported_unpriced():
    prices = default_price_snapshot()
    assert prices.actual_test_cost("CT pulmonary angiography (CTPA)") == prices.prices["71275"]
    assert prices.actual_test_cost("Non-contrast head CT (NCHCT)") == prices.prices["70450"]
    assert prices.actual_test_cost("Transthoracic echocardiogram (TTE)") == prices.prices["93306"]
    assert prices.actual_test_cost("Some exotic send-out assay") is None


# ------------------------------------------------------------------------------- can't-miss exemption

def test_cant_miss_exemption_protects_the_decisive_expensive_test_only_while_in_question():
    context = ClinicalDecisionContext(case_id="x")
    urgency = {"bacterial_meningitis": 0.98, "pneumonia": 0.55}
    candidates = [TEST_CATALOG["lumbar_puncture"], TEST_CATALOG["blood_cultures"]]
    assert _cant_miss_cost_exemptions({"bacterial_meningitis": 0.57}, candidates, context, urgency) == {"lumbar_puncture"}
    # implausible, or already established -> no exemption
    assert _cant_miss_cost_exemptions({"bacterial_meningitis": 0.05}, candidates, context, urgency) == set()
    assert _cant_miss_cost_exemptions({"bacterial_meningitis": 0.95}, candidates, context, urgency) == set()
    # not a can't-miss diagnosis -> no exemption
    assert _cant_miss_cost_exemptions({"pneumonia": 0.6}, [TEST_CATALOG["cxr"]], context, urgency) == set()
    # cheap tests are never suppressed by price, so they are never exempted
    cheap = TEST_CATALOG["lumbar_puncture"].model_copy(update={"direct_cost": 20.0, "downstream_cost": 0.0,
                                                               "invasiveness": 0.0})
    assert _cant_miss_cost_exemptions({"bacterial_meningitis": 0.57}, [cheap], context, urgency) == set()


# -------------------------------------------------------------------------------------------- gatekeeper

def test_sections_and_leakage_control():
    sections = split_sections(SYNTHETIC_SUMMARY)
    assert {"Chief Complaint", "History of Present Illness", "Pertinent Results", "Discharge Diagnosis"} <= set(sections)
    history = Gatekeeper(SYNTHETIC_SUMMARY).history_and_exam()
    assert "crushing substernal chest pressure" in history
    assert "NSTEMI" not in history and "troponin" not in history.lower()  # workup sentence removed from HPI
    assert "catheterization" not in history and "CARDIOLOGY" not in history
    assert "comfortable" not in history  # discharge exam cut


def test_labs_are_structured_findings_from_admission_values():
    gatekeeper = Gatekeeper(SYNTHETIC_SUMMARY)
    troponin = gatekeeper.order("hs_troponin")
    assert troponin.available and {f.key: f.present for f in troponin.findings} == {"troponin_positive": True}
    cbc = {f.key: f.present for f in gatekeeper.order("cbc").findings}
    assert cbc["low_hemoglobin"] is False  # admission Hgb 13.9, not the discharge 9.0
    bmp = {f.key: f.present for f in gatekeeper.order("basic_metabolic_panel").findings}
    assert bmp["creatinine_elevated"] is False  # admission creatinine 1.0, discharge labs never revealed
    assert "No consolidation" in gatekeeper.order("cxr").text


def test_missing_results_policy():
    assert not Gatekeeper(SYNTHETIC_SUMMARY).order("d_dimer").available
    normal = Gatekeeper(SYNTHETIC_SUMMARY, missing="assume_normal").order("d_dimer")
    assert normal.available and (normal.findings[0].key, normal.findings[0].present) == ("d_dimer_below_cutoff", True)


# ----------------------------------------------------------------------------------------- sequential loop

def _record(**overrides):
    record = {"case_id": "syn-1", "final_diagnosis": "Non-ST elevation myocardial infarction", "case_sets": ["train"],
              "case_summary": "A 64-year-old man presents with chest pain.", "full_text": SYNTHETIC_SUMMARY,
              "tests": [{"name": "Troponin T"}, {"name": "Chest X-ray"}, {"name": "Telemetry monitoring"}],
              "estimated_clinician_visits": 2}
    record.update(overrides)
    return record


def test_sequential_case_accounting_and_scoring():
    prices = default_price_snapshot()
    case = run_case(build_offline_orchestrator(empirical_priors=True), _record(), prices,
                    batch_size=3, max_test_rounds=3, missing="no_info")
    assert "error" not in case and case["gold"] == "acs"
    trajectory = case["trajectory"]
    assert [point["round"] for point in trajectory][:2] == [0, 1]
    assert trajectory[0]["cost"] == CLINICIAN_VISIT_COST and trajectory[1]["cost"] == 2 * CLINICIAN_VISIT_COST
    for point in trajectory[2:]:  # each test round: one visit plus the chargemaster price of what was ordered
        previous = next(p for p in trajectory if p["round"] == point["round"] - 1)
        expected = previous["cost"] + CLINICIAN_VISIT_COST + sum(prices.priorix_test_cost(s) for s in point["tests"])
        assert math.isclose(point["cost"], expected, abs_tol=0.02)
    assert trajectory[-1]["call"] == "acs"
    # actual workup: telemetry is not billable; visits * $300 + priced tests
    actual = case["actual_workup"]
    assert actual["n_tests"] == 2 and actual["n_priced"] == 2
    assert math.isclose(actual["cost_lower_bound"],
                        2 * CLINICIAN_VISIT_COST + prices.prices["84484"] + prices.prices["71046"])


def test_threshold_cut_and_sweep():
    trajectory = [{"round": 0, "cost": 300, "tests": [], "call": UNLISTED, "call_p": 0.6},
                  {"round": 1, "cost": 600, "tests": [], "call": "acs", "call_p": 0.8},
                  {"round": 2, "cost": 1000, "tests": ["hs_troponin"], "call": "acs", "call_p": 0.97}]
    assert cut(trajectory, 0.5)["round"] == 0
    assert cut(trajectory, 0.7)["round"] == 1
    assert cut(trajectory, 0.99)["round"] == 2  # never reached -> last point
    case = {"label_status": "in_scope", "gold": "acs", "trajectory": trajectory, "ordered": ["hs_troponin"],
            "unavailable_tests": 0, "stop_reason": "max_rounds", "seconds": 0.0,
            "actual_workup": {"cost_lower_bound": 2000.0, "n_tests": 3, "n_priced": 3}}
    rows = {row["tau"]: row for row in summarize([case])["sweep"]}
    assert rows[0.5]["in_scope_accuracy"] == 0.0 and rows[0.7]["in_scope_accuracy"] == 1.0
    assert rows[0.95]["mean_cost_all"] == 1000


# ---------------------------------------------------------------------------------------- T5 requirements

REPORT_WITH_CONTEXT = """Case Summary: A 50-year-old woman presents with dyspnea.

Chief Complaint:
Dyspnea

Pertinent Results:
IMAGING:
CTA CHEST
INDICATION: Concern for pulmonary embolism in patient with suspected malignancy.
TECHNIQUE: CT angiography of the chest.
FINDINGS: No filling defect in the pulmonary arteries.
IMPRESSION: No pulmonary embolism.

Discharge Diagnosis:
Pneumonia
"""


def test_imaging_reports_lose_indication_but_keep_findings():
    from sequential.gatekeeper import strip_report_context

    revealed = Gatekeeper(REPORT_WITH_CONTEXT).act("cta_pe")
    assert revealed.status == "resulted"
    assert "No pulmonary embolism" in revealed.text and "FINDINGS" in revealed.text
    assert "Concern for" not in revealed.text and "malignancy" not in revealed.text
    assert "Pneumonia" not in revealed.text  # discharge diagnosis never returned
    assert strip_report_context("HISTORY: chest pain.\nIMPRESSION: normal.") == "IMPRESSION: normal."


def test_visit_action_and_not_in_record_status_and_determinism():
    gatekeeper = Gatekeeper(SYNTHETIC_SUMMARY)
    visit = gatekeeper.act("visit")
    assert visit.status == "resulted" and "Chief Complaint" in visit.text
    absent = gatekeeper.act("lumbar_puncture")
    assert absent.status == "not_in_record" and absent.findings == [] and absent.text == ""
    first = [(r.status, r.text, [(f.key, f.present) for f in r.findings])
             for r in (Gatekeeper(SYNTHETIC_SUMMARY).act(a) for a in ("visit", "cbc", "hs_troponin", "cxr"))]
    second = [(r.status, r.text, [(f.key, f.present) for f in r.findings])
              for r in (Gatekeeper(SYNTHETIC_SUMMARY).act(a) for a in ("visit", "cbc", "hs_troponin", "cxr"))]
    assert first == second
