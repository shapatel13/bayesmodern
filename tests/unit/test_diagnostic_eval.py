"""Tests for the DiReCT adapter and the offline diagnostic eval harness.

Uses a synthetic DiReCT-shaped folder only; no credentialed data is read.
"""

from __future__ import annotations

import json
import math

import pytest

from datasets.adapters.direct import DirectAccessError, label_leaked, load_direct_tasks, split_for
from eval.diagnostic_eval import expected_calibration_error, multiclass_brier, run_tasks, summarize


def _write_note(path, **sections) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    note = {f"input{i}": sections.get(f"input{i}", "") for i in range(1, 7)}
    note["Dx$Intermedia_1"] = {"content": "annotation", "type": "Intermedia"}
    path.write_text(json.dumps(note), encoding="utf-8")


@pytest.fixture()
def fake_direct(tmp_path):
    root = tmp_path / "direct"
    _write_note(
        root / "samples/Finished/Acute Coronary Syndrome/NSTEMI/note-acs.json",
        input1="Chest pain",
        input2="65 year old man with crushing substernal chest pressure radiating to the left arm and diaphoresis.",
        input6="Troponin 2.3. ECG with ST depression.",
    )
    _write_note(
        root / "samples/Finished/Heart Failure/note-hf.json",  # layout without a PDD folder level
        input1="Dyspnea",
        input2="Worsening dyspnea, orthopnea and leg edema. Known heart failure.",
        input6="BNP 2400. Chest x-ray with pleural effusions.",
    )
    _write_note(
        root / "samples/Finished/Migraine/Migraine/note-ad.json",  # a category the catalog does not cover
        input1="Headache",
        input2="Throbbing unilateral headache with nausea and photophobia, similar to prior episodes.",
    )
    return root


def test_loader_requires_explicit_opt_in(fake_direct, monkeypatch):
    monkeypatch.delenv("PRIORI_ENABLE_MIMIC", raising=False)
    with pytest.raises(DirectAccessError):
        load_direct_tasks(fake_direct)


def test_loader_maps_categories_scope_and_leakage(fake_direct, monkeypatch):
    monkeypatch.setenv("PRIORI_ENABLE_MIMIC", "true")
    tasks = {task.task_id: task for task in load_direct_tasks(fake_direct, split="all")}

    assert tasks["direct-note-acs"].gold_diagnosis == "acs"
    assert tasks["direct-note-acs"].metadata["direct_pdd"] == "NSTEMI"
    assert tasks["direct-note-hf"].gold_diagnosis == "heart_failure"
    assert tasks["direct-note-hf"].metadata["direct_category"] == "Heart Failure"
    assert tasks["direct-note-hf"].metadata["label_leaked"] is True  # "Known heart failure"
    assert tasks["direct-note-acs"].metadata["label_leaked"] is False
    assert tasks["direct-note-ad"].gold_diagnosis is None
    assert tasks["direct-note-ad"].metadata["in_scope"] is False
    from datasets.adapters.direct import DIRECT_SUBCATEGORY_OVERRIDES, DIRECT_TO_PRIORIX

    assert DIRECT_TO_PRIORIX["Aortic Dissection"] == "aortic_dissection"  # catalog expansion 2026-11-28
    assert DIRECT_SUBCATEGORY_OVERRIDES["COPD Asthma"] == "copd_exacerbation"
    assert "Chief Complaint: Chest pain" in tasks["direct-note-acs"].prompt


def test_split_is_deterministic_and_filters(fake_direct, monkeypatch):
    monkeypatch.setenv("PRIORI_ENABLE_MIMIC", "true")
    assert split_for("note-acs") == split_for("note-acs")
    dev = load_direct_tasks(fake_direct, split="dev")
    test = load_direct_tasks(fake_direct, split="test")
    assert len(dev) + len(test) == 3
    assert {task.split for task in dev} <= {"dev"} and {task.split for task in test} <= {"test"}


def test_label_leak_detection():
    assert label_leaked("Admitted with NSTEMI.", "acs")
    assert not label_leaked("Chest pressure with diaphoresis.", "acs")
    assert not label_leaked("anything", None)


def test_metric_definitions():
    assert multiclass_brier([("acs", 1.0)], "acs") == 0.0
    assert multiclass_brier([("pe", 1.0)], "acs") == 2.0  # wrong and certain; truth not considered
    assert math.isclose(multiclass_brier([("acs", 0.5), ("pe", 0.5)], "acs"), 0.5)
    # explicit unlisted class: truth outside the catalog
    assert multiclass_brier([("acs", 1.0)], None) == 2.0  # closed world, certain and wrong
    assert math.isclose(multiclass_brier([("acs", 0.1)], None, unlisted=0.9), 0.02)
    assert math.isclose(multiclass_brier([("acs", 0.6)], "acs", unlisted=0.4), 0.32)
    assert expected_calibration_error([0.9, 0.9], [True, True]) == pytest.approx(0.1)
    assert expected_calibration_error([], []) is None


def test_end_to_end_offline_run(fake_direct, monkeypatch):
    monkeypatch.setenv("PRIORI_ENABLE_MIMIC", "true")
    records = run_tasks(load_direct_tasks(fake_direct, split="all"))
    summary = summarize(records)

    assert summary["n_cases"] == 3 and summary["n_errors"] == 0
    assert summary["in_scope"]["n"] == 2 and summary["out_of_scope"]["n"] == 1
    assert all("prompt" not in record for record in records)  # outputs never carry note text
    acs = next(record for record in records if record["task_id"] == "direct-note-acs")
    assert acs["top1"] == "acs" and acs["gold_considered"]
