"""Tests for the SDBench adapter. Synthetic records only; no credentialed data is read."""

from __future__ import annotations

import json

import pytest

from datasets.adapters.direct import DirectAccessError
from datasets.adapters.sdbench import load_sdbench_tasks, map_diagnosis
from eval.diagnostic_eval import run_tasks, summarize


@pytest.mark.parametrize(
    ("diagnosis", "expected"),
    [
        ("Anterior STEMI due to thrombotic LAD occlusion", ("acs", "in_scope")),
        ("Type 2 myocardial infarction (demand ischemia) secondary to severe anemia", ("acs", "ambiguous")),
        ("NSTEMI with acute decompensated heart failure", ("acs", "in_scope")),  # earliest match is principal
        ("Bilateral submassive pulmonary emboli", ("pe", "in_scope")),
        ("Acute on chronic systolic heart failure exacerbation", ("heart_failure", "in_scope")),
        ("Cardiogenic shock secondary to ascending aortic aneurysm complication", (None, "out_of_scope")),
        ("Community-acquired pneumonia with parapneumonic effusion", ("pneumonia", "in_scope")),
        ("Acute eosinophilic pneumonia", (None, "out_of_scope")),
        ("Peptic ulcer disease with acute upper gastrointestinal bleeding", ("upper_gi_bleed", "in_scope")),
        ("Sigmoid colon mass with gastrointestinal hemorrhage", ("upper_gi_bleed", "ambiguous")),
        ("E. coli urosepsis", ("pyelonephritis_urosepsis", "in_scope")),
        ("Hepatic encephalopathy", ("metabolic_encephalopathy", "in_scope")),
        ("Primary polydipsia-induced hyponatremia", (None, "ambiguous")),
        ("Heroin overdose with respiratory depression", (None, "ambiguous")),
        ("Serotonin toxicity", ("iatrogenic_medication_toxicity", "in_scope")),
        ("Lyme meningitis", ("bacterial_meningitis", "ambiguous")),
        ("Acute ischemic stroke of the left MCA territory", ("stroke", "in_scope")),
        ("Relapsing multiple sclerosis flare", (None, "out_of_scope")),
        ("Duodenal ulcer", ("peptic_ulcer_gastritis", "in_scope")),
        ("Type 2 NSTEMI secondary to anemia", ("acs", "ambiguous")),
    ],
)
def test_map_diagnosis(diagnosis, expected):
    assert map_diagnosis(diagnosis) == expected


@pytest.fixture()
def fake_sdbench(tmp_path):
    records = [
        {"case_id": "c1", "final_diagnosis": "Non-ST elevation myocardial infarction", "case_sets": ["train"],
         "case_summary": "A 66-year-old man presents with crushing chest pressure and diaphoresis.",
         "full_text": "synthetic", "tests": [{"name": "Troponin"}], "estimated_clinician_visits": 2},
        {"case_id": "c2", "final_diagnosis": "Relapsing multiple sclerosis flare", "case_sets": ["validation"],
         "case_summary": "A 71-year-old woman presents with sudden right-sided weakness.",
         "full_text": "synthetic", "tests": [], "estimated_clinician_visits": 1},
        {"case_id": "c3", "final_diagnosis": "Sigmoid colon mass with gastrointestinal hemorrhage", "case_sets": ["test"],
         "case_summary": "A 80-year-old woman presents with fatigue.",
         "full_text": "synthetic", "tests": [], "estimated_clinician_visits": 1},
    ]
    path = tmp_path / "sdbench" / "dataset.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_requires_opt_in(fake_sdbench, monkeypatch):
    monkeypatch.delenv("PRIORI_ENABLE_MIMIC", raising=False)
    with pytest.raises(DirectAccessError):
        load_sdbench_tasks(fake_sdbench)


def test_split_groups_and_labels(fake_sdbench, monkeypatch):
    monkeypatch.setenv("PRIORI_ENABLE_MIMIC", "true")
    assert [t.task_id for t in load_sdbench_tasks(fake_sdbench.parent, split="train")] == ["sdbench-c1"]
    published = {t.task_id: t for t in load_sdbench_tasks(fake_sdbench, split="published")}
    assert set(published) == {"sdbench-c2", "sdbench-c3"}
    assert published["sdbench-c2"].metadata["label_status"] == "out_of_scope"
    assert published["sdbench-c3"].metadata["label_status"] == "ambiguous"
    assert published["sdbench-c3"].gold_diagnosis is None
    with pytest.raises(ValueError):
        load_sdbench_tasks(fake_sdbench, split="dev")


def test_ambiguous_cases_are_excluded_from_scoring(fake_sdbench, monkeypatch):
    monkeypatch.setenv("PRIORI_ENABLE_MIMIC", "true")
    summary = summarize(run_tasks(load_sdbench_tasks(fake_sdbench, split="all")))
    assert summary["n_cases"] == 3
    assert summary["n_ambiguous_excluded"] == 1
    assert summary["in_scope"]["n"] == 1 and summary["out_of_scope"]["n"] == 1
