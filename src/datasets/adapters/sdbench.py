"""MIMIC-IV-Ext-SDBench adapter (credentialed, local-only).

SDBench (Nori et al., Science 2026; PhysioNet 10.13026/xdmx-ty42) has 488 MIMIC-IV ED-admission cases, each with a
short diagnosis-free opening vignette (``case_summary``), the de-identified discharge summary (``full_text``), the
free-text principal diagnosis, the tests actually performed, and a split (train / validation / test). Published
SDBench results use validation + test; train is unused in the paper, so it is our development split.

This adapter maps the free-text diagnosis onto PRIORI-X's disease slugs with explicit, reviewable rules. Each case
gets a ``label_status``:
- ``in_scope``      the principal diagnosis is one of the engine's hypotheses (gold = that slug)
- ``out_of_scope``  the engine has no hypothesis for it (humility test)
- ``ambiguous``     a judgment call (e.g. type-2 MI vs ACS, lower vs upper GI bleed); excluded from scoring

Data-handling rules (PhysioNet DUA): opt-in via ``PRIORI_ENABLE_MIMIC=true``; read from a local path; text goes
only into the offline engine, never to a third-party LLM API.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from datasets.adapters.direct import DirectAccessError, label_leaked
from priorix_tasks.common import BenchmarkTask

# Ordered (slug, include pattern). The earliest match in the diagnosis string is taken as the principal one.
INCLUDE_RULES: tuple[tuple[str, str], ...] = (
    ("acs", r"\b(nstemi|stemi|myocardial infarction|acute coronary|unstable angina)\b"),
    ("pe", r"pulmonary embol"),
    ("heart_failure", r"heart failure|\bchf\b|cardiogenic shock"),
    ("pneumonia", r"pneumonia"),
    ("upper_gi_bleed", r"(gi|gastrointestinal) (bleed|hemorrhage)|ulcer.*bleed|variceal (hemorrhage|bleed)|hematemesis|melena"),
    ("bacterial_meningitis", r"meningitis"),
    ("hsv_encephalitis", r"\bhsv\b.*encephalitis|herpes.*encephalitis"),
    ("pyelonephritis_urosepsis", r"pyelonephritis|urosepsis|urinary tract infection"),
    ("urinary_obstruction", r"obstructive uropathy|hydronephrosis|urinary retention"),
    ("metabolic_encephalopathy", r"(metabolic|hepatic|toxic)[- ]?(metabolic )?encephalopathy"),
    ("iatrogenic_medication_toxicity", r"toxicity|adverse drug"),
)

from evidence.catalog_expansion import SDBENCH_INCLUDE_RULES as _EXP_RULES  # noqa: E402

INCLUDE_RULES = INCLUDE_RULES + _EXP_RULES

# Patterns that make an otherwise-matching diagnosis a judgment call. Reviewed by a clinician before use.
AMBIGUOUS_RULES: dict[str, tuple[str, ...]] = {
    "acs": (r"demand ischemia", r"type 2"),
    "upper_gi_bleed": (r"sigmoid|colon|colitis|crohn|small bowel|arteriovenous|vascular ectasia|iron deficiency",),
    "pneumonia": (r"^seizure",),
    "pe": (r"^malnutrition",),
    "pyelonephritis_urosepsis": (r"c\. difficile|cellulitis",),
    "bacterial_meningitis": (r"lyme|viral|aseptic",),
}

# Diagnoses that match an include pattern but are clinically a different entity: out of scope, not ambiguous.
OUT_OF_SCOPE_OVERRIDES: tuple[str, ...] = (
    r"eosinophilic pneumonia",
    r"aortic aneurysm",
    r"^anoxic brain injury",
)

# No hypothesis matches, but a near-miss call would be reasonable: isolated electrolyte disorders (not "metabolic
# encephalopathy" unless named) and illicit-drug overdoses (adjacent to, but not, iatrogenic medication toxicity).
AMBIGUOUS_WITHOUT_MATCH: tuple[str, ...] = (r"hyponatremia", r"overdose")

SPLIT_GROUPS: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "validation": ("validation",),
    "test": ("test",),
    "published": ("validation", "test"),
    "all": ("train", "validation", "test"),
}


def map_diagnosis(final_diagnosis: str) -> tuple[str | None, str]:
    """Return (gold_slug, label_status) for an SDBench free-text diagnosis."""
    lowered = final_diagnosis.lower().strip()
    if any(re.search(pattern, lowered) for pattern in OUT_OF_SCOPE_OVERRIDES):
        return None, "out_of_scope"
    matches = sorted(
        (match.start(), slug)
        for slug, pattern in INCLUDE_RULES
        for match in [re.search(pattern, lowered)]
        if match
    )
    if not matches:
        if any(re.search(pattern, lowered) for pattern in AMBIGUOUS_WITHOUT_MATCH):
            return None, "ambiguous"
        return None, "out_of_scope"
    slug = matches[0][1]
    if any(re.search(pattern, lowered) for pattern in AMBIGUOUS_RULES.get(slug, ())):
        return slug, "ambiguous"
    return slug, "in_scope"


def _require_opt_in() -> None:
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise DirectAccessError(
            "SDBench is credentialed MIMIC-derived data. Set PRIORI_ENABLE_MIMIC=true to opt in."
        )


def resolve_sdbench_file(root: str | Path | None = None) -> Path:
    candidate = Path(root or os.getenv("PRIORI_SDBENCH_PATH", ""))
    if candidate.is_file():
        return candidate
    if str(candidate) and candidate.is_dir():
        found = sorted(candidate.rglob("dataset.json"))
        if found:
            return found[0]
    raise FileNotFoundError("SDBench dataset.json not found. Pass --root or set PRIORI_SDBENCH_PATH.")


def load_sdbench_tasks(root: str | Path | None = None, split: str = "train") -> list[BenchmarkTask]:
    """Load SDBench opening vignettes as diagnosis tasks.

    ``split``: train (our dev set), validation, test, published (validation+test, as in the paper), or all.
    """
    _require_opt_in()
    if split not in SPLIT_GROUPS:
        raise ValueError(f"Unknown SDBench split {split!r}; choose from {sorted(SPLIT_GROUPS)}")
    wanted = set(SPLIT_GROUPS[split])
    records = json.loads(resolve_sdbench_file(root).read_text(encoding="utf-8"))
    tasks: list[BenchmarkTask] = []
    for record in records:
        case_sets = record.get("case_sets") or []
        case_split = next((name for name in case_sets if name in SPLIT_GROUPS["all"]), "unknown")
        if case_split not in wanted:
            continue
        gold_slug, status = map_diagnosis(str(record.get("final_diagnosis", "")))
        prompt = str(record.get("case_summary", "")).strip()
        tasks.append(
            BenchmarkTask(
                task_id=f"sdbench-{record['case_id']}",
                source_dataset="mimic_iv_ext_sdbench",
                split=case_split,
                task_type="diagnosis_open",
                prompt=prompt,
                gold_diagnosis=gold_slug if status == "in_scope" else None,
                metadata={
                    "credential_gated": True,
                    "category": gold_slug if status == "in_scope" else status,
                    "label_status": status,
                    "in_scope": status == "in_scope",
                    "label_leaked": label_leaked(prompt, gold_slug if status == "in_scope" else None),
                    "n_actual_tests": len(record.get("tests") or []),
                    "estimated_clinician_visits": record.get("estimated_clinician_visits"),
                },
            )
        )
    return tasks
