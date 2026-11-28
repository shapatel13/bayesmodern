"""MIMIC-IV-Ext-DiReCT adapter (credentialed, local-only).

DiReCT (PhysioNet, 10.13026/yf96-kc87) is 511 MIMIC-IV discharge summaries with physician-annotated
diagnostic reasoning. Each note's JSON holds six input sections plus annotation nodes; the folder path
encodes the disease category and the primary discharge diagnosis (PDD).

Data-handling rules (PhysioNet DUA):
- Opt-in only: requires ``PRIORI_ENABLE_MIMIC=true``.
- The dataset is read from a local path and never copied into the repo.
- Note text goes only into the offline engine. Never send it to a third-party LLM API.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from priorix_tasks.common import BenchmarkTask

# DiReCT category -> PRIORI-X disease slug. Categories not listed here are out of scope: the engine has
# no hypothesis for them, so they test whether it stays humble rather than whether it is accurate.
DIRECT_TO_PRIORIX: dict[str, str] = {
    "Acute Coronary Syndrome": "acs",
    "Pulmonary Embolism": "pe",
    "Heart Failure": "heart_failure",
    "Pneumonia": "pneumonia",
    "Upper Gastrointestinal Bleeding": "upper_gi_bleed",
}

# Terms whose presence in the input text means the label is stated rather than inferred (common in
# discharge-summary HPIs, which often narrate the ED workup). Used to stratify results, not to filter.
LABEL_LEAK_TERMS: dict[str, tuple[str, ...]] = {
    "acs": ("nstemi", "stemi", "unstable angina", "acute coronary syndrome", " acs"),
    "pe": ("pulmonary embol", " pe ", "saddle embol"),
    "heart_failure": ("heart failure", "chf", "hfref", "hfpef"),
    "pneumonia": ("pneumonia", " pna"),
    "upper_gi_bleed": ("gi bleed", "gastrointestinal bleed", "ugib", "upper gi bleed"),
}

from evidence.catalog_expansion import DIRECT_CATEGORIES as _EXP_CATEGORIES  # noqa: E402
from evidence.catalog_expansion import DIRECT_SUBCATEGORY_OVERRIDES  # noqa: E402,F401
from evidence.catalog_expansion import LABEL_LEAK_TERMS as _EXP_LEAK  # noqa: E402

DIRECT_TO_PRIORIX.update(_EXP_CATEGORIES)
LABEL_LEAK_TERMS.update(_EXP_LEAK)

# input1..input6 in DiReCT note order (per the dataset README: Chief Complaint .. Pertinent Results).
SECTION_LABELS: tuple[str, ...] = (
    "Chief Complaint",
    "History of Present Illness",
    "Past Medical History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
)

DEV_FRACTION_PERCENT = 30  # deterministic hash split: ~30% dev for development, ~70% held-out test


class DirectAccessError(PermissionError):
    """Raised when DiReCT is requested without the credentialed-data opt-in."""


def _require_opt_in() -> None:
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise DirectAccessError(
            "DiReCT is credentialed MIMIC-derived data. Set PRIORI_ENABLE_MIMIC=true to opt in."
        )


def resolve_direct_root(root: str | Path | None = None) -> Path:
    candidate = Path(root or os.getenv("PRIORI_DIRECT_PATH", ""))
    if not str(candidate) or not candidate.exists():
        raise FileNotFoundError(
            "DiReCT root not found. Pass --root or set PRIORI_DIRECT_PATH to the folder containing samples/."
        )
    samples = candidate / "samples"
    return samples if samples.is_dir() else candidate


def split_for(note_id: str) -> str:
    bucket = int(hashlib.sha256(note_id.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if bucket < DEV_FRACTION_PERCENT else "test"


def _category_and_pdd(note_path: Path, samples_root: Path) -> tuple[str, str]:
    parts = note_path.relative_to(samples_root).parts[:-1]
    # Layouts seen: Finished/<Category>/<PDD>/x.json and Finished/<Category>/x.json (no PDD level).
    parts = tuple(part for part in parts if part != "Finished")
    if len(parts) >= 2:
        return parts[0], parts[1]
    if len(parts) == 1:
        return parts[0], parts[0]
    return "unknown", "unknown"


def build_prompt(note: dict[str, object]) -> str:
    sections = []
    for index, label in enumerate(SECTION_LABELS, start=1):
        text = str(note.get(f"input{index}") or "").strip()
        if text:
            sections.append(f"{label}: {text}")
    return "\n\n".join(sections)


def label_leaked(prompt: str, gold_slug: str | None) -> bool:
    if not gold_slug:
        return False
    lowered = f" {prompt.lower()} "
    return any(term in lowered for term in LABEL_LEAK_TERMS.get(gold_slug, ()))


def load_direct_tasks(root: str | Path | None = None, split: str = "all") -> list[BenchmarkTask]:
    """Load DiReCT notes as diagnosis tasks. ``split`` is 'dev', 'test' or 'all'."""
    _require_opt_in()
    samples_root = resolve_direct_root(root)
    tasks: list[BenchmarkTask] = []
    for note_path in sorted(samples_root.rglob("*.json")):
        note = json.loads(note_path.read_text(encoding="utf-8"))
        note_id = note_path.stem
        note_split = split_for(note_id)
        if split != "all" and note_split != split:
            continue
        category, pdd = _category_and_pdd(note_path, samples_root)
        gold_slug = DIRECT_SUBCATEGORY_OVERRIDES.get(pdd) or DIRECT_TO_PRIORIX.get(category)
        prompt = build_prompt(note)
        tasks.append(
            BenchmarkTask(
                task_id=f"direct-{note_id}",
                source_dataset="mimic_iv_ext_direct",
                split=note_split,
                task_type="diagnosis_open",
                prompt=prompt,
                gold_diagnosis=gold_slug,
                metadata={
                    "credential_gated": True,
                    "direct_category": category,
                    "direct_pdd": pdd,
                    "in_scope": gold_slug is not None,
                    "label_leaked": label_leaked(prompt, gold_slug),
                },
            )
        )
    return tasks
