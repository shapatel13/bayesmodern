"""Test prices grounded in a public hospital chargemaster, priced the way SDBench prices them.

SDBench (Nori et al., Science 2026; github.com/microsoft/sdbench) prices each ordered test as the median
"Gross Charge" of its CPT code(s) in the Kaiser Permanente Washington Central Hospital standard-charges file
(published under the CMS Hospital Price Transparency rule, 45 CFR 180), and charges $300 per clinician visit,
with visits = information-gathering rounds + 1.

This module:
- maps each PRIORI-X test to explicit CPT codes and quantities (deterministic and reviewable, no LLM),
- maps common real-world test names (SDBench's per-case ``tests`` list) to CPT codes by keyword, so the
  clinicians' actual workup can be priced on the same scale; unmapped names are reported, never guessed,
- reads prices from a small committed snapshot (``data/kp_wa_cpt_prices.json``) built from the chargemaster by
  ``scripts/build_price_snapshot.py``, so runtime and tests don't need the 1.3 MB spreadsheet.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CLINICIAN_VISIT_COST = 300.0
SNAPSHOT_PATH = Path(__file__).parent / "data" / "kp_wa_cpt_prices.json"

# PRIORI-X test slug -> [(CPT, quantity)]. Quantities follow standard practice (e.g. two blood-culture sets).
PRIORIX_TEST_CPTS: dict[str, tuple[tuple[str, int], ...]] = {
    "ecg": (("93005", 1),),
    "hs_troponin": (("84484", 1),),
    "d_dimer": (("85379", 1),),
    "cta_pe": (("71275", 1),),
    "cxr": (("71046", 1),),
    "bnp": (("83880", 1),),
    "cbc": (("85025", 1),),
    "pt_inr": (("85610", 1),),
    "type_screen": (("86900", 1), ("86901", 1), ("86850", 1)),
    "upper_endoscopy": (("43235", 1),),
    "bedside_echo": (("93308", 1),),          # limited TTE
    "plr_lvot_vti": (("93308", 1),),          # performed as a limited echo
    "repeat_hemoglobin": (("85018", 1),),
    "repeat_hsv_pcr_csf": (("87529", 1),),
    "csf_autoimmune_panel": (("86255", 8),),  # send-out panel billed per antibody; 8 is a typical panel size
    "repeat_creatinine": (("82565", 1),),
    "lumbar_puncture": (("62270", 1), ("89050", 1), ("84157", 1), ("82945", 1)),  # tap + cell count/protein/glucose
    "blood_cultures": (("87040", 2),),
    "urinalysis": (("81001", 1),),
    "renal_bladder_ultrasound": (("76770", 1),),
    "basic_metabolic_panel": (("80048", 1),),
}

# Real-world test names (as written in SDBench's per-case test lists) -> CPT codes. Ordered; first match wins.
ACTUAL_TEST_PATTERNS: tuple[tuple[str, tuple[tuple[str, int], ...]], ...] = (
    (r"\bcta\b.*(chest|pulmonary)|ct angiogra.*(chest|pulmonary)|ctpa|pe protocol", (("71275", 1),)),
    (r"\bcta\b.*(head|neck)|ct angiogra.*(head|neck)", (("70496", 1), ("70498", 1))),
    (r"\bct\b.*(abd|abdomen|pelvis|a/p)", (("74177", 1),)),
    (r"\bct\b.*(head|brain)|(head|brain).*\bct\b|\bnchct\b", (("70450", 1),)),
    (r"\bct\b.*(c-?spine|cervical)", (("72125", 1),)),
    (r"\bct\b.*chest", (("71260", 1),)),
    (r"\bmrcp\b", (("74183", 1),)),
    (r"\bmri\b.*(brain|head)|(brain|head).*\bmri\b", (("70553", 1),)),
    (r"\bercp\b", (("43260", 1),)),
    (r"\beeg\b|electroencephalogra", (("95816", 1),)),
    (r"\bkub\b|abdominal x-?ray", (("74018", 1),)),
    (r"(chest x-?ray|\bcxr\b|chest radiograph)", (("71046", 1),)),
    (r"(transthoracic echo|\btte\b|echocardiogram)", (("93306", 1),)),
    (r"(transesophageal|\btee\b)", (("93312", 1),)),
    (r"(electrocardiogram|\bekg\b|\becg\b)", (("93005", 1),)),
    (r"(renal|kidney|retroperitoneal).*(ultrasound|\bus\b|u/s)", (("76770", 1),)),
    (r"(right upper quadrant|\bruq\b|abdominal|liver|gallbladder).*(ultrasound|\bus\b|u/s)", (("76705", 1),)),
    (r"(lower extremity|leg|venous).*(ultrasound|doppler|duplex)", (("93971", 1),)),
    (r"(egd|upper endoscopy|esophagogastroduodenoscopy)", (("43235", 1),)),
    (r"colonoscopy", (("45378", 1),)),
    (r"(lumbar puncture|spinal tap)", (("62270", 1),)),
    (r"cardiac cath|coronary angiogra|left heart cath", (("93458", 1),)),
    (r"blood culture", (("87040", 1),)),
    (r"urine culture", (("87086", 1),)),
    (r"(urinalysis|\bua\b)", (("81001", 1),)),
    (r"(cbc|complete blood count|hemogram)", (("85025", 1),)),
    (r"(basic metabolic|\bbmp\b|chem ?7)", (("80048", 1),)),
    (r"(comprehensive metabolic|\bcmp\b)", (("80053", 1),)),
    (r"(liver function|hepatic (function )?panel|\blfts?\b)", (("80076", 1),)),
    (r"(troponin|ctropnt)", (("84484", 1),)),
    (r"(probnp|\bbnp\b|natriuretic)", (("83880", 1),)),
    (r"c-reactive|\bcrp\b", (("86140", 1),)),
    (r"reticulocyte", (("85045", 1),)),
    (r"haptoglobin", (("83010", 1),)),
    (r"\bhiv\b", (("87389", 1),)),
    (r"\besr\b|sedimentation", (("85652", 1),)),
    (r"pregnan|\bucg\b|\bhcg\b", (("81025", 1),)),
    (r"tox(icology)? screen|drug screen", (("80307", 1),)),
    (r"osmolality", (("83930", 1),)),
    (r"mrsa screen", (("87641", 1),)),
    (r"legionella", (("87899", 1),)),
    (r"vancomycin (trough|level)", (("80202", 1),)),
    (r"d-?dimer", (("85379", 1),)),
    (r"(\bptt\b|partial thromboplastin)", (("85730", 1),)),
    (r"(\binr\b|prothrombin time|\bpt\b)", (("85610", 1),)),
    (r"lactate|lactic acid", (("83605", 1),)),
    (r"lipase", (("83690", 1),)),
    (r"\btsh\b|thyroid stimulating", (("84443", 1),)),
    (r"lipid panel|cholesterol", (("80061", 1),)),
    (r"(hemoglobin a1c|\ba1c\b|hba1c)", (("83036", 1),)),
    (r"magnesium", (("83735", 1),)),
    (r"phosph", (("84100", 1),)),
    (r"(type and screen|type & screen|blood type)", (("86900", 1), ("86901", 1), ("86850", 1))),
    (r"(arterial blood gas|\babg\b|blood gas)", (("82803", 1),)),
    (r"(procalcitonin)", (("84145", 1),)),
    (r"(ferritin)", (("82728", 1),)),
    (r"(creatinine|\bcreat\b)", (("82565", 1),)),
    (r"(hemoglobin|\bhgb\b|hematocrit)", (("85018", 1),)),
    (r"(influenza|flu|covid|sars-cov-2|respiratory viral)", (("87635", 1),)),
)
_COMPILED_ACTUAL = tuple((re.compile(pattern), cpts) for pattern, cpts in ACTUAL_TEST_PATTERNS)


@dataclass(frozen=True)
class PriceSnapshot:
    prices: dict[str, float]          # CPT -> median gross charge (USD)
    source: str
    source_last_modified: str | None

    def cpt_cost(self, cpts: tuple[tuple[str, int], ...]) -> float | None:
        total = 0.0
        for cpt, quantity in cpts:
            price = self.prices.get(cpt)
            if price is None:
                return None
            total += price * quantity
        return total

    def priorix_test_cost(self, slug: str) -> float | None:
        cpts = PRIORIX_TEST_CPTS.get(slug)
        return self.cpt_cost(cpts) if cpts else None

    def actual_test_cost(self, test_name: str) -> float | None:
        """Price a real-world test name; None when it maps to no CPT code here (reported, not guessed)."""
        lowered = test_name.lower()
        for pattern, cpts in _COMPILED_ACTUAL:
            if pattern.search(lowered):
                return self.cpt_cost(cpts)
        return None


def all_cpts() -> set[str]:
    codes = {cpt for cpts in PRIORIX_TEST_CPTS.values() for cpt, _ in cpts}
    codes |= {cpt for _, cpts in ACTUAL_TEST_PATTERNS for cpt, _ in cpts}
    return codes


@lru_cache(maxsize=1)
def default_price_snapshot(path: Path = SNAPSHOT_PATH) -> PriceSnapshot:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return PriceSnapshot(
        prices={cpt: float(price) for cpt, price in payload["median_gross_charge_by_cpt"].items()},
        source=payload["source"],
        source_last_modified=payload.get("source_last_modified"),
    )
