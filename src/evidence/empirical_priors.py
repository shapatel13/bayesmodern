"""Runtime lookup of empirical diagnosis priors P(dx | presenting complaint, age band, sex).

The table is built by ``scripts/build_ed_priors.py`` from MIMIC-IV-ED admissions (benchmark patients excluded)
and backs off from the most specific cell with enough data to coarser ones:
complaint x age band x sex -> complaint x sex -> complaint -> overall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from evidence.complaints import Presentation

PRIORS_PATH = Path(__file__).parent / "data" / "priors_mimic_ed_admitted.json"
PRIOR_FLOOR = 5e-4  # keeps rare-but-possible diagnoses updatable by strong evidence


def age_band(age_years: int | None) -> str | None:
    if age_years is None or age_years < 18:
        return None
    if age_years < 40:
        return "18-39"
    if age_years < 65:
        return "40-64"
    if age_years < 80:
        return "65-79"
    return "80+"


@dataclass(frozen=True)
class PriorLookup:
    probabilities: dict[str, float]
    level: str
    cell: str
    n: int
    presentation: Presentation
    source: str = field(default="MIMIC-IV-ED admitted stays")

    @property
    def unlisted(self) -> float:
        return self.probabilities.get("other", 0.0)

    def describe(self) -> str:
        return f"{self.source}: {self.level} [{self.cell}] n={self.n}"


class EmpiricalPriorModel:
    def __init__(self, payload: dict):
        self.payload = payload
        self.table: dict[str, dict[str, dict]] = payload["table"]
        self.classes: tuple[str, ...] = tuple(payload["classes"])

    @classmethod
    def from_file(cls, path: Path = PRIORS_PATH) -> "EmpiricalPriorModel":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def lookup(self, presentation: Presentation) -> PriorLookup:
        """Prior for the presentation; with two presenting complaints, an equal mixture of the two cells.

        The table was built on each ED stay's primary complaint, so a two-complaint presentation is approximated
        as belonging to either complaint population: P(dx) = mean over complaints of P(dx | complaint, age, sex).
        """
        complaints = presentation.complaints
        if len(complaints) == 1:
            return self._lookup_one(presentation)
        parts = [self._lookup_one(Presentation(c, presentation.age_years, presentation.sex)) for c in complaints]
        classes = set().union(*(part.probabilities for part in parts))
        mixed = {slug: sum(part.probabilities.get(slug, 0.0) for part in parts) / len(parts) for slug in classes}
        return PriorLookup(
            probabilities=mixed,
            level="mixture(" + ", ".join(part.level for part in parts) + ")",
            cell=" + ".join(part.cell for part in parts),
            n=min(part.n for part in parts),
            presentation=presentation,
        )

    def _lookup_one(self, presentation: Presentation) -> PriorLookup:
        band = age_band(presentation.age_years)
        candidates = []
        if band and presentation.sex:
            candidates.append(("complaint_age_sex", f"{presentation.complaint}|{band}|{presentation.sex}"))
        if presentation.sex:
            candidates.append(("complaint_sex", f"{presentation.complaint}|{presentation.sex}"))
        candidates.append(("complaint", presentation.complaint))
        candidates.append(("overall", "*"))
        for level, key in candidates:
            cell = self.table.get(level, {}).get(key)
            if cell:
                return PriorLookup(
                    probabilities={slug: float(value) for slug, value in cell["p"].items()},
                    level=level,
                    cell=key,
                    n=int(cell["n"]),
                    presentation=presentation,
                )
        raise LookupError("Prior table has no overall cell.")


@lru_cache(maxsize=1)
def default_prior_model() -> EmpiricalPriorModel:
    return EmpiricalPriorModel.from_file()
