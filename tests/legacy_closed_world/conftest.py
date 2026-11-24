"""Legacy closed-world suite: the pre-Dec-2 goldens, run with PRIORI_CLOSED_WORLD_LEGACY=true.

Closed-world mode (hand-set priors, no unlisted class, heuristic multipliers on, no family damping) is kept as a
legacy mode; these copies of the probability- and ranking-specific goldens must keep passing unchanged.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _closed_world_legacy(monkeypatch):
    monkeypatch.setenv("PRIORI_CLOSED_WORLD_LEGACY", "true")
