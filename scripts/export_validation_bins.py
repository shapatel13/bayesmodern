"""Export held-out calibration bins (aggregates only, bins with n < 30 dropped) for the demo's validation view.

    python scripts/export_validation_bins.py
Reads the frozen Dec 2 held-out run outputs locally; writes only bin counts and rates. No held-out run is repeated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval.stats import all_class_pairs, ece, reliability  # noqa: E402
from t13_figures import CLASSES, _cases  # noqa: E402

RUNS = ROOT / "artifacts" / "evals" / "credentialed" / "heldout_dec2"
OUT = ROOT / "apps" / "research_console" / "data" / "validation_bins.json"
MIN_CELL = 30


def main() -> None:
    result = {"source": "Dec 2 held-out runs (tag dec2-freeze), re-aggregated; bins with n < 30 omitted", "sets": {}}
    for dataset in ("direct", "sdbench"):
        for world in ("closed", "open"):
            cases = _cases(str(RUNS / f"{dataset}_{world}"))
            pairs = all_class_pairs(cases, CLASSES)
            bins = [{k: round(b[k], 4) if isinstance(b[k], float) else b[k]
                     for k in ("low", "high", "n", "mean_predicted", "observed", "ci_low", "ci_high")}
                    for b in reliability(pairs) if b["n"] >= MIN_CELL]
            result["sets"][f"{dataset}_{world}"] = {"n_cases": len(cases), "ece": round(ece(pairs), 4), "bins": bins}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: (v["n_cases"], v["ece"], len(v["bins"])) for k, v in result["sets"].items()})


if __name__ == "__main__":
    main()
