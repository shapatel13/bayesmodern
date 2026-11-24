"""Build the committed CPT price snapshot from the Kaiser Permanente WA chargemaster.

Reads the sheet and columns SDBench's cost estimator reads ("Charge Description Master", four header rows,
median "Gross Charge" per CPT) and writes only the CPT codes PRIORI-X uses to ``src/evidence/data/
kp_wa_cpt_prices.json``. The chargemaster is public (CMS Hospital Price Transparency rule) and stays outside git.

    python scripts/build_price_snapshot.py [--xlsx artifacts/costing/910511770-central-hospital-standard-charges-wa-en.xlsx]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.pricing import SNAPSHOT_PATH, all_cpts  # noqa: E402

DEFAULT_XLSX = ROOT / "artifacts" / "costing" / "910511770-central-hospital-standard-charges-wa-en.xlsx"
SOURCE_URL = (
    "https://healthy.kaiserpermanente.org/content/dam/kporg/final/documents/health-plan-documents/"
    "coverage-information/910511770-central-hospital-standard-charges-wa-en.xlsx"
)


def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    parser.add_argument("--source-last-modified", default="2026-11-20", help="Last-Modified of the downloaded file")
    args = parser.parse_args(argv)

    frame = pd.read_excel(args.xlsx, sheet_name="Charge Description Master", skiprows=4)
    frame.columns = frame.columns.str.strip()
    frame = frame.dropna(subset=["Procedure Name"])
    frame["cpt"] = frame["Procedure Code (CPT / HCPCS)"].astype(str).str.strip()
    frame["gross"] = pd.to_numeric(frame["Gross Charge"], errors="coerce")
    frame = frame[frame["gross"] > 0]

    wanted = sorted(all_cpts())
    prices = {}
    missing = []
    for cpt in wanted:
        rows = frame[frame["cpt"] == cpt]
        if len(rows):
            prices[cpt] = round(float(rows["gross"].median()), 2)
        else:
            missing.append(cpt)
    payload = {
        "source": "Kaiser Permanente Washington Central Hospital standard charges (CMS price transparency), "
                  "median Gross Charge per CPT, as used by SDBench",
        "source_url": SOURCE_URL,
        "source_last_modified": args.source_last_modified,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clinician_visit_cost_usd": 300,
        "median_gross_charge_by_cpt": prices,
        "cpts_not_in_chargemaster": missing,
    }
    SNAPSHOT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"priced {len(prices)} CPT codes; missing: {missing}")
    print(f"wrote {os.path.relpath(SNAPSHOT_PATH, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
