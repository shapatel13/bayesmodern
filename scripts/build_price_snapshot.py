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

from evidence.pricing import PRIORIX_TEST_CPTS, SNAPSHOT_PATH, all_cpts  # noqa: E402

TEST_PRICES_PATH = ROOT / "src" / "evidence" / "data" / "test_prices_kpwa.json"

DEFAULT_XLSX = ROOT / "data" / "external" / "910511770-central-hospital-standard-charges-wa-en.xlsx"
SOURCE_URL = (
    "https://healthy.kaiserpermanente.org/content/dam/kporg/final/documents/health-plan-documents/"
    "coverage-information/910511770-central-hospital-standard-charges-wa-en.xlsx"
)


def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    parser.add_argument("--source-last-modified", default="2026-11-20", help="Last-Modified of the downloaded file")
    parser.add_argument("--retrieved", default="2026-11-24", help="date the file was downloaded")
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

    import hashlib

    sha256 = hashlib.sha256(Path(args.xlsx).read_bytes()).hexdigest()
    descriptions = {cpt: str(frame[frame["cpt"] == cpt]["Procedure Name"].iloc[0]).strip()
                    for cpt in prices}
    tests = {}
    for slug, cpts in PRIORIX_TEST_CPTS.items():
        lines = [{"cpt": cpt, "quantity": qty, "matched_description": descriptions.get(cpt),
                  "unit_price_usd": prices.get(cpt)} for cpt, qty in cpts]
        unmatched = [line["cpt"] for line in lines if line["unit_price_usd"] is None]
        tests[slug] = {
            "cpt_lines": lines,
            "price_usd": None if unmatched else round(sum(l["unit_price_usd"] * l["quantity"] for l in lines), 2),
            "match_method": "manual_cpt",  # CPT codes assigned by hand per test, then priced by exact CPT lookup
            "unmatched": unmatched,
            "provenance": "sourced",
        }
    TEST_PRICES_PATH.write_text(json.dumps({
        "source": payload["source"],
        "source_url": SOURCE_URL,
        "source_file_sha256": sha256,
        "source_last_modified": args.source_last_modified,
        "retrieved": args.retrieved,
        "price_statistic": "median Gross Charge across chargemaster rows with the CPT code (as SDBench)",
        "clinician_visit_cost_usd": 300,
        "visit_convention": "visits = information-gathering rounds + 1 (opening encounter charged), per SDBench "
                            "harness (sdbench/harness/harness.py: num_rounds_for_cost = num_test_rounds + 1)",
        "tests": tests,
    }, indent=1), encoding="utf-8")
    print(f"wrote {os.path.relpath(TEST_PRICES_PATH, ROOT)}; sha256 {sha256[:16]}...; "
          f"unmatched tests: {[s for s, v in tests.items() if v['unmatched']]}")
    print(f"wrote {os.path.relpath(SNAPSHOT_PATH, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
