"""T4: actual-workup test vocabulary in SDBench and how much of it is priced (aggregates only).

Prints test names that occur >= MIN_SHOWN times (with mapping status); rarer names are counted but never shown,
per the project's data rules. Reports the share of test instances priced, unpriced, and non-billable.

    PRIORI_ENABLE_MIMIC=true python scripts/t4_workup_vocabulary.py --root <SDBench folder> [--out docs/T4_workup_vocabulary.md]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets.adapters.sdbench import resolve_sdbench_file  # noqa: E402
from eval.sequential_eval import NON_BILLABLE  # noqa: E402
from evidence.pricing import default_price_snapshot  # noqa: E402

MIN_SHOWN = 30


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=str(ROOT / "docs" / "T4_workup_vocabulary.md"))
    args = parser.parse_args(argv)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("Set PRIORI_ENABLE_MIMIC=true (credentialed data).")
    prices = default_price_snapshot()
    names = Counter(t["name"].strip().lower()
                    for record in json.loads(resolve_sdbench_file(args.root).read_text(encoding="utf-8"))
                    for t in record.get("tests") or [])
    total = sum(names.values())
    non_billable = sum(n for name, n in names.items() if any(k in name for k in NON_BILLABLE))
    priced = sum(n for name, n in names.items()
                 if not any(k in name for k in NON_BILLABLE) and prices.actual_test_cost(name) is not None)
    unpriced = total - non_billable - priced
    shown = [(name, n, prices.actual_test_cost(name)) for name, n in names.most_common() if n >= MIN_SHOWN]
    hidden = len(names) - len(shown)
    lines = ["# T4: actual-workup vocabulary (SDBench, all splits; aggregates only)", "",
             f"Test instances: {total}; distinct names: {len(names)}.", "",
             f"- priced (keyword -> CPT -> chargemaster): {priced} ({priced / total:.1%})",
             f"- unpriced billable: {unpriced} ({unpriced / total:.1%})",
             f"- non-billable / aggregate items (telemetry, NIHSS, 'admission labs', ...): {non_billable} "
             f"({non_billable / total:.1%})", "",
             "The unpriced share of total *cost* is unknowable without prices; the actual-workup cost is therefore "
             "reported as a lower bound.", "",
             f"## Names with n >= {MIN_SHOWN} ({len(shown)} shown; {hidden} rarer names counted but not shown)", "",
             "| test name | n | priced at |", "|---|---|---|"]
    lines += [f"| {name} | {n} | {'unpriced' if cost is None else f'${cost:,.2f}'} |" for name, n, cost in shown]
    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
