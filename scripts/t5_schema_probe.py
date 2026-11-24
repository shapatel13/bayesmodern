"""T5: schema probe for SDBench case records. Prints key paths, types and counts only, never values.

Section and report-subsection header names are structural labels; only those seen in >= MIN_SHOWN records are shown.

    PRIORI_ENABLE_MIMIC=true python scripts/t5_schema_probe.py --root <SDBench folder>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets.adapters.sdbench import resolve_sdbench_file  # noqa: E402
from sequential.gatekeeper import IMAGING_CONTEXT_HEADERS, split_sections  # noqa: E402

MIN_SHOWN = 30


def type_name(value) -> str:
    return type(value).__name__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default=str(ROOT / "docs" / "T5_schema.md"))
    args = parser.parse_args(argv)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("Set PRIORI_ENABLE_MIMIC=true (credentialed data).")
    records = json.loads(resolve_sdbench_file(args.root).read_text(encoding="utf-8"))
    keys, types, test_keys, splits, sections, report_headers = Counter(), {}, Counter(), Counter(), Counter(), Counter()
    for record in records:
        for key, value in record.items():
            keys[key] += 1
            types.setdefault(key, Counter())[type_name(value)] += 1
        for test in record.get("tests") or []:
            for key in test:
                test_keys[key] += 1
        for name in record.get("case_sets") or []:
            splits[name] += 1
        parsed = split_sections(str(record.get("full_text", "")))
        for name in parsed:
            sections[name] += 1
        results = parsed.get("Pertinent Results", "")
        for header in set(re.findall(r"(?m)^\s*([A-Z][A-Z /]{2,30}):", results)):
            report_headers[header.strip()] += 1
    lines = ["# T5: SDBench schema probe (key paths, types, counts; no values)", "",
             f"Records: {len(records)}", "", "## Top-level keys", "", "| key | records | types |", "|---|---|---|"]
    lines += [f"| {k} | {n} | {dict(types[k])} |" for k, n in keys.most_common()]
    lines += ["", "## `tests[]` item keys", "", "| key | items |", "|---|---|"]
    lines += [f"| {k} | {n} |" for k, n in test_keys.most_common()]
    lines += ["", "## `case_sets` values", "", "| split | records |", "|---|---|"]
    lines += [f"| {k} | {n} |" for k, n in splits.most_common()]
    lines += ["", f"## Discharge-summary sections found by the gatekeeper parser (records; n >= {MIN_SHOWN})", "",
              "| section | records |", "|---|---|"]
    lines += [f"| {k} | {n} |" for k, n in sections.most_common() if n >= MIN_SHOWN]
    lines += ["", f"## Report sub-headers inside Pertinent Results (records; n >= {MIN_SHOWN})", "",
              "Headers the gatekeeper strips from imaging/procedure reports (they reveal the ordering clinician's "
              f"suspicion): {sorted(IMAGING_CONTEXT_HEADERS)}.", "", "| header | records |", "|---|---|"]
    lines += [f"| {k} | {n} |" for k, n in report_headers.most_common() if n >= MIN_SHOWN]
    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
