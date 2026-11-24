"""T1: diagnose the 70-90% overconfidence on dev splits (aggregates only).

Reads diagnostic-eval run folders (cases.jsonl stays local, gitignored) and writes docs/T1_overconfidence.md:
  A. top-1 reliability and ECE stratified by max_family_count (0-1, 2, 3+; strata with n < 30 pooled)  -> H1
  B. ablation, heuristic multipliers on vs off: all-class Brier, all-class ECE, 70-90% bin gap        -> H2

    python scripts/t1_overconfidence.py --run "DiReCT dev|on=<dir>" --run "DiReCT dev|off=<dir>" ...
Run labels are "<dataset>|<on|off>".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.stats import SMALL_CELL, all_class_pairs, bin_gap, brier, ece, top1_pairs  # noqa: E402

CLASSES = ("acs", "pe", "heart_failure", "pneumonia", "upper_gi_bleed", "bacterial_meningitis", "hsv_encephalitis",
           "non_hsv_temporal_encephalitis", "pyelonephritis_urosepsis", "urinary_obstruction",
           "metabolic_encephalopathy", "iatrogenic_medication_toxicity")
STRATA = (("0-1", 0, 1), ("2", 2, 2), ("3+", 3, 10**6))


def load_cases(run_dir: str) -> list[dict]:
    path = Path(run_dir) / "cases.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [c for c in cases if "error" not in c and c.get("label_status") != "ambiguous"]


def pooled_strata(cases: list[dict]) -> list[tuple[str, list[dict]]]:
    groups = [(name, [c for c in cases if lo <= c.get("max_family_count", 0) <= hi]) for name, lo, hi in STRATA]
    merged: list[tuple[str, list[dict]]] = []
    for name, members in groups:  # pool small strata upward into the next
        if merged and len(merged[-1][1]) < SMALL_CELL:
            prev_name, prev = merged.pop()
            merged.append((f"{prev_name.split('-')[0].rstrip('+')}+" if name == "3+" else f"{prev_name}|{name}",
                           prev + members))
        else:
            merged.append((name, members))
    while len(merged) > 1 and len(merged[-1][1]) < SMALL_CELL:  # then pool a small top stratum downward
        name, members = merged.pop()
        prev_name, prev = merged.pop()
        merged.append((f"{prev_name.split('-')[0].split('|')[0]}+", prev + members))
    return merged


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def gap_text(gap: dict) -> str:
    if not gap["n"]:
        return "n=0"
    flag = " (small cell)" if gap["small_cell"] else ""
    return (f"pred {gap['predicted']:.2f} / obs {gap['observed']:.2f} [{gap['ci_low']:.2f}, {gap['ci_high']:.2f}]"
            f", gap {gap['gap']:+.2f}, n={gap['n']}{flag}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--out", default=str(ROOT / "docs" / "T1_overconfidence.md"))
    args = parser.parse_args(argv)
    runs: dict[str, dict[str, list[dict]]] = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        dataset, arm = label.split("|")
        runs.setdefault(dataset, {})[arm] = load_cases(path)
    pooled = {arm: [c for d in runs.values() for c in d.get(arm, [])] for arm in ("on", "off")}
    datasets = {**runs, "Pooled dev": pooled}

    lines = ["# T1: Why is the 70-90% bin overconfident? (dev splits only)", "",
             "Open-world mode (empirical priors + explicit unlisted class). Dev splits only: DiReCT `dev`, SDBench "
             "`train` (opening vignette). Aggregates only; cells with n < 30 are flagged or pooled.", "",
             "## A. H1, double counting: top-1 calibration by max_family_count", "",
             "`max_family_count` = the largest number of applied findings (present or explicitly absent) in one "
             "physiological family (src/evidence/finding_families.py). If correlated findings were driving "
             "overconfidence, the gap should grow with this count.", "",
             "| dataset | stratum | cases | top-1 ECE | top-1 70-90% bin |", "|---|---|---|---|---|"]
    for dataset, arms in datasets.items():
        for name, members in pooled_strata(arms.get("on", [])):
            pairs = top1_pairs(members)
            lines.append(f"| {dataset} | {name} | {len(members)} | {fmt(ece(pairs))} | {gap_text(bin_gap(pairs, 0.7, 0.9))} |")

    lines += ["", "## B. H2, stacked heuristics: ablation", "",
              "`off` disables the contextual, coverage, contradiction and candidate-weight multipliers and "
              "explaining-away (setting `heuristic_multipliers_enabled=False`); the Bayesian update and priors are "
              "unchanged.", "",
              "| dataset | multipliers | cases | all-class Brier | all-class ECE | all-class 70-90% bin |",
              "|---|---|---|---|---|---|"]
    for dataset, arms in datasets.items():
        for arm in ("on", "off"):
            cases = arms.get(arm, [])
            pairs = all_class_pairs(cases, CLASSES)
            lines.append(f"| {dataset} | {arm} | {len(cases)} | {fmt(brier(pairs, len(cases)))} | {fmt(ece(pairs))} | "
                         f"{gap_text(bin_gap(pairs, 0.7, 0.9))} |")
    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
