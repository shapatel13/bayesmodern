"""T2: fit the family-damping alpha on dev with 5-fold cross-validation (aggregates only).

Inputs are diagnostic-eval run folders on the dev splits (DiReCT dev + SDBench train), one per alpha. Folds are
assigned by case-id hash. In each fold, alpha is chosen by minimizing mean per-case log-loss of the truth (a named
diagnosis, or "not in catalog" for out-of-scope cases) on the other four folds, then scored on the held-out fold.
The cross-validated predictions are compared with no damping (alpha = 1) on the same cases.

    python scripts/t2_fit_damping.py --runs-root artifacts/evals/credentialed/t2 --alphas 1.0 0.7 0.5 0.3 0.15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.stats import all_class_pairs, bin_gap, brier, ece, paired_bootstrap  # noqa: E402

CLASSES = ("acs", "pe", "heart_failure", "pneumonia", "upper_gi_bleed", "bacterial_meningitis", "hsv_encephalitis",
           "non_hsv_temporal_encephalitis", "pyelonephritis_urosepsis", "urinary_obstruction",
           "metabolic_encephalopathy", "iatrogenic_medication_toxicity")
FOLDS = 5


def load(path: Path) -> dict[str, dict]:
    cases = [json.loads(line) for line in (path / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return {c["task_id"]: c for c in cases if "error" not in c and c.get("label_status") != "ambiguous"}


def fold_of(task_id: str) -> int:
    return int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % FOLDS


def case_log_loss(case: dict) -> float:
    probs = dict(case["ranked"])
    p_truth = probs.get(case["gold"], 0.0) if case["gold"] else (case.get("unlisted_mass") or 0.0)
    return -math.log(max(p_truth, 1e-3))


def summarize(cases: list[dict]) -> dict:
    pairs = all_class_pairs(cases, CLASSES)
    in_scope = [c for c in cases if c["gold"]]
    return {
        "n": len(cases),
        "log_loss": sum(case_log_loss(c) for c in cases) / len(cases),
        "brier": brier(pairs, len(cases)),
        "ece": ece(pairs),
        "gap_70_90": bin_gap(pairs, 0.7, 0.9),
        "top1_in_scope": sum(c["top1"] == c["gold"] for c in in_scope) / len(in_scope) if in_scope else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", default=str(ROOT / "artifacts" / "evals" / "credentialed" / "t2"))
    parser.add_argument("--alphas", nargs="+", default=["1.0", "0.7", "0.5", "0.3", "0.15"])
    parser.add_argument("--out", default=str(ROOT / "docs" / "T2_calibration.md"))
    args = parser.parse_args(argv)
    root = Path(args.runs_root)
    by_alpha: dict[str, dict[str, dict]] = {}
    for alpha in args.alphas:
        merged = {}
        for dataset in ("direct", "sdbench"):
            merged.update(load(root / f"{dataset}_a{alpha}"))
        by_alpha[alpha] = merged
    ids = sorted(set.intersection(*(set(cases) for cases in by_alpha.values())))

    chosen, cv_cases = [], []
    for fold in range(FOLDS):
        train = [i for i in ids if fold_of(i) != fold]
        test = [i for i in ids if fold_of(i) == fold]
        best = min(args.alphas, key=lambda a: sum(case_log_loss(by_alpha[a][i]) for i in train) / len(train))
        chosen.append(best)
        cv_cases += [by_alpha[best][i] for i in test]
    cv_ids = [c["task_id"] for c in cv_cases]
    baseline_cases = [by_alpha["1.0"][i] for i in cv_ids]

    full = {a: summarize([by_alpha[a][i] for i in ids]) for a in args.alphas}
    cv = summarize(cv_cases)
    base = summarize(baseline_cases)
    delta_ll = paired_bootstrap(baseline_cases, cv_cases, lambda cs: sum(case_log_loss(c) for c in cs) / len(cs))

    def g(s):
        gap = s["gap_70_90"]
        return "n=0" if not gap["n"] else f"{gap['gap']:+.3f} (n={gap['n']}{', small' if gap['small_cell'] else ''})"

    lines = ["# T2: family-damping calibration fit (dev only, 5-fold CV)", "",
             f"Cases: {len(ids)} (DiReCT dev + SDBench train, open-world default, multipliers off). Folds by "
             "case-id hash; alpha chosen per fold by minimizing per-case log-loss on the other four folds.", "",
             "## In-sample by alpha (for orientation; selection uses CV only)", "",
             "| alpha | log-loss | all-class Brier | all-class ECE | 70-90% gap | in-scope top-1 |", "|---|---|---|---|---|---|"]
    for a in args.alphas:
        s = full[a]
        lines.append(f"| {a} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['ece']:.4f} | {g(s)} | {s['top1_in_scope']:.3f} |")
    lines += ["", "## Cross-validated", "",
              f"Alpha chosen per fold: {chosen}", "",
              "| | log-loss | all-class Brier | all-class ECE | 70-90% gap | in-scope top-1 |", "|---|---|---|---|---|---|",
              f"| no damping (alpha=1) | {base['log_loss']:.4f} | {base['brier']:.4f} | {base['ece']:.4f} | {g(base)} | {base['top1_in_scope']:.3f} |",
              f"| CV-selected damping | {cv['log_loss']:.4f} | {cv['brier']:.4f} | {cv['ece']:.4f} | {g(cv)} | {cv['top1_in_scope']:.3f} |",
              "", f"Paired bootstrap, CV log-loss minus no-damping log-loss: {delta_ll['delta']:+.4f} "
              f"[95% CI {delta_ll['ci_low']:+.4f}, {delta_ll['ci_high']:+.4f}]."]
    report = "\n".join(lines) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
