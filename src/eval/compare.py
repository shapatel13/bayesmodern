"""Side-by-side comparison of two diagnostic-eval runs (summary.json files or their folders).

    python -m eval.compare <run_a> <run_b> [--labels closed-world open-world]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROWS: tuple[tuple[str, str, str, bool], ...] = (
    # (block, metric, label, higher_is_better)
    ("in_scope", "n", "In-scope cases", True),
    ("in_scope", "gate_recall", "Truth considered (gate recall)", True),
    ("in_scope", "top1_accuracy", "Top-1 accuracy", True),
    ("in_scope", "top3_accuracy", "Top-3 accuracy", True),
    ("in_scope", "mean_gold_posterior", "Probability on the truth", True),
    ("in_scope", "brier", "Brier (in scope)", False),
    ("in_scope", "ece_top1", "Calibration error, top-1 (ECE)", False),
    ("out_of_scope", "n", "Out-of-scope cases", True),
    ("out_of_scope", "mean_top_posterior", "Confidence of top call (OOS)", False),
    ("out_of_scope", "silent_confident_error_rate", "Silent confident errors (OOS)", False),
    ("out_of_scope", "mean_unlisted_mass", "Probability on 'not in catalog' (OOS)", True),
    ("out_of_scope", "brier_truth_unlisted", "Brier (OOS, truth = not in catalog)", False),
)


def load_summary(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return json.loads((path / "summary.json" if path.is_dir() else path).read_text(encoding="utf-8"))


def overall_brier(summary: dict[str, Any]) -> float | None:
    """Case-weighted Brier over in-scope and out-of-scope cases together (a proper score on the full mix)."""
    parts = [
        (summary["in_scope"].get("n", 0), summary["in_scope"].get("brier")),
        (summary["out_of_scope"].get("n", 0), summary["out_of_scope"].get("brier_truth_unlisted")),
    ]
    parts = [(n, value) for n, value in parts if n and value is not None]
    total = sum(n for n, _ in parts)
    return sum(n * value for n, value in parts) / total if total else None


def compare(a: dict[str, Any], b: dict[str, Any], labels: tuple[str, str]) -> str:
    def fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = [f"| metric | {labels[0]} | {labels[1]} | |", "|---|---|---|---|"]
    for block, metric, label, higher in ROWS:
        va, vb = a.get(block, {}).get(metric), b.get(block, {}).get(metric)
        arrow = ""
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and metric != "n" and va != vb:
            arrow = "better" if (vb > va) == higher else "worse"
        lines.append(f"| {label} | {fmt(va)} | {fmt(vb)} | {arrow} |")
    oa, ob = overall_brier(a), overall_brier(b)
    arrow = "" if oa is None or ob is None or oa == ob else ("better" if ob < oa else "worse")
    lines.append(f"| **Brier, all cases (proper score)** | {fmt(oa)} | {fmt(ob)} | {arrow} |")
    cats = sorted(set(a.get("by_category", {})) | set(b.get("by_category", {})))
    per_cat = [
        f"| {cat} top-1 (n={a['by_category'].get(cat, {}).get('n', '?')}) | "
        f"{fmt(a['by_category'].get(cat, {}).get('top1_accuracy'))} | "
        f"{fmt(b['by_category'].get(cat, {}).get('top1_accuracy'))} | |"
        for cat in cats
        if "top1_accuracy" in a.get("by_category", {}).get(cat, {})
    ]
    return "\n".join(lines + per_cat)


CLASSES = ("acs", "pe", "heart_failure", "pneumonia", "upper_gi_bleed", "bacterial_meningitis", "hsv_encephalitis",
           "non_hsv_temporal_encephalitis", "pyelonephritis_urosepsis", "urinary_obstruction",
           "metabolic_encephalopathy", "iatrogenic_medication_toxicity")


def load_cases(path: str | Path) -> dict[str, dict] | None:
    path = Path(path)
    cases_file = (path if path.is_dir() else path.parent) / "cases.jsonl"
    if not cases_file.exists():
        return None
    cases = [json.loads(line) for line in cases_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {c["task_id"]: c for c in cases if "error" not in c and c.get("label_status") != "ambiguous"}


def paired(a: dict[str, dict], b: dict[str, dict], labels: tuple[str, str]) -> str:
    """Paired comparison on the cases both runs scored: Wilson CIs, exact McNemar, paired bootstrap."""
    from eval.stats import all_class_pairs, brier, ece, mcnemar_exact, paired_bootstrap, wilson_ci

    ids = sorted(set(a) & set(b))
    in_scope = [i for i in ids if a[i]["gold"]]
    oos = [i for i in ids if not a[i]["gold"]]
    a_hit = [a[i]["top1"] == a[i]["gold"] for i in in_scope]
    b_hit = [b[i]["top1"] == b[i]["gold"] for i in in_scope]
    mc = mcnemar_exact(a_hit, b_hit)

    def acc(hits):
        lo, hi = wilson_ci(sum(hits), len(hits))
        return f"{sum(hits) / len(hits):.3f} [{lo:.3f}, {hi:.3f}]" if hits else "n/a"

    def brier_of(cases):
        return brier(all_class_pairs(cases, CLASSES), len(cases))

    def ece_of(cases):
        return ece(all_class_pairs(cases, CLASSES))

    def silent(run):
        hits = [(run[i]["top_posterior"] >= 0.5 and not run[i]["needs_clinician_review"]) for i in oos]
        lo, hi = wilson_ci(sum(hits), len(hits))
        return f"{sum(hits) / len(hits):.3f} [{lo:.3f}, {hi:.3f}]" if hits else "n/a"

    ca, cb = [a[i] for i in ids], [b[i] for i in ids]
    d_brier = paired_bootstrap(ca, cb, brier_of)
    d_ece = paired_bootstrap(ca, cb, ece_of)
    flag = " (small: n < 30)" if len(in_scope) < 30 else ""
    return "\n".join([
        "", f"**Paired, {len(ids)} common cases ({len(in_scope)} in scope{flag}, {len(oos)} out of scope)**", "",
        f"| metric | {labels[0]} | {labels[1]} | paired test |", "|---|---|---|---|",
        f"| In-scope top-1 [95% Wilson CI] | {acc(a_hit)} | {acc(b_hit)} | exact McNemar p = {mc['p_value']:.3f} "
        f"({labels[0]} only {mc['a_only']}, {labels[1]} only {mc['b_only']}) |",
        f"| All-class Brier | {brier_of(ca):.3f} | {brier_of(cb):.3f} | delta {d_brier['delta']:+.3f} "
        f"[{d_brier['ci_low']:+.3f}, {d_brier['ci_high']:+.3f}] (paired bootstrap) |",
        f"| All-class ECE | {ece_of(ca):.4f} | {ece_of(cb):.4f} | delta {d_ece['delta']:+.4f} "
        f"[{d_ece['ci_low']:+.4f}, {d_ece['ci_high']:+.4f}] |",
        f"| OOS silent confident error [95% CI] | {silent(a)} | {silent(b)} | |",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--labels", nargs=2, default=("A", "B"))
    args = parser.parse_args(argv)
    print(compare(load_summary(args.run_a), load_summary(args.run_b), tuple(args.labels)))
    cases_a, cases_b = load_cases(args.run_a), load_cases(args.run_b)
    if cases_a and cases_b:
        print(paired(cases_a, cases_b, tuple(args.labels)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
