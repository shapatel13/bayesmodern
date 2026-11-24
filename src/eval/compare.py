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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--labels", nargs=2, default=("A", "B"))
    args = parser.parse_args(argv)
    print(compare(load_summary(args.run_a), load_summary(args.run_b), tuple(args.labels)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
