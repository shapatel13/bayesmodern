"""Multi-label evaluation of the joint comorbidity model on DiReCT dev (Step 5).

Reference standard: every catalog diagnosis coded for the note's admission (scripts/build_direct_multilabel.py).
For each (note, diagnosis) pair, three scores for "this condition is present":
  joint   - posterior marginal from the joint comorbidity model (core/comorbidity.py)
  single  - the single-label engine's posterior (a multinomial: the conditions compete for one label)
  prior   - the multi-label base rate for the presenting complaint (no evidence)
Metrics over all pairs (micro): AUROC, Brier, and at a 0.3 threshold the recall of co-existing (secondary)
conditions and the false-positive rate. Prints and writes aggregates only.

    PRIORI_ENABLE_MIMIC=true python -m eval.multilabel_eval --root <DiReCT Finished> [--out folder]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from eval.diagnostic_eval import DEFAULT_OUTPUT_ROOT, build_offline_orchestrator

LABELS = DEFAULT_OUTPUT_ROOT / "multilabel" / "direct_dev_labels.json"
THRESHOLD = 0.3


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):  # average ranks over ties
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels.sum()
    neg = len(labels) - pos
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def run(root: str, limit: int | None = None) -> dict:
    from core.comorbidity import base_rate, from_report
    from datasets.adapters.direct import load_direct_tasks
    from evidence.catalog_expansion import PROFILES
    from evidence.disease_profiles import DISEASE_PROFILES

    logging.disable(logging.CRITICAL)
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    tasks = [t for t in load_direct_tasks(root, split="dev") if t.task_id in labels][:limit]
    slugs = sorted(set(DISEASE_PROFILES) | set(PROFILES))
    orch = build_offline_orchestrator(empirical_priors=True)
    rows = []  # (joint, single, prior, label, is_secondary)
    for task in tasks:
        report = orch.analyze_text_case(task.task_id, task.prompt)
        joint = from_report(report)
        single = {e.slug: float(e.posterior) for e in report.differential.ranked}
        present = set(labels[task.task_id])
        for slug in slugs:
            rows.append((joint.marginals.get(slug, 0.0), single.get(slug, 0.0), base_rate(slug, joint.complaint),
                         int(slug in present), int(slug in present and slug != task.gold_diagnosis)))
    arr = np.array(rows, dtype=float)
    y, secondary = arr[:, 3].astype(int), arr[:, 4].astype(int)
    out = {"n_notes": len(tasks), "n_pairs": len(rows), "n_positive_pairs": int(y.sum()),
           "n_secondary_positive_pairs": int(secondary.sum()),
           "notes_with_2plus": sum(len(labels[t.task_id]) >= 2 for t in tasks)}
    for name, col in (("joint", 0), ("single", 1), ("prior", 2)):
        s = arr[:, col]
        neg = y == 0
        out[name] = {
            "auroc": round(auroc(s, y), 3),
            "brier": round(float(np.mean((s - y) ** 2)), 4),
            "secondary_recall_at_0.3": round(float((s[secondary == 1] >= THRESHOLD).mean()), 3) if secondary.sum() else None,
            "false_positive_rate_at_0.3": round(float((s[neg] >= THRESHOLD).mean()), 3),
            "mean_positives_per_note_at_0.3": round(float((s >= THRESHOLD).sum() / max(len(tasks), 1)), 2),
            "precision_at_0.3": round(float(y[s >= THRESHOLD].mean()), 3) if (s >= THRESHOLD).any() else None,
            "secondary_recall_at_0.5": round(float((s[secondary == 1] >= 0.5).mean()), 3) if secondary.sum() else None,
            "precision_at_0.5": round(float(y[s >= 0.5].mean()), 3) if (s >= 0.5).any() else None,
            "calibration_mean_score_vs_rate": [round(float(s.mean()), 4), round(float(y.mean()), 4)],
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT_ROOT / "multilabel"))
    args = parser.parse_args(argv)
    result = run(args.root, args.limit)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
