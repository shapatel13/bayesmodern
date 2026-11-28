"""Slide figures for the comorbidity work (Step 5). Inputs: synthetic vignettes and AGGREGATE json only.

    PYTHONPATH=src python scripts/comorbidity_figures.py [--multilabel <summary.json>]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "artifacts" / "figures" / "comorbidity"
SINGLE, JOINT, PRIOR, THRESH, INK, INK2, GRID = "#9b9a95", "#2a78d6", "#d5d4cf", "#eb6834", "#1f1e1c", "#52514e", "#e6e5e1"
VIGNETTE = ("72 year old man with known COPD presents with worsening shortness of breath over 3 days. Diffuse wheezing "
            "and prolonged expiration, accessory muscle use. Bibasilar crackles and leg edema. HR 118. Troponin 0.09. "
            "Chest x-ray with pulmonary edema.")
SHORT = {"heart_failure": "Heart failure", "copd_exacerbation": "COPD flare", "atrial_fibrillation": "Atrial fibrillation",
         "pneumonia": "Pneumonia", "aki": "AKI", "demand_ischemia": "Demand ischemia", "acs": "ACS", "pe": "PE",
         "dka": "DKA", "upper_gi_bleed": "Upper GI bleed", "pyelonephritis_urosepsis": "Urosepsis",
         "iatrogenic_medication_toxicity": "Drug toxicity", "urinary_obstruction": "Urinary obstruction",
         "cholecystitis": "Cholecystitis", "pancreatitis": "Pancreatitis", "aortic_dissection": "Aortic dissection",
         "stroke": "Stroke", "seizure": "Seizure", "peptic_ulcer_gastritis": "Peptic ulcer"}


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def single_vs_joint() -> None:
    from core.comorbidity import from_report
    from core.expected_loss import bayes_risk
    from eval.diagnostic_eval import build_offline_orchestrator

    logging.disable(logging.CRITICAL)
    report = build_offline_orchestrator(empirical_priors=True).analyze_text_case("fig", VIGNETTE)
    joint = from_report(report)
    single = {e.slug: float(e.posterior) for e in report.differential.ranked}
    shown = sorted(joint.diseases, key=lambda d: -joint.marginals[d])[:6][::-1]
    labels = [SHORT.get(d, d) for d in shown]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = range(len(shown))
    ax.barh([i + 0.2 for i in y], [joint.marginals[d] for d in shown], height=0.38, color=JOINT, label="Joint model")
    ax.barh([i - 0.2 for i in y], [single.get(d, 0.0) for d in shown], height=0.38, color=SINGLE, label="Single label")
    risk = bayes_risk(joint.marginals, joint.diseases)
    for i, d in enumerate(shown):
        ax.plot([risk.thresholds[d]] * 2, [i - 0.42, i + 0.42], color=THRESH, linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    style(ax, "COPD flare + pulmonary edema (synthetic): one label, or several?")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.01, 0.02, "Orange tick = treatment threshold (Pauker-Kassirer). Joint model treats: "
             + " + ".join(SHORT.get(d, d) for d in risk.treat[:4]) + ".", fontsize=9, color=INK2)
    fig.savefig(OUT / "single_vs_joint.png", dpi=200)
    plt.close(fig)


def edges() -> None:
    data = json.loads((ROOT / "src/evidence/data/comorbidity_edges.json").read_text(encoding="utf-8"))
    rows = sorted(((k, v["w"]) for k, v in data["edges"].items() if v.get("w") is not None and v["w"] >= 0.05),
                  key=lambda kv: kv[1])[-14:]
    pretty = lambda s: " -> ".join(SHORT.get(p, p.replace("_", " ")) for p in s.split("->"))  # noqa: E731
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh([pretty(k) for k, _ in rows], [w for _, w in rows], color=JOINT, height=0.6)
    for i, (_, w) in enumerate(rows):
        ax.text(w + 0.005, i, f"{w:.2f}", va="center", fontsize=9, color=INK2)
    style(ax, "")
    fig.suptitle("Disease -> disease edge strength (MIMIC-IV co-coding, age-adjusted)", x=0.02, ha="left",
                 fontsize=12, color=INK)
    ax.set_xlabel(f"activation w  (n = {data['coverage']['admitted_ed_stays']:,} admitted ED stays)", color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "edge_strengths.png", dpi=200)
    plt.close(fig)


def multilabel(summary_path: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = [("secondary_recall_at_0.3", "Co-existing conditions\nfound (recall)"),
               ("precision_at_0.3", "Flags that are\ncoded (precision)"),
               ("false_positive_rate_at_0.3", "False-positive\nrate")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.26
    for j, (model, color, label) in enumerate((("joint", JOINT, "Joint model"), ("single", SINGLE, "Single label"),
                                               ("prior", PRIOR, "Prior only"))):
        values = [summary[model].get(m) or 0.0 for m, _ in metrics]
        xs = [i + (j - 1) * width for i in range(len(metrics))]
        ax.bar(xs, values, width=width, color=color, label=label)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.01, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID)
    style(ax, f"DiReCT dev, {summary['n_notes']} notes: ICD-coded co-existing conditions (threshold 0.3)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "multilabel_validation.png", dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multilabel", default=str(ROOT / "artifacts/evals/credentialed/multilabel/v2/summary.json"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    single_vs_joint()
    edges()
    if Path(args.multilabel).exists():
        multilabel(Path(args.multilabel))
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
