"""T13: deck figures (aggregate content only) -> artifacts/figures/*.png + *.svg.

    python scripts/t13_figures.py reliability --closed <run> --open <run> --title "DiReCT test" --name reliability_direct
    python scripts/t13_figures.py cost --summary <cost_curve run>/summary.json --name cost_curve
    python scripts/t13_figures.py demo --case demo-chest-pain-older-man
Palette: reference categorical slots 1-3 (validated with the dataviz validator for the light surface); identity is
also carried by marker shape and direct labels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SURFACE, INK, INK2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b5b4ae"
FIG_DIR = ROOT / "artifacts" / "figures"
CLASSES = ("acs", "pe", "heart_failure", "pneumonia", "upper_gi_bleed", "bacterial_meningitis", "hsv_encephalitis",
           "non_hsv_temporal_encephalitis", "pyelonephritis_urosepsis", "urinary_obstruction",
           "metabolic_encephalopathy", "iatrogenic_medication_toxicity")


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    return matplotlib, plt


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _save(fig, name: str) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FIG_DIR / f"{name}.png", FIG_DIR / f"{name}.svg"]
    for path in paths:
        fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    return paths


def _cases(run: str) -> list[dict]:
    lines = (Path(run) / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    return [c for c in map(json.loads, filter(None, lines)) if "error" not in c and c.get("label_status") != "ambiguous"]


def reliability_figure(closed: str, open_: str, title: str, name: str) -> list[Path]:
    from eval.stats import all_class_pairs, ece, reliability

    matplotlib, plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, facecolor=SURFACE)
    for ax, (label, run, color, marker) in zip(axes, (("Closed world (hand-set priors)", closed, ORANGE, "s"),
                                                      ("Open world (empirical priors + 'other')", open_, BLUE, "o"))):
        _style(ax)
        cases = _cases(run)
        pairs = all_class_pairs(cases, CLASSES)
        bins = [b for b in reliability(pairs) if b["n"]]
        ax.plot([0, 1], [0, 1], color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        xs = [b["mean_predicted"] for b in bins]
        ys = [b["observed"] for b in bins]
        yerr = [[b["observed"] - b["ci_low"] for b in bins], [b["ci_high"] - b["observed"] for b in bins]]
        ax.errorbar(xs, ys, yerr=yerr, color=color, linewidth=2, marker=marker, markersize=8, markeredgecolor=SURFACE,
                    markeredgewidth=2, ecolor=color, elinewidth=1.2, capsize=3, zorder=3)
        for b in bins:
            if b["mean_predicted"] < 0.1:  # crowded low bins: their counts go in the panel title
                continue
            ax.annotate(f"n={b['n']}" + ("*" if b["small_cell"] else ""), (b["mean_predicted"], b["observed"]),
                        xytext=(6, -12), textcoords="offset points", fontsize=8, color=INK2)
        low = ", ".join(str(b["n"]) for b in bins if b["mean_predicted"] < 0.1)
        ax.set_title(f"{label}\nall-class ECE {ece(pairs):.3f} · {len(cases)} cases · bins < 10%: n = {low}",
                     loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("Observed frequency (95% Wilson CI)")
    fig.suptitle(f"Calibration, every probability the engine emits: {title}   (* bin n < 30)", x=0.01, ha="left",
                 color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    paths = _save(fig, name)
    plt.close(fig)
    return paths


def cost_figure(summary_path: str, name: str) -> list[Path]:
    matplotlib, plt = _mpl()
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    curves = summary["curves"]
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=SURFACE)
    _style(ax)

    def series(rows, color, marker, label, line=True):
        xs = [r["mean_cost"] for r in rows]
        ys = [r["top1_in_scope"] for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2 if line else 0, marker=marker, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2, label=label, zorder=3)
        return xs, ys

    voi_rows = sorted((rows[0] for key, rows in curves.items() if key.startswith("voi@")), key=lambda r: r["mean_cost"])
    xs, ys = series(voi_rows, BLUE, "o", "PRIORI-X value-of-information policy (lambda sweep)")
    for row in voi_rows:
        lo, hi = row["top1_ci"]
        ax.vlines(row["mean_cost"], lo, hi, color=BLUE, linewidth=1, alpha=0.6, zorder=2)
    if "cheapest" in curves:
        series(curves["cheapest"][2:], ORANGE, "s", "Cheapest test first")
    if "entropy" in curves:
        series(curves["entropy"][2:], AQUA, "^", "Information gain, cost ignored")
    if "random" in curves:
        rows = curves["random"][2:]
        ax.fill_between([r["mean_cost"] for r in rows], [r["top1_range"][0] for r in rows],
                        [r["top1_range"][1] for r in rows], color=GREY, alpha=0.35, linewidth=0, label="Random order (10 seeds, range)")
    if curves.get("vignette"):
        v = curves["vignette"][0]
        ax.scatter([v["mean_cost"]], [v["top1_in_scope"]], marker="D", s=70, color=INK2, zorder=4)
        ax.annotate("Opening vignette only", (v["mean_cost"], v["top1_in_scope"]), xytext=(8, -4),
                    textcoords="offset points", color=INK2, fontsize=9)
    if curves.get("actual"):
        a = curves["actual"][0]
        ax.scatter([a["mean_cost"]], [a["top1_in_scope"]], marker="*", s=180, color=INK, zorder=4)
        ax.annotate("Clinicians' recorded workup\n(cost lower bound; all recorded results revealed)",
                    (a["mean_cost"], a["top1_in_scope"]), xytext=(-10, 22), textcoords="offset points", color=INK,
                    fontsize=9, ha="right")
    for marker in summary.get("mai_dxo_markers", []):
        ax.scatter([marker["cost"]], [marker["accuracy"]], marker="X", s=90, color=REF, zorder=4)
        ax.annotate(marker["label"], (marker["cost"], marker["accuracy"]), xytext=(8, 2), textcoords="offset points",
                    color=REF, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([300, 600, 1000, 2000, 5000]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean cost per case (log scale; $300 per clinician round + chargemaster test prices)")
    ax.set_ylabel("In-scope top-1 accuracy")
    ax.set_title(f"Accuracy versus cost on SDBench ({summary['split']}, {summary['n_scored']} scored cases). "
                 "Grey X: MAI-DxO, all 325 validation + test cases, LLM gatekeeper and judge; not head-to-head.",
                 loc="left", color=INK, fontsize=10.5)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=9)
    fig.tight_layout()
    paths = _save(fig, name)
    plt.close(fig)
    return paths


def demo_figures(case_id: str) -> list[Path]:
    from eval.diagnostic_eval import build_offline_orchestrator
    from sequential import policy as voi
    from ui import dec2_views as views

    matplotlib, plt = _mpl()
    case = json.loads((ROOT / "apps" / "research_console" / "demo_cases" / f"{case_id}.json").read_text(encoding="utf-8"))
    report = build_offline_orchestrator(empirical_priors=True).analyze_text_case(
        case_id, f"{case['vignette']}\n\n{case['history_and_exam']}")
    post = views.posterior_map(report)
    entry = report.differential.ranked[0]
    start, steps, end = views.waterfall(entry)
    hatch = {"sourced": "", "approximate": "---", "estimated": "///", "seed_only": "...", "competition": "xx"}
    fig, ax = plt.subplots(figsize=(11, 0.6 * (len(steps) + 2) + 1), facecolor=SURFACE)
    _style(ax)
    labels = ["Prior"] + [s.label for s in steps] + ["Posterior"]
    ax.barh(0, start, color=GREY)
    base = start
    for i, step in enumerate(steps, start=1):
        color = REF if step.provenance == "competition" else (BLUE if step.delta > 0 else ORANGE)
        ax.barh(i, step.delta, left=base, color=color, hatch=hatch.get(step.provenance, ""), edgecolor=SURFACE)
        base += step.delta
    ax.barh(len(steps) + 1, end, color=BLUE)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    share = views.provenance_share(steps)
    ax.set_xlabel(f"log-odds of {entry.slug} ({entry.prior:.1%} -> {entry.posterior:.1%})")
    ax.set_title(f"Evidence waterfall: {entry.slug.replace('_', ' ')}, synthetic case {case['title'][:3]}\n"
                 "Solid = sourced, hatched = estimated, dotted = seed only."
                 + (f" {share:.0%} of the change rests on sourced evidence." if share is not None else ""),
                 loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    paths = _save(fig, f"waterfall_{case_id}")
    plt.close(fig)

    icons = views.icon_array(post)
    named = [k for k in dict.fromkeys(icons) if k != voi.OTHER][:3]
    colors = {k: c for k, c in zip(named, (BLUE, ORANGE, AQUA))}
    fig, ax = plt.subplots(figsize=(6.5, 7), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, k in enumerate(icons):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((i % 10, -(i // 10)), 0.82, 0.82, boxstyle="round,pad=0,rounding_size=0.12",
                                                       color=colors.get(k, GREY)))
    ax.set_xlim(-0.2, 10)
    ax.set_ylim(-9.4, 1.2)
    ax.axis("off")
    legend = " · ".join(f"{'Not in catalog' if k == voi.OTHER else k.replace('_', ' ')}: {icons.count(k)}"
                        for k in dict.fromkeys(icons))
    ax.set_title(f"Of 100 patients like this (synthetic case)\n{legend}", loc="left", color=INK, fontsize=10)
    paths += _save(fig, f"icon_array_{case_id}")
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="kind", required=True)
    r = sub.add_parser("reliability")
    r.add_argument("--closed", required=True)
    r.add_argument("--open", required=True)
    r.add_argument("--title", required=True)
    r.add_argument("--name", required=True)
    c = sub.add_parser("cost")
    c.add_argument("--summary", required=True)
    c.add_argument("--name", default="cost_curve")
    d = sub.add_parser("demo")
    d.add_argument("--case", default="demo-chest-pain-older-man")
    args = parser.parse_args(argv)
    if args.kind == "reliability":
        paths = reliability_figure(args.closed, args.open, args.title, args.name)
    elif args.kind == "cost":
        paths = cost_figure(args.summary, args.name)
    else:
        paths = demo_figures(args.case)
    print("wrote", *[p.relative_to(ROOT) for p in paths])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
