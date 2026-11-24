"""Plot the accuracy-vs-cost frontier from sequential-eval summaries (static PNG for slides).

    python -m eval.plot_frontier --run "Closed world=<dir>" --run "Open world=<dir>" --out frontier.png

Two small multiples on a shared cost axis (never a dual axis): in-scope accuracy, and out-of-scope "not in my
catalog" rate. Palette: reference categorical slots 1-2 (blue, orange), validated with the dataviz skill's
validator for the light surface (CVD dE 24.7, normal-vision dE 33.6, contrast >= 3:1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#8a8984"
SERIES = ("#2a78d6", "#eb6834")
MARKERS = ("o", "s")  # secondary encoding: identity never rests on color alone


def load(path: str | Path) -> dict:
    path = Path(path)
    return json.loads((path / "summary.json" if path.is_dir() else path).read_text(encoding="utf-8"))


def plot(runs: list[tuple[str, dict]], out: Path, title: str, label_taus: tuple[float, ...] = (0.5, 0.9)) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT_SECONDARY, "xtick.color": TEXT_SECONDARY,
                         "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), sharex=True, facecolor=SURFACE)
    panels = (
        ("in_scope_accuracy", "mean_cost_in_scope", "Correct diagnosis (in-scope cases)"),
        ("oos_abstention", "mean_cost_all", "Says “not in my catalog” (out-of-scope cases)"),
    )
    for axis, (metric, cost_key, panel_title) in zip(axes, panels):
        axis.set_facecolor(SURFACE)
        axis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        for index, (label, summary) in enumerate(runs):
            rows = [r for r in summary["sweep"] if r.get(metric) is not None]
            xs = [r[cost_key] for r in rows]
            ys = [r[metric] for r in rows]
            axis.plot(xs, ys, color=SERIES[index], linewidth=2, marker=MARKERS[index], markersize=8,
                      markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
            axis.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                          color=TEXT_PRIMARY, fontsize=10, va="center")
            if index == len(runs) - 1:
                for row in rows:
                    if any(abs(row["tau"] - tau) < 1e-9 for tau in label_taus):
                        axis.annotate(f"τ={row['tau']:.1f}", (row[cost_key], row[metric]), xytext=(0, 10),
                                      textcoords="offset points", color=TEXT_SECONDARY, fontsize=9, ha="center")
        if metric == "in_scope_accuracy":
            actual = runs[0][1].get("actual_workup_cost_lower_bound_in_scope")
            if actual:
                axis.axvline(actual, color=REFERENCE, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2)
                axis.annotate(f"Clinicians' actual workup\n≥ ${actual:,.0f} per case", (actual, 0.02),
                              xytext=(-6, 0), textcoords="offset points", ha="right", va="bottom",
                              color=TEXT_SECONDARY, fontsize=9)
        axis.set_ylim(0, 1.05)
        axis.set_title(panel_title, loc="left", color=TEXT_PRIMARY, fontsize=12)
        axis.set_xlabel("Mean cost per case (USD: $300/visit + chargemaster test prices)")
        axis.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].legend(frameon=False, loc="upper left", labelcolor=TEXT_PRIMARY)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help='"Label=<run dir or summary.json>"')
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="PRIORI-X: accuracy vs cost on SDBench cases (deterministic gatekeeper)")
    args = parser.parse_args(argv)
    runs = [(spec.split("=", 1)[0], load(spec.split("=", 1)[1])) for spec in args.run]
    print(plot(runs, Path(args.out), args.title))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
