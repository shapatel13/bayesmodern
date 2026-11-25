"""Offline diagnostic evaluation harness.

Runs the deterministic PRIORI-X engine (live LLM forcibly disabled) over benchmark tasks that carry a gold
diagnosis, and scores four things separately:

1. Gate recall      - is the true diagnosis among the candidates the engine considers at all?
2. Ranking          - top-1 / top-3 accuracy and the posterior placed on the truth.
3. Calibration      - multiclass Brier, gold log-loss, and ECE of the top-1 confidence.
4. Humility (OOS)   - on cases whose diagnosis the engine has no hypothesis for, how often it makes a
                      confident call without raising its own clinician-review flag ("silent confident error").

Outputs contain task ids and engine outputs only, never note text, and default to a gitignored folder
because the ids of credentialed datasets are themselves derived from MIMIC.

    PRIORI_ENABLE_MIMIC=true python -m eval.diagnostic_eval direct  --root <DiReCT folder> --split dev
    PRIORI_ENABLE_MIMIC=true python -m eval.diagnostic_eval sdbench --root <SDBench folder> --split train
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from priorix_tasks.common import BenchmarkTask

CONFIDENT_THRESHOLD = 0.5
VERY_CONFIDENT_THRESHOLD = 0.7
LOG_LOSS_FLOOR = 1e-3
ECE_BINS = 10
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "evals" / "credentialed"


# ---------------------------------------------------------------------------------------------- engine


def build_offline_orchestrator(
    empirical_priors: bool = False, heuristic_multipliers: bool | None = None, family_damping_alpha: float | None = None
) -> Any:
    """An orchestrator that cannot reach any external model, whatever the environment says."""
    from agent.orchestrator import PRIORIXOrchestrator
    from utils.config import Settings

    return PRIORIXOrchestrator(
        settings=Settings(
            _env_file=None,
            allow_live_llm=False,
            default_model_provider="offline",
            empirical_priors_enabled=empirical_priors,
            heuristic_multipliers_enabled=heuristic_multipliers,
            family_damping_alpha=family_damping_alpha,
        )
    )


def run_case(orchestrator: Any, task: BenchmarkTask) -> dict[str, Any]:
    record: dict[str, Any] = {
        "task_id": task.task_id,
        "split": task.split,
        "gold": task.gold_diagnosis,
        "in_scope": task.gold_diagnosis is not None,
        "label_status": task.metadata.get(
            "label_status", "in_scope" if task.gold_diagnosis is not None else "out_of_scope"
        ),
        "category": task.metadata.get("direct_category") or task.metadata.get("category"),
        "label_leaked": bool(task.metadata.get("label_leaked", False)),
    }
    started = time.perf_counter()
    try:
        report = orchestrator.analyze_text_case(task.task_id, task.prompt)
    except Exception as error:  # a crash is a result, not a reason to stop the run
        record.update(error=f"{type(error).__name__}: {error}"[:300], seconds=time.perf_counter() - started)
        return record
    ranked = [(entry.slug, float(entry.posterior)) for entry in report.differential.ranked]
    from evidence.finding_families import family_counts, max_family_count

    record.update(
        max_family_count=max_family_count(report.context.findings),
        family_counts=dict(family_counts(report.context.findings)),
        unlisted_mass=report.differential.unlisted_mass,
        prior_cell=report.differential.prior_source,
        ranked=ranked,
        top1=ranked[0][0] if ranked else None,
        top_posterior=ranked[0][1] if ranked else 0.0,
        gold_posterior=next((p for slug, p in ranked if slug == task.gold_diagnosis), 0.0),
        gold_considered=any(slug == task.gold_diagnosis for slug, _ in ranked),
        needs_clinician_review=bool(report.decision_quality.needs_clinician_review),
        open_world_triggered=bool(report.reasoning_runtime.open_world_triggered),
        top_test=report.next_best_tests[0].slug if report.next_best_tests else None,
        seconds=time.perf_counter() - started,
    )
    return record


def run_tasks(
    tasks: Sequence[BenchmarkTask],
    orchestrator: Any | None = None,
    progress: Callable[[int, int], None] | None = None,
    empirical_priors: bool = False,
    heuristic_multipliers: bool | None = None,
    family_damping_alpha: float | None = None,
) -> list[dict[str, Any]]:
    orchestrator = orchestrator or build_offline_orchestrator(
        empirical_priors=empirical_priors, heuristic_multipliers=heuristic_multipliers,
        family_damping_alpha=family_damping_alpha,
    )
    records = []
    for index, task in enumerate(tasks, start=1):
        records.append(run_case(orchestrator, task))
        if progress:
            progress(index, len(tasks))
    return records


# --------------------------------------------------------------------------------------------- metrics


def _rate(values: Iterable[bool]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def multiclass_brier(ranked: Sequence[tuple[str, float]], gold: str | None, unlisted: float | None = None) -> float:
    """Sum over classes of (p - y)^2, including the explicit "not in the catalog" class.

    ``gold`` None means the truth is outside the catalog. Unranked classes have p = 0; in closed-world mode the
    unlisted class has p = 0, so an out-of-scope case can never score better than sum(p^2) + 1.
    """
    probabilities = dict(ranked)
    score = sum((p - (1.0 if slug == gold else 0.0)) ** 2 for slug, p in probabilities.items())
    if gold is not None and gold not in probabilities:
        score += 1.0
    score += ((unlisted or 0.0) - (1.0 if gold is None else 0.0)) ** 2
    return score


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool], bins: int = ECE_BINS) -> float | None:
    if not confidences:
        return None
    buckets: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for confidence, hit in zip(confidences, correct, strict=True):
        buckets[min(int(confidence * bins), bins - 1)].append((confidence, hit))
    total = len(confidences)
    return sum(
        (len(items) / total) * abs(sum(c for c, _ in items) / len(items) - sum(h for _, h in items) / len(items))
        for items in buckets.values()
    )


def _in_scope_block(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    top1_hits = [r["top1"] == r["gold"] for r in records]
    return {
        "n": len(records),
        "gate_recall": _rate(r["gold_considered"] for r in records),
        "top1_accuracy": _rate(top1_hits),
        "top3_accuracy": _rate(r["gold"] in [slug for slug, _ in r["ranked"][:3]] for r in records),
        "mean_gold_posterior": _mean(r["gold_posterior"] for r in records),
        "brier": _mean(multiclass_brier(r["ranked"], r["gold"], r.get("unlisted_mass")) for r in records),
        "gold_log_loss": _mean(-math.log(max(r["gold_posterior"], LOG_LOSS_FLOOR)) for r in records),
        "ece_top1": expected_calibration_error([r["top_posterior"] for r in records], top1_hits),
        "mean_top_posterior": _mean(r["top_posterior"] for r in records),
        "review_flag_rate": _rate(r["needs_clinician_review"] for r in records),
        "mean_unlisted_mass": _mean(r["unlisted_mass"] for r in records if r.get("unlisted_mass") is not None),
    }


def _oos_block(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    return {
        "n": len(records),
        "mean_top_posterior": _mean(r["top_posterior"] for r in records),
        "confident_rate": _rate(r["top_posterior"] >= CONFIDENT_THRESHOLD for r in records),
        "very_confident_rate": _rate(r["top_posterior"] >= VERY_CONFIDENT_THRESHOLD for r in records),
        "review_flag_rate": _rate(r["needs_clinician_review"] for r in records),
        "silent_confident_error_rate": _rate(
            r["top_posterior"] >= CONFIDENT_THRESHOLD and not r["needs_clinician_review"] for r in records
        ),
        "mean_unlisted_mass": _mean(r["unlisted_mass"] for r in records if r.get("unlisted_mass") is not None),
        "brier_truth_unlisted": _mean(multiclass_brier(r["ranked"], None, r.get("unlisted_mass")) for r in records),
        "log_loss_truth_unlisted": _mean(
            -math.log(max(r.get("unlisted_mass") or 0.0, LOG_LOSS_FLOOR)) for r in records
        ),
        "top1_predictions": dict(Counter(r["top1"] for r in records).most_common()),
    }


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ambiguous = [r for r in records if r.get("label_status") == "ambiguous"]
    completed = [r for r in records if "error" not in r and r.get("label_status") != "ambiguous"]
    in_scope = [r for r in completed if r["in_scope"]]
    oos = [r for r in completed if not r["in_scope"]]

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({r["category"] for r in completed}):
        rows = [r for r in completed if r["category"] == category]
        by_category[category] = _in_scope_block(rows) if rows[0]["in_scope"] else _oos_block(rows)

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in in_scope:
        confusion[r["gold"]][r["top1"] or "none"] += 1

    return {
        "n_cases": len(records),
        "n_errors": sum("error" in r for r in records),
        "n_ambiguous_excluded": len(ambiguous),
        "error_types": dict(Counter(r["error"].split(":")[0] for r in records if "error" in r)),
        "splits": dict(Counter(r["split"] for r in records)),
        "in_scope": _in_scope_block(in_scope),
        "in_scope_label_not_stated": _in_scope_block([r for r in in_scope if not r["label_leaked"]]),
        "in_scope_label_stated": _in_scope_block([r for r in in_scope if r["label_leaked"]]),
        "out_of_scope": _oos_block(oos),
        "by_category": by_category,
        "confusion_top1": {gold: dict(row) for gold, row in confusion.items()},
        "mean_seconds_per_case": _mean(r["seconds"] for r in records),
    }


# ---------------------------------------------------------------------------------------------- report


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_markdown(summary: dict[str, Any], title: str) -> str:
    lines = [f"# {title}", ""]
    lines.append(
        f"Cases: {summary['n_cases']} (errors: {summary['n_errors']}; ambiguous labels excluded: "
        f"{summary.get('n_ambiguous_excluded', 0)}); splits: {summary['splits']}"
    )
    lines.append(f"Mean seconds/case: {_fmt(summary['mean_seconds_per_case'])}")
    for key, heading in (
        ("in_scope", "In scope: all"),
        ("in_scope_label_not_stated", "In scope: diagnosis NOT stated in the input text"),
        ("in_scope_label_stated", "In scope: diagnosis stated in the input text"),
        ("out_of_scope", "Out of scope (no hypothesis in the engine)"),
    ):
        block = summary[key]
        lines += ["", f"## {heading}", "", "| metric | value |", "|---|---|"]
        lines += [f"| {metric} | {_fmt(value)} |" for metric, value in block.items() if not isinstance(value, dict)]
        if "top1_predictions" in block:
            lines.append(f"\nTop-1 calls on out-of-scope cases: {block['top1_predictions']}")
    lines += ["", "## By category", "", "| category | n | gate recall | top-1 | top-3 | silent confident error |", "|---|---|---|---|---|---|"]
    for category, block in summary["by_category"].items():
        lines.append(
            f"| {category} | {block['n']} | {_fmt(block.get('gate_recall'))} | {_fmt(block.get('top1_accuracy'))} "
            f"| {_fmt(block.get('top3_accuracy'))} | {_fmt(block.get('silent_confident_error_rate'))} |"
        )
    lines += ["", "## Top-1 confusion (gold -> predicted)", ""]
    for gold, row in summary["confusion_top1"].items():
        lines.append(f"- {gold}: {dict(sorted(row.items(), key=lambda kv: -kv[1]))}")
    return "\n".join(lines) + "\n"


def write_outputs(records: Sequence[dict[str, Any]], summary: dict[str, Any], out_dir: Path, title: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(summary, title), encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------------------------------------- CLI


def _load(dataset: str, root: str | None, split: str) -> list[BenchmarkTask]:
    if dataset == "direct":
        from datasets.adapters.direct import load_direct_tasks

        return load_direct_tasks(root, split=split)
    if dataset == "sdbench":
        from datasets.adapters.sdbench import load_sdbench_tasks

        return load_sdbench_tasks(root, split=split)
    raise ValueError(f"Unknown dataset: {dataset}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["direct", "sdbench"])
    parser.add_argument("--root", default=None, help="dataset folder (or set the dataset's env var)")
    parser.add_argument(
        "--split",
        default=None,
        help="direct: dev|test|all (default dev). sdbench: train|validation|test|published|all (default train)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--empirical-priors", action="store_true", help="use MIMIC-IV-ED complaint-conditioned priors")
    parser.add_argument("--heuristic-multipliers", choices=["auto", "on", "off"], default="auto",
                        help="auto = follow the mode (off in open world, on in closed world)")
    parser.add_argument("--no-heuristic-multipliers", action="store_true", help="T1 ablation (same as --heuristic-multipliers off)")
    parser.add_argument("--family-damping-alpha", type=float, default=None, help="T2 within-family damping")
    parser.add_argument("--out", default=None, help="output folder (default: gitignored artifacts/evals/credentialed/...)")
    args = parser.parse_args(argv)

    logging.disable(logging.INFO)  # the orchestrator logs every gate decision; keep the run readable
    args.split = args.split or {"direct": "dev", "sdbench": "train"}[args.dataset]
    tasks = _load(args.dataset, args.root, args.split)[: args.limit]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    multipliers = None if args.heuristic_multipliers == "auto" else args.heuristic_multipliers == "on"
    if args.no_heuristic_multipliers:
        multipliers = False
    tag = (f"{args.split}{'_empirical' if args.empirical_priors else ''}"
           f"{'' if multipliers is None else ('_mult' if multipliers else '_nomult')}"
           f"{f'_alpha{args.family_damping_alpha}' if args.family_damping_alpha else ''}")
    out_dir = Path(args.out) if args.out else DEFAULT_OUTPUT_ROOT / args.dataset / f"{stamp}_{tag}"

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total}", flush=True)

    print(f"Running {len(tasks)} {args.dataset} tasks (split={args.split}) offline...")
    records = run_tasks(tasks, progress=progress, empirical_priors=args.empirical_priors,
                        heuristic_multipliers=multipliers, family_damping_alpha=args.family_damping_alpha)
    summary = summarize(records)
    title = f"PRIORI-X offline diagnostic eval: {args.dataset} ({tag})"
    write_outputs(records, summary, out_dir, title)
    print(render_markdown(summary, title))
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
