"""Cost-aware sequential diagnosis on SDBench cases (deterministic gatekeeper, no LLM).

Protocol per case:
  round 0  the opening vignette (one clinician visit is always charged, as in SDBench: visits = rounds + 1)
  round 1  history & physical: one information-gathering round (+$300)
  round 2+ PRIORI-X orders up to ``batch_size`` tests it rates "worth_it_now" (+$300 per round + chargemaster price
           per test), the gatekeeper returns results, and the engine re-analyzes; it stops when no test is worth
           ordering or ``max_test_rounds`` is reached.

The policy (which tests to order) does not depend on the stopping threshold, so each case runs once to full depth
while the engine state is recorded after every round. The accuracy-vs-cost curve is then read off by cutting
every trajectory at the first round where the engine's leading call -- a named diagnosis, or "not in my catalog"
in open-world mode -- reaches probability tau.

Scoring: an in-scope case is correct when the committed diagnosis is the gold one; an out-of-scope case is
correct when the engine commits to "not in my catalog". Not comparable to published SDBench numbers (different
gatekeeper, no LLM judge, 12-disease catalog); see sequential/gatekeeper.py.

    PRIORI_ENABLE_MIMIC=true python -m eval.sequential_eval --root <SDBench folder> --split train [--empirical-priors]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets.adapters.sdbench import SPLIT_GROUPS, map_diagnosis, resolve_sdbench_file
from eval.diagnostic_eval import DEFAULT_OUTPUT_ROOT, build_offline_orchestrator
from evidence.complaints import parse_presentation
from sequential import result_parser
from sequential.gatekeeper import Gatekeeper
from evidence.pricing import CLINICIAN_VISIT_COST, PriceSnapshot, default_price_snapshot

UNLISTED = "__not_in_catalog__"
TAUS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)
NON_BILLABLE = ("telemetry", "nih stroke scale", "nihss", "dysphagia screen", "discharge lab", "admission lab",
                "estgfr", "egfr", "vital", "monitoring")


def _state(report: Any) -> dict[str, Any]:
    ranked = report.differential.ranked
    top_slug, top_p = (ranked[0].slug, float(ranked[0].posterior)) if ranked else (None, 0.0)
    unlisted = report.differential.unlisted_mass
    if unlisted is not None and unlisted >= top_p:
        call, call_p = UNLISTED, float(unlisted)
    else:
        call, call_p = top_slug, top_p
    return {"top_named": top_slug, "top_named_p": top_p, "unlisted": unlisted, "call": call, "call_p": call_p,
            "ranked": [(e.slug, round(float(e.posterior), 4)) for e in ranked[:5]]}


def _analyze(orchestrator: Any, case_id: str, text: str, structured: dict, ordered: list[str]) -> Any:
    from llm.extraction import extract_context_from_text

    context = extract_context_from_text(case_id, text)  # no settings -> offline keyword extractor only
    by_key = {finding.key: finding for finding in context.findings}
    by_key.update(structured)  # a resulted lab overrides anything inferred from text
    context = context.model_copy(update={
        "findings": list(by_key.values()),
        "completed_tests": sorted(set(context.completed_tests) | set(ordered)),
    })
    return orchestrator.analyze_context(context)


def run_case(orchestrator: Any, record: dict, prices: PriceSnapshot, *, batch_size: int, max_test_rounds: int,
             missing: str) -> dict[str, Any]:
    gold, status = map_diagnosis(str(record.get("final_diagnosis", "")))
    case_id = f"sdbench-{record['case_id']}"
    out: dict[str, Any] = {"task_id": case_id, "split": next(iter(record.get("case_sets") or ["?"])),
                           "gold": gold if status == "in_scope" else None, "label_status": status}
    gatekeeper = Gatekeeper(str(record.get("full_text", "")), missing=missing)
    text = str(record.get("case_summary", ""))
    age_years = parse_presentation(text).age_years
    structured: dict = {}
    ordered: list[str] = []
    cost = CLINICIAN_VISIT_COST  # the initial visit
    trajectory = []
    started = time.perf_counter()
    try:
        report = _analyze(orchestrator, case_id, text, structured, ordered)
        trajectory.append({"round": 0, "cost": cost, "tests": [], **_state(report)})

        history = gatekeeper.history_and_exam()
        text = f"{text}\n\n{history}" if history else text
        cost += CLINICIAN_VISIT_COST
        report = _analyze(orchestrator, case_id, text, structured, ordered)
        trajectory.append({"round": 1, "cost": cost, "tests": [], **_state(report)})

        unavailable = 0
        stop_reason = "max_rounds"
        for round_index in range(2, 2 + max_test_rounds):
            batch = [t.slug for t in report.next_best_tests
                     if t.slug not in ordered and t.disposition == "worth_it_now"][:batch_size]
            if not batch:
                stop_reason = "no_test_worth_ordering"
                break
            cost += CLINICIAN_VISIT_COST
            for slug in batch:
                ordered.append(slug)
                cost += prices.priorix_test_cost(slug) or 0.0
                result = gatekeeper.act(slug)
                if not result.available:  # not_in_record: charged, uninformative (LR = 1)
                    unavailable += 1
                    continue
                parsed, residual = result_parser.parse(result, age_years)
                for finding in parsed:
                    structured[finding.key] = finding
                if residual:
                    text = f"{text}\n\n{residual}"
            report = _analyze(orchestrator, case_id, text, structured, ordered)
            trajectory.append({"round": round_index, "cost": round(cost, 2), "tests": list(batch), **_state(report)})
        out.update(trajectory=trajectory, ordered=ordered, unavailable_tests=unavailable, stop_reason=stop_reason)
    except Exception as error:  # a crash is a result, not a reason to stop the run
        out.update(error=f"{type(error).__name__}: {error}"[:300], trajectory=trajectory)
    out["seconds"] = time.perf_counter() - started

    actual = [t["name"] for t in record.get("tests") or [] if not any(k in t["name"].lower() for k in NON_BILLABLE)]
    priced = [prices.actual_test_cost(name) for name in actual]
    visits = record.get("estimated_clinician_visits") or 1
    out["actual_workup"] = {
        "cost_lower_bound": round(CLINICIAN_VISIT_COST * visits + sum(p for p in priced if p is not None), 2),
        "n_tests": len(actual),
        "n_priced": sum(p is not None for p in priced),
    }
    return out


def cut(trajectory: list[dict], tau: float) -> dict:
    for point in trajectory:
        if point["call_p"] >= tau:
            return point
    return trajectory[-1]


def correct(point: dict, gold: str | None) -> bool:
    return point["call"] == (gold if gold is not None else UNLISTED)


def sweep(cases: Sequence[dict], taus: Sequence[float] = TAUS) -> list[dict]:
    scored = [c for c in cases if "error" not in c and c["label_status"] != "ambiguous" and c["trajectory"]]
    rows = []
    for tau in taus:
        points = [(c, cut(c["trajectory"], tau)) for c in scored]
        in_scope = [(c, p) for c, p in points if c["gold"] is not None]
        oos = [(c, p) for c, p in points if c["gold"] is None]

        def mean(values):
            values = list(values)
            return sum(values) / len(values) if values else None

        rows.append({
            "tau": tau,
            "n": len(points),
            "in_scope_accuracy": mean(correct(p, c["gold"]) for c, p in in_scope),
            "oos_abstention": mean(correct(p, None) for c, p in oos),
            "overall_correct": mean(correct(p, c["gold"]) for c, p in points),
            "mean_cost_all": mean(p["cost"] for _, p in points),
            "mean_cost_in_scope": mean(p["cost"] for _, p in in_scope),
            "mean_tests_in_scope": mean(sum(len(q["tests"]) for q in c["trajectory"] if q["round"] <= p["round"])
                                        for c, p in in_scope),
            "mean_rounds": mean(p["round"] for _, p in points),
        })
    return rows


def summarize(cases: Sequence[dict]) -> dict[str, Any]:
    scored = [c for c in cases if "error" not in c and c["label_status"] != "ambiguous"]
    in_scope = [c for c in scored if c["gold"] is not None]

    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    ordered_tests = sum(len(c.get("ordered", [])) for c in scored)
    return {
        "n_cases": len(cases),
        "n_errors": sum("error" in c for c in cases),
        "n_ambiguous_excluded": sum(c["label_status"] == "ambiguous" for c in cases),
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(scored) - len(in_scope),
        "sweep": sweep(cases),
        "actual_workup_cost_lower_bound_in_scope": mean(c["actual_workup"]["cost_lower_bound"] for c in in_scope),
        "actual_workup_cost_lower_bound_all": mean(c["actual_workup"]["cost_lower_bound"] for c in scored),
        "actual_workup_priced_fraction": (
            sum(c["actual_workup"]["n_priced"] for c in scored) / max(sum(c["actual_workup"]["n_tests"] for c in scored), 1)
        ),
        "test_unavailable_rate": sum(c.get("unavailable_tests", 0) for c in scored) / max(ordered_tests, 1),
        "mean_tests_ordered_full_depth": mean(len(c.get("ordered", [])) for c in scored),
        "stop_reasons": {reason: sum(c.get("stop_reason") == reason for c in scored)
                         for reason in ("no_test_worth_ordering", "max_rounds")},
        "mean_seconds_per_case": mean(c["seconds"] for c in cases),
    }


def render_markdown(summary: dict[str, Any], title: str) -> str:
    def fmt(value, money=False):
        if value is None:
            return "n/a"
        return f"${value:,.0f}" if money else f"{value:.2f}"

    lines = [f"# {title}", "",
             f"Cases {summary['n_cases']} (in scope {summary['n_in_scope']}, out of scope {summary['n_out_of_scope']}, "
             f"ambiguous excluded {summary['n_ambiguous_excluded']}, errors {summary['n_errors']}).",
             f"Test results unavailable in the record: {summary['test_unavailable_rate']:.0%} of orders "
             f"(charged, no information).",
             f"Clinicians' actual workup, lower bound (priced fraction {summary['actual_workup_priced_fraction']:.0%}): "
             f"{fmt(summary['actual_workup_cost_lower_bound_in_scope'], True)} per in-scope case, "
             f"{fmt(summary['actual_workup_cost_lower_bound_all'], True)} per case overall.",
             "", "| tau | in-scope accuracy | OOS 'not in catalog' | overall correct | mean cost (all) | "
             "mean cost (in scope) | tests (in scope) | rounds |", "|---|---|---|---|---|---|---|---|"]
    for row in summary["sweep"]:
        lines.append(
            f"| {row['tau']:.2f} | {fmt(row['in_scope_accuracy'])} | {fmt(row['oos_abstention'])} | "
            f"{fmt(row['overall_correct'])} | {fmt(row['mean_cost_all'], True)} | {fmt(row['mean_cost_in_scope'], True)} | "
            f"{fmt(row['mean_tests_in_scope'])} | {fmt(row['mean_rounds'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    import os

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", default="sdbench", choices=["sdbench"])
    parser.add_argument("--lam-grid", nargs="+", type=float, default=None,
                        help="T8: run the VOI policy over this lambda grid plus baselines (eval/cost_curve.py)")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--loss-grid", nargs="+", type=float, default=None,
                        help="also run the expected-loss policy at these dollars-per-harm-unit values")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--root", default=None)
    parser.add_argument("--split", default="train", choices=sorted(SPLIT_GROUPS))
    parser.add_argument("--empirical-priors", action="store_true")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-test-rounds", type=int, default=5)
    parser.add_argument("--missing", default="no_info", choices=["no_info", "assume_normal"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.lam_grid:
        from eval.cost_curve import main as cost_curve_main

        return cost_curve_main(args)
    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("SDBench is credentialed MIMIC-derived data. Set PRIORI_ENABLE_MIMIC=true to opt in.")

    logging.disable(logging.INFO)
    records = json.loads(resolve_sdbench_file(args.root).read_text(encoding="utf-8"))
    wanted = set(SPLIT_GROUPS[args.split])
    records = [r for r in records if any(s in wanted for s in (r.get("case_sets") or []))][: args.limit]
    orchestrator = build_offline_orchestrator(empirical_priors=args.empirical_priors)
    prices = default_price_snapshot()
    tag = f"{args.split}_{'open' if args.empirical_priors else 'closed'}_b{args.batch_size}_{args.missing}"
    out_dir = Path(args.out) if args.out else DEFAULT_OUTPUT_ROOT / "sequential" / \
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            case = run_case(orchestrator, record, prices, batch_size=args.batch_size,
                            max_test_rounds=args.max_test_rounds, missing=args.missing)
            cases.append(case)
            handle.write(json.dumps(case) + "\n")
            if index % 25 == 0 or index == len(records):
                print(f"  {index}/{len(records)}", flush=True)
    summary = summarize(cases)
    summary["config"] = {**vars(args), "price_source": prices.source, "price_source_last_modified": prices.source_last_modified}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    title = f"PRIORI-X cost-aware sequential diagnosis on SDBench ({tag})"
    (out_dir / "report.md").write_text(render_markdown(summary, title), encoding="utf-8")
    print(render_markdown(summary, title))
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
