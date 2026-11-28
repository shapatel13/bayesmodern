"""Cost-aware sequential runner: VOI policy over a lambda grid plus baselines, on SDBench cases (T8).

    PRIORI_ENABLE_MIMIC=true python -m eval.sequential_eval sdbench --root <SDBench folder> --split train \\
        --lam-grid 0 1e-5 2e-5 5e-5 1e-4 2e-4 5e-4 1e-3

Protocol per case: opening vignette (one visit charged) -> history & physical (one round, $300) -> tests chosen by
the policy, each costing its chargemaster price plus one $300 round, results from the deterministic gatekeeper and
the T6 result parser, posterior from the engine after every result. Absent tests are charged and uninformative.

Policies / baselines (same cases, same prices):
- ``voi@lam``: value-of-information policy (sequential/policy.py), stops when no test has positive net value.
- ``loss@d``: expected-loss policy (core/expected_loss.py) over the joint comorbidity model; ``d`` = dollars per
  harm unit. Orders the test that most lowers expected harm net of price and test risk; stops when none does.
Every point also records the joint model's treatment set (diagnoses above their Pauker-Kassirer threshold), so
each policy is scored on whether the true diagnosis would be treated, not only on the single top call.
- ``cheapest``: cheapest remaining test first; one curve point per step.
- ``entropy``: largest expected entropy reduction, cost ignored; one point per step.
- ``random@seed``: random order (10 seeds); one point per step.
- ``vignette``: opening vignette only (step 0 of any trajectory).
- ``actual``: the clinicians' recorded workup: every catalog test present in the record revealed; cost = priced
  recorded test list + recorded visits (lower bound). Also the information ceiling for this engine.

Per-case outputs go to the gitignored credentialed folder; only aggregates are printed.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.stats import bin_gap, wilson_ci

DEFAULT_LAMS = (0.0, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3)
BASELINE_STEPS = 8
RANDOM_SEEDS = 10
MAX_STEPS = 20
OTHER = "__other__"
# Reference markers from the PhysioNet MIMIC-IV-Ext-SDBench page (read 2026-11-24): 325 validation + test cases,
# LLM gatekeeper, LLM judge. Not head-to-head with this deterministic protocol.
MAI_DXO_MARKERS = (
    {"label": "GPT-5 baseline agent", "accuracy": 0.766, "cost": 4240.0},
    {"label": "DxO, no budget constraint", "accuracy": 0.803, "cost": 4980.0},
)

_ORCH = None


def _worker_init(empirical: bool) -> None:
    global _ORCH
    import logging

    logging.disable(logging.INFO)
    from eval.diagnostic_eval import build_offline_orchestrator

    _ORCH = build_offline_orchestrator(empirical_priors=empirical)


def _posterior(report) -> dict[str, float]:
    post = {e.slug: float(e.posterior) for e in report.differential.ranked}
    unlisted = report.differential.unlisted_mass
    if unlisted is not None:
        post[OTHER] = float(unlisted)
    total = sum(post.values())
    return {k: v / total for k, v in post.items()} if total > 0 else post


def _point(step: int, cost: float, tests: list[str], report) -> dict[str, Any]:
    from core.comorbidity import from_report
    from core.expected_loss import bayes_risk

    post = _posterior(report)
    call = max(post, key=post.get) if post else None
    joint = from_report(report)
    risk = bayes_risk(joint.marginals, joint.diseases)
    return {"step": step, "cost": round(cost, 2), "tests": tests, "call": call,
            "call_p": round(post.get(call, 0.0), 4) if call else 0.0,
            "post": {k: round(v, 5) for k, v in sorted(post.items(), key=lambda kv: -kv[1])[:8]},
            "treat": risk.treat, "risk": round(risk.total, 3),
            "joint": {d: round(joint.marginals[d], 4) for d in joint.diseases}}


def run_policy_case(job: tuple[dict, str, float, int]) -> dict[str, Any]:
    record, policy, lam, seed = job
    from datasets.adapters.sdbench import map_diagnosis
    from eval.sequential_eval import NON_BILLABLE, _analyze
    from evidence.complaints import parse_presentation
    from evidence.cost_catalog import TEST_CATALOG
    from evidence.pricing import CLINICIAN_VISIT_COST, default_price_snapshot
    from sequential import policy as voi
    from sequential import result_parser
    from sequential.gatekeeper import Gatekeeper

    gold, status = map_diagnosis(str(record.get("final_diagnosis", "")))
    case_id = f"sdbench-{record['case_id']}"
    out: dict[str, Any] = {"task_id": case_id, "policy": policy, "lam": lam, "seed": seed,
                           "gold": gold if status == "in_scope" else None, "label_status": status}
    started = time.perf_counter()
    gate = Gatekeeper(str(record.get("full_text", "")))
    text = str(record.get("case_summary", ""))
    age = parse_presentation(text).age_years
    structured: dict = {}
    ordered: list[str] = []
    rng = random.Random(seed)
    prices = default_price_snapshot()
    try:
        cost = CLINICIAN_VISIT_COST
        report = _analyze(_ORCH, case_id, text, structured, ordered)
        trajectory = [_point(0, cost, [], report)]
        visit = gate.act("visit")
        if visit.text:
            text = f"{text}\n\n{visit.text}"
        cost += CLINICIAN_VISIT_COST
        report = _analyze(_ORCH, case_id, text, structured, ordered)
        trajectory.append(_point(1, cost, [], report))

        def reveal(slug: str) -> bool:
            nonlocal text
            result = gate.act(slug)
            if not result.available:
                return False
            parsed, residual = result_parser.parse(result, age)
            for finding in parsed:
                structured[finding.key] = finding
            if residual:
                text = f"{text}\n\n{residual}"
            return True

        if policy == "actual":
            for slug in TEST_CATALOG:
                if reveal(slug):
                    ordered.append(slug)
            report = _analyze(_ORCH, case_id, text, structured, ordered)
            actual = [t["name"] for t in record.get("tests") or [] if not any(k in t["name"].lower() for k in NON_BILLABLE)]
            actual_cost = CLINICIAN_VISIT_COST * (record.get("estimated_clinician_visits") or 1) + sum(
                c for c in (prices.actual_test_cost(n) for n in actual) if c is not None)
            trajectory.append(_point(2, actual_cost, list(ordered), report))
        else:
            limit = MAX_STEPS if policy in {"voi", "loss"} else BASELINE_STEPS
            unavailable = 0
            for step in range(2, 2 + limit):
                post = _posterior(report)
                named = [k for k in post if k != OTHER]
                models = [voi.build_test_model(t, named, t.direct_cost) for s, t in TEST_CATALOG.items() if s not in ordered]
                if not models:
                    break
                if policy == "voi":
                    slug, _ = voi.choose(post, models, lam)
                elif policy == "loss":
                    from core.expected_loss import choose as loss_choose

                    candidates = {e.slug: float(e.posterior) for e in report.differential.ranked}
                    remaining = [t for s, t in TEST_CATALOG.items() if s not in ordered]
                    slug, _ = loss_choose(report.context.findings, candidates, parse_presentation(text).complaint,
                                          remaining, dollars_per_unit=lam)
                elif policy == "cheapest":
                    slug = min(models, key=lambda m: (m.cost, m.slug)).slug
                elif policy == "entropy":
                    slug = max(models, key=lambda m: (voi.expected_entropy_reduction(post, m.lik), -m.cost, m.slug)).slug
                else:  # random
                    slug = rng.choice(sorted(m.slug for m in models))
                if slug == "commit":
                    break
                model = next(m for m in models if m.slug == slug)
                cost += model.cost
                ordered.append(slug)
                if not reveal(slug):
                    unavailable += 1
                report = _analyze(_ORCH, case_id, text, structured, ordered)
                trajectory.append(_point(step, cost, [slug], report))
            out["unavailable_tests"] = unavailable
        out["trajectory"] = trajectory
    except Exception as error:  # a crash is a result
        out["error"] = f"{type(error).__name__}: {error}"[:300]
    out["seconds"] = round(time.perf_counter() - started, 2)
    return out


# ------------------------------------------------------------------------------------------------- metrics

def _bootstrap_mean_ci(values: Sequence[float], resamples: int = 2000, seed: int = 17) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def point_metrics(points: Sequence[tuple[dict, dict]]) -> dict[str, Any]:
    """``points`` = [(case, trajectory point)] for one curve point."""
    in_scope = [(c, p) for c, p in points if c["gold"]]
    oos = [(c, p) for c, p in points if not c["gold"]]
    hits = sum(p["call"] == c["gold"] for c, p in in_scope)
    costs = [p["cost"] for _, p in points]
    brier_terms = []
    pairs = []
    for c, p in points:
        truth = c["gold"] or OTHER
        classes = set(p["post"]) | {truth}
        brier_terms.append(sum((p["post"].get(k, 0.0) - (1.0 if k == truth else 0.0)) ** 2 for k in classes))
        pairs += [(p["post"].get(k, 0.0), k == truth) for k in classes]
    ci = wilson_ci(hits, len(in_scope))
    cost_ci = _bootstrap_mean_ci(costs) if costs else (None, None)
    return {
        "n": len(points), "n_in_scope": len(in_scope),
        "top1_in_scope": hits / len(in_scope) if in_scope else None, "top1_ci": ci,
        "mean_cost": sum(costs) / len(costs) if costs else None, "mean_cost_ci": cost_ci,
        "mean_cost_in_scope": sum(p["cost"] for _, p in in_scope) / len(in_scope) if in_scope else None,
        "brier_all": sum(brier_terms) / len(brier_terms) if brier_terms else None,
        "oos_other_probability": sum(p["post"].get(OTHER, 0.0) for _, p in oos) / len(oos) if oos else None,
        "oos_confident_error": (sum(p["call"] != OTHER and p["call_p"] >= 0.5 for _, p in oos) / len(oos)) if oos else None,
        "gap_70_90": bin_gap(pairs, 0.7, 0.9),
        "gold_treated": (sum(c["gold"] in p.get("treat", []) for c, p in in_scope) / len(in_scope)) if in_scope else None,
        "mean_treated": sum(len(p.get("treat", [])) for _, p in points) / len(points) if points else None,
        "mean_risk": sum(p.get("risk", 0.0) for _, p in points) / len(points) if points else None,
        "mean_tests": sum(len([q for q in c["trajectory"] if q["step"] >= 2 and q["step"] <= p["step"]]) for c, p in points) / len(points)
        if points else None,
    }


def curves(cases_by_config: dict[str, list[dict]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for config, cases in cases_by_config.items():
        scored = [c for c in cases if "error" not in c and c["label_status"] != "ambiguous" and c.get("trajectory")]
        if config.startswith(("voi@", "loss@")) or config == "actual":
            out[config] = [{"config": config, **point_metrics([(c, c["trajectory"][-1]) for c in scored])}]
        else:
            steps = range(0, BASELINE_STEPS + 2)
            out[config] = [{"config": config, "step": k,
                            **point_metrics([(c, c["trajectory"][min(k, len(c["trajectory"]) - 1)]) for c in scored])}
                           for k in steps]
    random_configs = [k for k in out if k.startswith("random@")]
    if random_configs:  # mean and range over seeds, per step
        merged = []
        for k in range(BASELINE_STEPS + 2):
            rows = [out[cfg][k] for cfg in random_configs]
            accs = [r["top1_in_scope"] for r in rows]
            costs = [r["mean_cost"] for r in rows]
            merged.append({**rows[0], "config": "random", "top1_in_scope": sum(accs) / len(accs),
                           "top1_range": (min(accs), max(accs)), "mean_cost": sum(costs) / len(costs),
                           "mean_cost_ci": (min(costs), max(costs)),  # range across seeds, not a bootstrap CI
                           "brier_all": sum(r["brier_all"] for r in rows) / len(rows)})
        for cfg in random_configs:
            out.pop(cfg)
        out["random"] = merged
    out["vignette"] = [{**out["cheapest"][0], "config": "vignette"}] if "cheapest" in out else []
    return out


def render(curve_table: dict[str, list[dict]], title: str, n_cases: int) -> str:
    def f(v, money=False):
        if v is None:
            return "n/a"
        return f"${v:,.0f}" if money else f"{v:.3f}"

    lines = [f"# {title}", "", f"Scored cases: {n_cases} (ambiguous labels excluded).", "",
             "| policy | point | in-scope top-1 [95% CI] | mean cost [95% CI] | Brier (all) | OOS P(other) | "
             "OOS confident error | tests | true dx treated | treatments/case |", "|---|---|---|---|---|---|---|---|---|---|"]
    for config, rows in curve_table.items():
        for row in rows:
            ci, cci = row["top1_ci"], row["mean_cost_ci"]
            acc = f"{f(row['top1_in_scope'])} [{f(ci[0])}, {f(ci[1])}]"
            if "top1_range" in row:
                acc = f"{f(row['top1_in_scope'])} (seed range {f(row['top1_range'][0])}-{f(row['top1_range'][1])})"
            lines.append(
                f"| {config} | {row.get('step', '-')} | {acc} | {f(row['mean_cost'], True)} "
                f"[{f(cci[0], True)}, {f(cci[1], True)}] | {f(row['brier_all'])} | {f(row['oos_other_probability'])} | "
                f"{f(row['oos_confident_error'])} | {f(row['mean_tests'])} | {f(row.get('gold_treated'))} | "
                f"{f(row.get('mean_treated'))} |")
    lines += ["", "Reference (not head-to-head; LLM gatekeeper and judge, 325 validation + test cases, PhysioNet page): "
              + "; ".join(f"{m['label']} {m['accuracy']:.1%} at ${m['cost']:,.0f}" for m in MAI_DXO_MARKERS)]
    return "\n".join(lines) + "\n"


def main(args) -> int:
    from datasets.adapters.sdbench import SPLIT_GROUPS, resolve_sdbench_file

    if os.getenv("PRIORI_ENABLE_MIMIC", "false").lower() != "true":
        raise SystemExit("SDBench is credentialed MIMIC-derived data. Set PRIORI_ENABLE_MIMIC=true to opt in.")
    records = json.loads(resolve_sdbench_file(args.root).read_text(encoding="utf-8"))
    wanted = set(SPLIT_GROUPS[args.split])
    records = [r for r in records if any(s in wanted for s in (r.get("case_sets") or []))][: args.limit]
    configs = [("voi", lam, 0) for lam in args.lam_grid] + [("loss", d, 0) for d in (args.loss_grid or [])]
    if not args.no_baselines:
        configs += [("cheapest", 0.0, 0), ("entropy", 0.0, 0), ("actual", 0.0, 0)]
        configs += [("random", 0.0, seed) for seed in range(RANDOM_SEEDS)]
    jobs = [(r, p, lam, seed) for p, lam, seed in configs for r in records]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    repo_root = Path(__file__).resolve().parents[2]  # never write credentialed outputs relative to the cwd
    out_dir = Path(args.out) if args.out else repo_root / "artifacts/evals/credentialed/cost_curve" / f"{stamp}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(records)} cases x {len(configs)} configs = {len(jobs)} jobs on {args.workers} workers", flush=True)
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init, initargs=(True,)) as pool:
        for index, result in enumerate(pool.map(run_policy_case, jobs, chunksize=4), start=1):
            results.append(result)
            if index % 200 == 0 or index == len(jobs):
                print(f"  {index}/{len(jobs)}", flush=True)
    by_config: dict[str, list[dict]] = {}
    for r in results:
        key = f"{r['policy']}@{r['lam']:g}" if r["policy"] in {"voi", "loss"} else (f"random@{r['seed']}" if r["policy"] == "random" else r["policy"])
        by_config.setdefault(key, []).append(r)
    with (out_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for r in results:
            handle.write(json.dumps(r) + "\n")
    table = curves(by_config)
    n_scored = len([c for c in by_config[next(iter(by_config))] if "error" not in c and c["label_status"] != "ambiguous"])
    summary = {"split": args.split, "n_cases": len(records), "n_scored": n_scored, "curves": table,
               "mai_dxo_markers": MAI_DXO_MARKERS,
               "errors": sum("error" in r for r in results),
               "mean_seconds_per_job": sum(r["seconds"] for r in results) / len(results)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = render(table, f"PRIORI-X cost-aware sequential diagnosis on SDBench ({args.split})", n_scored)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {out_dir}")
    return 0
