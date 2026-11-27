"""View models for the Dec 2 research console (T10). Pure Python, no Streamlit, so every panel is unit-testable.

Panels: evidence waterfall (log-odds, provenance-textured), provenance share, icon array with the "other"
breakdown, test value-versus-price chart, "what would change my mind", and most likely / must not miss.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from evidence.complaints import parse_presentation
from evidence.cost_catalog import TEST_CATALOG
from evidence.result_lrs import provenance_state
from sequential import policy as voi

DATA = Path(__file__).resolve().parents[1] / "evidence" / "data"
REFERENCE_POPULATION = "Adults admitted from the ED, MIMIC-IV-ED (BIDMC)"


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass(frozen=True)
class WaterfallStep:
    label: str
    delta: float          # change in log-odds
    provenance: str       # sourced / estimated / seed_only / prior / competition
    direction: str        # for / against / neutral
    finding_key: str | None = None


def posterior_map(report) -> dict[str, float]:
    post = {e.slug: float(e.posterior) for e in report.differential.ranked}
    if report.differential.unlisted_mass is not None:
        post[voi.OTHER] = float(report.differential.unlisted_mass)
    return post


def waterfall(entry) -> tuple[float, list[WaterfallStep], float]:
    """(prior log-odds, steps, posterior log-odds) for one differential entry.

    One step per applied finding (ln LR). A final "competition with other diagnoses" step reconciles the
    multinomial normalization against the other hypotheses and the unlisted class, so the steps sum exactly
    from prior to posterior. Explanations stay additive in log-odds.
    """
    start, end = logit(entry.prior), logit(entry.posterior)
    steps = []
    for item in entry.evidence_for + entry.evidence_against:
        if item.applied_lr <= 0 or item.applied_lr == 1.0:
            continue
        steps.append(WaterfallStep(item.label, math.log(item.applied_lr), provenance_state(item), item.direction,
                                   item.finding_key))
    residual = end - start - sum(s.delta for s in steps)
    if abs(residual) > 1e-9:
        steps.append(WaterfallStep("Competition with other diagnoses", residual, "competition",
                                   "for" if residual > 0 else "against"))
    return start, steps, end


def _source_row(src, finding: str) -> dict:
    lr_pos, lr_neg = src.lrs()
    return {
        "finding": finding,
        "sensitivity": f"{src.sensitivity:.0%}" if src.sensitivity is not None else "",
        "specificity": f"{src.specificity:.0%}" if src.specificity is not None else "",
        "LR+": f"{lr_pos:.2f}" if lr_pos is not None else "not reported",
        "LR-": f"{lr_neg:.2f}" if lr_neg is not None else "not reported",
        "method": src.method.replace("_", " "),
        "source": f"{src.citation} ({src.where()})" if src.where() else src.citation,
        "tier": src.tier,
        "population": src.population,
        "caveat": src.caveat,
    }


def step_sources(entry, steps: list[WaterfallStep]) -> list[dict]:
    """For each waterfall step: the LR applied and where it comes from (citation, PMID, sens/spec)."""
    from evidence.lr_catalog import LR_CATALOG
    from evidence.lr_sources import by_key

    sources = by_key()
    rows_by_key = {row.finding_key: row for row in LR_CATALOG.get(entry.slug, [])}
    out = []
    for step in steps:
        if step.finding_key is None:
            continue
        src = sources.get((entry.slug, step.finding_key))
        if src is not None:
            row = _source_row(src, step.label)
        else:
            catalog_row = rows_by_key.get(step.finding_key)
            refs = [r for r in (catalog_row.provenance_refs if catalog_row else []) if r.startswith("sourced:pmid:")]
            row = {"finding": step.label, "sensitivity": "", "specificity": "", "LR+": "", "LR-": "", "method": "",
                   "source": ", ".join("PMID " + r.split(":")[-1] for r in refs) or
                             ("estimated (no verified sensitivity/specificity yet)" if step.provenance == "estimated"
                              else "seed value (no verified source yet)"),
                   "population": "", "caveat": catalog_row.rationale if catalog_row and refs else ""}
        row["provenance"] = step.provenance
        row["applied LR"] = f"{math.exp(step.delta):.2f}"
        out.append(row)
    return out


def all_sources() -> list[dict]:
    from evidence.cost_catalog import TEST_CATALOG
    from evidence.lr_catalog import LR_CATALOG
    from evidence.lr_sources import SOURCED_LRS

    def label(src) -> str:
        if src.finding_key.startswith("test:"):
            test = TEST_CATALOG.get(src.finding_key.split(":", 1)[1])
            return f"Test: {test.name}" if test is not None else src.finding_key
        row = next((r for r in LR_CATALOG.get(src.diagnosis, []) if r.finding_key == src.finding_key), None)
        return row.label if row is not None else (src.label or src.finding_key)

    return [{"diagnosis": src.diagnosis.replace("_", " "), **_source_row(src, label(src))} for src in SOURCED_LRS]


def provenance_share(steps: list[WaterfallStep], kinds: frozenset[str] = frozenset({"sourced"})) -> float | None:
    """Share of the total |change in log-odds| from findings that rests on evidence of the given kinds."""
    evidence = [s for s in steps if s.provenance in {"sourced", "approximate", "estimated", "seed_only"}]
    total = sum(abs(s.delta) for s in evidence)
    return sum(abs(s.delta) for s in evidence if s.provenance in kinds) / total if total else None


def icon_array(post: dict[str, float], n: int = 100) -> list[str]:
    """n icons apportioned by largest remainder; "other" last so it renders as the grey block."""
    exact = {k: v * n for k, v in post.items()}
    counts = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)[: n - sum(counts.values())]:
        counts[k] += 1
    named = sorted((k for k in counts if k != voi.OTHER), key=lambda k: -post[k])
    return [k for k in named for _ in range(counts[k])] + [voi.OTHER] * counts.get(voi.OTHER, 0)


def other_members(note_text: str, top: int = 8) -> list[dict]:
    """Most common members of "other" for this presentation (prior only, not updated by evidence)."""
    path = DATA / "other_decomposition.json"
    if not path.exists():
        return []
    table = json.loads(path.read_text(encoding="utf-8"))
    complaint = parse_presentation(note_text).complaint
    block = table["by_complaint"].get(complaint) or table["overall"]
    others = [c for c in block["categories"] if not c["in_catalog"] and c["category"] != "rare"]
    total_other = sum(c["n"] for c in block["categories"] if not c["in_catalog"])
    return [{"label": c["label"], "share_of_other": c["n"] / total_other} for c in others[:top]]


def test_chart(post: dict[str, float], completed: set[str], lam: float = 2e-5) -> list[dict]:
    named = [k for k in post if k != voi.OTHER]
    rows = []
    for slug, test in TEST_CATALOG.items():
        if slug in completed:
            continue
        model = voi.build_test_model(test, named, test.direct_cost)
        gain = voi.accuracy_gain(post, model.lik)
        rows.append({"slug": slug, "name": test.name, "price": test.direct_cost, "value": gain,
                     "net": gain - lam * model.cost})
    recommended, _ = voi.choose(post, [voi.build_test_model(TEST_CATALOG[r["slug"]], named, r["price"]) for r in rows], lam) \
        if rows else ("commit", 0.0)
    for row in rows:
        row["recommended"] = row["slug"] == recommended
    return sorted(rows, key=lambda r: -r["value"])


def change_my_mind(post: dict[str, float], tests: list[str]) -> list[dict]:
    """For each test, the leading call and its probability after each possible result."""
    named = [k for k in post if k != voi.OTHER]
    out = []
    for slug in tests:
        model = voi.build_test_model(TEST_CATALOG[slug], named, TEST_CATALOG[slug].direct_cost)
        outcomes = []
        for result, lik_r in model.lik.items():
            after = voi.posterior_after(post, lik_r)
            lead = max(after, key=after.get)
            outcomes.append({"result": result, "probability_of_result": voi.result_probability(post, lik_r),
                             "leading": lead, "leading_p": after[lead]})
        out.append({"slug": slug, "name": TEST_CATALOG[slug].name, "outcomes": outcomes})
    return out


def harm_weights() -> dict[str, float]:
    return json.loads((DATA / "harm_weights.json").read_text(encoding="utf-8"))["weights"]


def most_likely_and_must_not_miss(post: dict[str, float], top: int = 3) -> tuple[list[tuple], list[tuple]]:
    weights = harm_weights()
    named = {k: v for k, v in post.items() if k != voi.OTHER}
    likely = sorted(named.items(), key=lambda kv: -kv[1])[:top]
    risk = sorted(((k, v, v * weights.get(k, 0.5)) for k, v in named.items()), key=lambda x: -x[2])[:top]
    return likely, risk
