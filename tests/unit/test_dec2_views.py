"""T10 view-model tests on synthetic demo cases (no patient data)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from eval.diagnostic_eval import build_offline_orchestrator
from sequential import policy as voi
from ui import dec2_views as views

CASES = Path(__file__).resolve().parents[2] / "apps" / "research_console" / "demo_cases"


def _report(case_id: str):
    case = json.loads((CASES / f"{case_id}.json").read_text(encoding="utf-8"))
    text = f"{case['vignette']}\n\n{case['history_and_exam']}"
    return build_offline_orchestrator(empirical_priors=True).analyze_text_case(case_id, text), text


def test_waterfall_reconciles_prior_to_posterior_and_provenance_share():
    report, _ = _report("demo-chest-pain-older-man")
    entry = report.differential.ranked[0]
    start, steps, end = views.waterfall(entry)
    assert math.isclose(start + sum(s.delta for s in steps), end, abs_tol=1e-9)
    share = views.provenance_share(steps)
    assert share is None or 0.0 <= share <= 1.0


def test_icon_array_sums_to_100_with_other_last():
    report, _ = _report("demo-pe-wells-intermediate")
    post = views.posterior_map(report)
    icons = views.icon_array(post)
    assert len(icons) == 100 and icons[-1] == voi.OTHER
    assert abs(icons.count(voi.OTHER) - round(post[voi.OTHER] * 100)) <= 1


def test_other_members_test_chart_and_change_my_mind():
    report, text = _report("demo-pe-wells-intermediate")
    post = views.posterior_map(report)
    members = views.other_members(text)
    assert members and all(0 < m["share_of_other"] <= 1 for m in members)
    tests = views.test_chart(post, set(), lam=2e-5)
    assert sum(t["recommended"] for t in tests) <= 1 and tests[0]["value"] >= tests[-1]["value"]
    changes = views.change_my_mind(post, ["cta_pe"])
    assert {o["result"] for o in changes[0]["outcomes"]} == {"positive", "negative"}
    positive = next(o for o in changes[0]["outcomes"] if o["result"] == "positive")
    assert positive["leading"] == "pe"


def test_most_likely_and_must_not_miss_columns():
    report, _ = _report("demo-chest-pain-older-man")
    likely, risk = views.most_likely_and_must_not_miss(views.posterior_map(report))
    assert likely[0][0] == "acs" and len(risk) <= 3 and all(len(r) == 3 for r in risk)


def test_streamlit_page_renders_headless():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(CASES.parent / "dec2_demo.py"), default_timeout=120).run()
    assert not app.exception
    assert len(app.metric) == 4


def test_step_sources_cite_pmids():
    from types import SimpleNamespace

    from ui.dec2_views import WaterfallStep, all_sources, step_sources

    entry = SimpleNamespace(slug="pe")
    rows = step_sources(entry, [WaterfallStep("RV strain", 1.14, "sourced", "for", "rv_strain"),
                                WaterfallStep("Competition with other diagnoses", -0.3, "competition", "against")])
    assert len(rows) == 1 and "PMID 28495379" in rows[0]["source"] and rows[0]["sensitivity"] == "53%"
    assert all("PMID" in row["source"] or "https://" in row["source"] for row in all_sources())
