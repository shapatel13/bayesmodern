"""PRIORI-X research console, Dec 2 demo (T10). Runs offline on the synthetic demo cases only.

    streamlit run apps/research_console/dec2_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from core.models import ClinicalFinding  # noqa: E402
from eval.diagnostic_eval import build_offline_orchestrator  # noqa: E402
from eval.sequential_eval import _analyze  # noqa: E402
from sequential import policy as voi  # noqa: E402
from ui import dec2_views as views  # noqa: E402

CASES_DIR = Path(__file__).parent / "demo_cases"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")       # validated categorical slots 1-3
OTHER_GREY, LISTED_GREY, INK2 = "#9b9a95", "#d5d4cf", "#52514e"
PATTERN = {"sourced": "", "approximate": "-", "estimated": "/", "seed_only": ".", "competition": "x"}
PRETTY = {voi.OTHER: "Not in catalog"}

st.set_page_config(page_title="PRIORI-X demo", layout="wide")


@st.cache_resource
def orchestrator():
    return build_offline_orchestrator(empirical_priors=True)


def load_cases() -> dict[str, dict]:
    return {c["id"]: c for c in (json.loads(p.read_text(encoding="utf-8")) for p in sorted(CASES_DIR.glob("*.json")))}


def name(slug: str) -> str:
    return PRETTY.get(slug, slug.replace("_", " ").title())


cases = load_cases()
with st.sidebar:
    st.markdown("### PRIORI-X demo")
    case_id = st.selectbox("Synthetic case", list(cases), format_func=lambda k: cases[k]["title"])
    lam_label = st.select_slider("Cost sensitivity (accuracy per $)", options=["0", "1e-5", "2e-5", "5e-5", "1e-4"],
                                 value="2e-5")
    lam = float(lam_label)
    if st.button("Reset case") or st.session_state.get("case_id") != case_id:
        st.session_state.update(case_id=case_id, structured={}, ordered=[], log=[])
    st.caption("Research use only. Synthetic cases; no patient data. Not a clinical decision tool.")

case = cases[case_id]
text = f"{case['vignette']}\n\n{case['history_and_exam']}"
for slug in st.session_state["ordered"]:
    result = case["results"].get(slug)
    if result and result.get("text") and not result.get("findings"):
        text += f"\n\n{result['text']}"
report = _analyze(orchestrator(), case_id, text, st.session_state["structured"], st.session_state["ordered"])
post = views.posterior_map(report)

st.markdown(f"#### {case['title']}")
st.caption(case["notice"])
with st.expander("Presentation (vignette, history & exam)"):
    st.write(text)

# --- first screen: top 3 + other ------------------------------------------------------------------------------
named = sorted(((k, v) for k, v in post.items() if k != voi.OTHER), key=lambda kv: -kv[1])
columns = st.columns(4)
for column, (slug, p) in zip(columns, named[:3]):
    column.metric(name(slug), f"{p:.0%}")
columns[3].metric("Not in catalog", f"{post.get(voi.OTHER, 0):.0%}")
st.caption(f"Prior: {report.differential.prior_source} · reference population: {views.REFERENCE_POPULATION}")

likely, risk = views.most_likely_and_must_not_miss(post)
left, right = st.columns(2)
left.markdown("**Most likely**  \n" + "  \n".join(f"{name(k)}: {p:.0%}" for k, p in likely))
right.markdown("**Must not miss** (probability x harm weight)  \n" +
               "  \n".join(f"{name(k)}: {p:.0%} (score {s:.2f})" for k, p, s in risk))

# --- recommended test and ordering -----------------------------------------------------------------------------
tests = views.test_chart(post, set(st.session_state["ordered"]), lam)
recommended = next((t for t in tests if t["recommended"]), None)
if recommended:
    st.info(f"Recommended next test: **{recommended['name']}** (${recommended['price']:,.0f}); "
            f"expected gain in top-1 accuracy {recommended['value']:.3f}")
    if st.button(f"Order {recommended['name']}"):
        slug = recommended["slug"]
        st.session_state["ordered"].append(slug)
        result = case["results"].get(slug)
        if result:
            for key, present in result.get("findings", {}).items():
                st.session_state["structured"][key] = ClinicalFinding(key=key, label=key.replace("_", " "),
                                                                      present=present, source_type="user_supplied")
            st.session_state["log"].append(f"{recommended['name']}: {result['text']}")
        else:
            st.session_state["log"].append(f"{recommended['name']}: not in record (charged, uninformative)")
        st.rerun()
else:
    st.success("Commit: no remaining test is worth its cost at this cost sensitivity.")
for line in st.session_state["log"]:
    st.caption(line)

# --- waterfall -------------------------------------------------------------------------------------------------
with st.expander("Evidence waterfall (log-odds)", expanded=True):
    target = st.selectbox("Diagnosis", [k for k, _ in named], format_func=name)
    entry = next(e for e in report.differential.ranked if e.slug == target)
    start, steps, end = views.waterfall(entry)
    figure = go.Figure()
    base = start
    labels = ["Prior"] + [s.label for s in steps] + ["Posterior"]
    figure.add_bar(y=["Prior"], x=[start], orientation="h", marker_color=LISTED_GREY, name="Prior")
    for step in steps:
        color = SERIES[0] if step.delta > 0 else SERIES[1]
        if step.provenance == "competition":
            color = OTHER_GREY
        figure.add_bar(y=[step.label], x=[step.delta], base=[base], orientation="h", name=step.provenance,
                       marker=dict(color=color, pattern_shape=PATTERN.get(step.provenance, "")),
                       showlegend=False, hovertemplate=f"{step.label}: Δ log-odds {step.delta:+.2f} ({step.provenance})")
        base += step.delta
    figure.add_bar(y=["Posterior"], x=[end], orientation="h", marker_color=SERIES[0], name="Posterior")
    figure.update_layout(barmode="overlay", height=60 + 34 * len(labels), yaxis=dict(autorange="reversed"),
                         margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                         xaxis_title=f"log-odds ({entry.prior:.1%} -> {entry.posterior:.1%})")
    st.plotly_chart(figure, use_container_width=True)
    share = views.provenance_share(steps)
    published = views.provenance_share(steps, frozenset({"sourced", "approximate"}))
    st.caption("Texture: solid = sourced, horizontal lines = approximate (published, from a secondary summary), "
               "hatched = estimated, dotted = seed only, cross = competition. " +
               (f"**{share:.0%} of this change rests on sourced evidence, {published:.0%} on published evidence "
                f"(sourced or approximate).**" if share is not None else ""))
    sources = views.step_sources(entry, steps)
    if sources:
        st.markdown("**Where each number comes from.** LR+ = sensitivity / (1 - specificity); "
                    "LR- = (1 - sensitivity) / specificity.")
        st.dataframe(sources, use_container_width=True, hide_index=True,
                     column_order=["finding", "applied LR", "provenance", "sensitivity", "specificity", "LR+", "LR-",
                                   "source", "population", "caveat"])

with st.expander("Evidence sources: likelihood ratios computed from published sensitivity / specificity"):
    st.caption("Tier 'sourced': read in the cited abstract (NCBI E-utilities). Tier 'approximate': from a secondary "
               "summary of the named study (page linked); the original was not read. Where a source reports only one "
               "side, the other side keeps its earlier value and is marked estimated. Full list: docs/LR_SOURCES.md.")
    st.dataframe(views.all_sources(), use_container_width=True, hide_index=True)

# --- icon array --------------------------------------------------------------------------------------------------
with st.expander("Of 100 patients like this", expanded=True):
    icons = views.icon_array(post)
    top3 = [k for k, _ in named[:3]]
    colors = [SERIES[top3.index(k)] if k in top3 else (OTHER_GREY if k == voi.OTHER else LISTED_GREY) for k in icons]
    figure = go.Figure(go.Scatter(x=[i % 10 for i in range(100)], y=[-(i // 10) for i in range(100)], mode="markers",
                                  marker=dict(size=22, symbol="square", color=colors, line=dict(color="#fcfcfb", width=2)),
                                  hovertext=[name(k) for k in icons], hoverinfo="text"))
    figure.update_layout(height=320, xaxis=dict(visible=False), yaxis=dict(visible=False),
                         margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(figure, use_container_width=True)
    st.caption(" · ".join(f"{name(k)}: {icons.count(k)}" for k in dict.fromkeys(icons)))
    with st.expander("What is in 'not in catalog'? (prior only, not updated by evidence)"):
        for member in views.other_members(text):
            st.write(f"{member['label']}: {member['share_of_other']:.0%} of the 'not in catalog' group")

# --- tests: price vs value, and what would change my mind ----------------------------------------------------------
with st.expander("Tests: value versus price"):
    figure = go.Figure(go.Scatter(
        x=[t["price"] for t in tests], y=[t["value"] for t in tests], mode="markers+text",
        text=[t["name"] for t in tests], textposition="top center",
        marker=dict(size=[16 if t["recommended"] else 9 for t in tests],
                    color=[SERIES[1] if t["recommended"] else SERIES[0] for t in tests])))
    figure.update_layout(xaxis_type="log", xaxis_title="Price (USD, chargemaster)",
                         yaxis_title="Expected gain in top-1 accuracy", height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(figure, use_container_width=True)

with st.expander("What would change my mind"):
    for item in views.change_my_mind(post, [t["slug"] for t in tests[:3]]):
        st.markdown(f"**{item['name']}**  \n" + "  \n".join(
            f"if {o['result'].replace('_', ' ')} (p = {o['probability_of_result']:.0%}): "
            f"leading call {name(o['leading'])} at {o['leading_p']:.0%}" for o in item["outcomes"]))
