"""PRIORI-X: beyond either/or. Joint comorbidity model + expected-loss decisions (synthetic cases only).

    streamlit run apps/research_console/comorbidity_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from core.comorbidity import from_report  # noqa: E402
from core.expected_loss import bayes_risk, config, value_tests  # noqa: E402
from eval.diagnostic_eval import build_offline_orchestrator  # noqa: E402
from evidence.catalog_expansion import PROFILES  # noqa: E402
from evidence.comorbidity_dag import MECHANISMS, all_edges  # noqa: E402
from evidence.complaints import parse_presentation  # noqa: E402
from evidence.cost_catalog import TEST_CATALOG  # noqa: E402
from evidence.disease_profiles import DISEASE_PROFILES  # noqa: E402

SINGLE, JOINT, MECH, INK2, GRID = "#9b9a95", "#2a78d6", "#1baf7a", "#52514e", "#d5d4cf"
THRESH = "#eb6834"

# Synthetic vignettes written from clinical knowledge (no patient data).
VIGNETTES = {
    "COPD flare with demand ischemia and pulmonary edema":
        "72 year old man with known COPD presents with worsening shortness of breath over 3 days. Diffuse wheezing and "
        "prolonged expiration, accessory muscle use. Bibasilar crackles and leg edema. HR 118. Troponin 0.09. "
        "Chest x-ray with pulmonary edema.",
    "COPD flare alone":
        "68 year old woman, 50 pack-year smoker with COPD, presents with shortness of breath and increased sputum. "
        "Diffuse wheezing, prolonged expiration, accessory muscle use. No crackles. No leg edema.",
    "Pneumonia triggering a COPD flare and AF":
        "70 year old with COPD, fever, productive sputum and shortness of breath. Wheezing. Consolidation on chest x-ray. "
        "Irregularly irregular rhythm at 130.",
    "Stroke with atrial fibrillation":
        "76 year old woman with acute facial droop, slurred speech and right arm drift. History of atrial fibrillation.",
    "GI bleed with demand ischemia":
        "81 year old on apixaban with melena and lightheadedness. HR 122, hypotension. Hemoglobin 6.8. Troponin 0.12.",
}

st.set_page_config(page_title="PRIORI-X: beyond either/or", layout="wide")


@st.cache_resource
def orchestrator():
    return build_offline_orchestrator(empirical_priors=True)


SHORT = {"m_inflammation": "Inflammation", "m_airflow": "Airflow obstruction", "m_hypoperfusion": "Hypoperfusion",
         "m_wob": "Work of breathing", "m_congestion": "Congestion", "m_injury": "Myocardial injury",
         "heart_failure": "Heart failure", "copd_exacerbation": "COPD flare", "atrial_fibrillation": "AF",
         "pneumonia": "Pneumonia", "aki": "AKI", "demand_ischemia": "Demand ischemia", "acs": "ACS", "pe": "PE",
         "upper_gi_bleed": "Upper GI bleed", "stroke": "Stroke", "asthma_exacerbation": "Asthma flare",
         "pyelonephritis_urosepsis": "Urosepsis", "dka": "DKA", "pneumothorax": "Pneumothorax"}


def short(slug: str) -> str:
    return SHORT.get(slug, name(slug).split(" (")[0].split(" / ")[0])


def name(slug: str) -> str:
    if slug in MECHANISMS:
        return MECHANISMS[slug].split(" (")[0]
    profile = DISEASE_PROFILES.get(slug)
    return profile.name if profile else PROFILES.get(slug, (slug.replace("_", " ").title(),))[0]


with st.sidebar:
    st.markdown("### Beyond either/or")
    choice = st.selectbox("Synthetic case", list(VIGNETTES))
    text = st.text_area("Presentation", VIGNETTES[choice], height=220)
    per_unit = st.select_slider("Dollars per harm unit", options=[250, 500, 1000, 2000, 5000],
                                value=int(config()["dollars_per_harm_unit"]),
                                help="How many dollars of testing one unit of avoided harm is worth. Lower = more frugal.")
    st.caption("Research use only. Synthetic cases; no patient data. Not a clinical decision tool.")

report = orchestrator().analyze_text_case("demo", text)
joint = from_report(report)
single = {e.slug: float(e.posterior) for e in report.differential.ranked}

st.markdown("#### One diagnosis, or several?")
st.caption("Grey: the single-label engine (the conditions compete for one label, so the bars sum to at most 100%). "
           "Blue: the joint model (each condition is present or not; several can be likely at once).")
shown = sorted(joint.diseases, key=lambda d: -joint.marginals[d])[:8]
figure = go.Figure()
figure.add_bar(y=[name(d) for d in shown], x=[single.get(d, 0.0) for d in shown], orientation="h", name="Single label",
               marker_color=SINGLE, hovertemplate="%{x:.0%}<extra>single label</extra>")
figure.add_bar(y=[name(d) for d in shown], x=[joint.marginals[d] for d in shown], orientation="h", name="Joint model",
               marker_color=JOINT, hovertemplate="%{x:.0%}<extra>joint model</extra>")
figure.update_layout(barmode="group", height=60 + 44 * len(shown), yaxis=dict(autorange="reversed"),
                     xaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=GRID), legend=dict(orientation="h"),
                     margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(figure, use_container_width=True)

left, right = st.columns(2)
with left:
    st.markdown("**Most probable combinations**")
    for diseases, p in joint.configurations[:4]:
        st.write(f"{p:.0%} · " + (" + ".join(name(d) for d in diseases) if diseases else "none of the modelled conditions"))
with right:
    st.markdown("**Physiology the model infers**")
    for m in joint.mechanisms:
        st.write(f"{name(m)}: {joint.marginals[m]:.0%}")

# --- the causal graph ------------------------------------------------------------------------------------------------
with st.expander("The causal graph behind this case", expanded=True):
    nodes = [n for n in joint.nodes if joint.marginals[n] >= 0.15]
    node_set = set(nodes)
    edges = [e for e in all_edges() if e.parent in node_set and e.child in node_set]
    depth = {n: 0 for n in nodes}
    for _ in nodes:  # longest-path layering
        for e in edges:
            depth[e.child] = max(depth[e.child], depth[e.parent] + 1)
    layers: dict[int, list[str]] = {}
    for n in nodes:
        layers.setdefault(depth[n], []).append(n)
    pos = {n: (1.6 * d, 1.3 * (i - (len(members) - 1) / 2) + 0.35 * (d % 2))
           for d, members in layers.items() for i, n in enumerate(sorted(members, key=lambda m: -joint.marginals[m]))}
    strength = {(a, b): p for a, b, p in joint.active_edges}
    graph = go.Figure()
    for e in edges:
        p = strength.get((e.parent, e.child), 0.0)
        (x0, y0), (x1, y1) = pos[e.parent], pos[e.child]
        graph.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                             arrowhead=2, arrowsize=1, arrowwidth=1 + 4 * p, standoff=14, startstandoff=14,
                             arrowcolor=INK2 if p >= 0.2 else GRID)
    graph.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                      text=[f"{short(n)} {joint.marginals[n]:.0%}" for n in nodes], textposition="bottom center",
                      textfont=dict(size=13),
                      marker=dict(size=[14 + 30 * joint.marginals[n] for n in nodes],
                                  color=[MECH if n in MECHANISMS else JOINT for n in nodes],
                                  line=dict(color="#fcfcfb", width=2)),
                      hoverinfo="text")
    graph.update_layout(height=120 + 95 * max(len(v) for v in layers.values()), showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                        xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(graph, use_container_width=True)
    st.caption("Blue = diseases, green = physiology (mechanisms). Size = posterior probability. Arrow weight = probability "
               "that both ends are present. Edge directions are clinical judgment; disease-to-disease strengths are "
               "estimated from MIMIC-IV co-coding (age-adjusted).")

with st.expander("Which condition explains each finding"):
    for finding, shares in joint.explained_by.items():
        st.write(f"**{finding.replace('_', ' ')}**: " + ", ".join(f"{name(p) if p in joint.marginals else p} "
                                                                 f"{s:.0%}" for p, s in shares[:3]))
    st.caption("A finding counts once. Crackles and BNP read out congestion; once congestion is explained, they stop "
               "pushing other causes (explaining away).")

# --- expected loss ---------------------------------------------------------------------------------------------------
st.markdown("#### What to do next: expected harm, not just accuracy")
complaint = parse_presentation(text).complaint
values, joint_now, risk = value_tests(report.context.findings, single, complaint, TEST_CATALOG.values(),
                                      dollars_per_unit=per_unit, completed=set(report.context.completed_tests))
treat_rows = sorted(joint_now.diseases, key=lambda d: -joint_now.marginals[d])[:8]
figure = go.Figure()
figure.add_bar(y=[name(d) for d in treat_rows], x=[joint_now.marginals[d] for d in treat_rows], orientation="h",
               marker_color=[JOINT if d in risk.treat else SINGLE for d in treat_rows], name="P(present)",
               hovertemplate="%{x:.0%}<extra>probability</extra>")
figure.add_scatter(y=[name(d) for d in treat_rows], x=[risk.thresholds[d] for d in treat_rows], mode="markers",
                   marker=dict(symbol="line-ns", size=26, line=dict(width=3, color=THRESH)), name="treatment threshold",
                   hovertemplate="threshold %{x:.0%}<extra></extra>")
figure.update_layout(height=60 + 44 * len(treat_rows), yaxis=dict(autorange="reversed"), legend=dict(orientation="h"),
                     xaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=GRID), margin=dict(l=10, r=10, t=10, b=10),
                     plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(figure, use_container_width=True)
st.caption("Treat when the probability crosses the treatment threshold t = harm of treating needlessly / (that harm + "
           "harm of missing it) (Pauker & Kassirer). Blue bars are above threshold: treat them together. "
           f"Expected harm now: {risk.total:.1f} units.")
best = values[0] if values else None
if best and best.net > 0:
    st.info(f"**Next test: {best.name}.** It is expected to avoid {best.value:.2f} harm units; its price "
            f"(USD {best.price:,.0f} + one review) costs {best.cost_units:.2f} units at USD {per_unit:,} per unit and its "
            "own risk "
            f"{best.harm_units:.2f} units. Net {best.net:+.2f}.")
else:
    st.info("**Stop testing.** No remaining test avoids more expected harm than it costs. Act on the treatment set.")
st.dataframe([{"test": v.name, "price": f"${v.price:,.0f}", "P(positive)": f"{v.p_positive:.0%}",
               "harm avoided": round(v.value, 2), "price (units)": round(v.cost_units, 2),
               "test risk (units)": round(v.harm_units, 2), "net": round(v.net, 2)} for v in values[:8]],
             use_container_width=True, hide_index=True)
st.caption("Loss = sum over conditions of min(p x harm of missing, (1 - p) x harm of treating) + price / (dollars per "
           "unit) + test risk (radiation, contrast, invasiveness, bleeding). A dearer or riskier test must avoid more "
           "harm to be worth it. Harm values are estimates for owner review (src/evidence/data/decision_losses.json).")
