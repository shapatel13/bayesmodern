"""PRIORI-X demo: open-world, multi-condition, cost- and harm-aware Bayesian diagnosis (synthetic cases only).

    streamlit run apps/research_console/priorix_demo.py

One screen, three questions: What is going on (one diagnosis or several, and how much is outside the catalog)?
What should we do next (treat which conditions, order which test, or stop)? Why (causal graph, which condition
explains each finding, and where every number comes from)?
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from core.comorbidity import from_report  # noqa: E402
from core.expected_loss import config, value_tests  # noqa: E402
from core.models import ClinicalFinding  # noqa: E402
from eval.diagnostic_eval import build_offline_orchestrator  # noqa: E402
from eval.sequential_eval import _analyze  # noqa: E402
from evidence.catalog_expansion import PROFILES  # noqa: E402
from evidence.comorbidity_dag import MECHANISMS, all_edges  # noqa: E402
from evidence.complaints import parse_presentation  # noqa: E402
from evidence.cost_catalog import TEST_CATALOG  # noqa: E402
from evidence.disease_profiles import DISEASE_PROFILES  # noqa: E402
from evidence.pricing import CLINICIAN_VISIT_COST  # noqa: E402
from learning import lexicon  # noqa: E402
from learning.ratchet import extract_states  # noqa: E402
from ui import dec2_views as views  # noqa: E402

CASE_DIRS = (Path(__file__).parent / "demo_cases_comorbidity", Path(__file__).parent / "demo_cases")
BLUE, ORANGE, GREEN, GREY, LIGHT, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#9b9a95", "#d5d4cf", "#52514e", "#e6e5e1"
LINE_COLORS = (BLUE, ORANGE, GREEN, "#8a5cd6")
SHORT = {"m_inflammation": "Inflammation", "m_airflow": "Airflow obstruction", "m_hypoperfusion": "Hypoperfusion",
         "m_wob": "Work of breathing", "m_congestion": "Congestion", "m_injury": "Myocardial injury",
         "heart_failure": "Heart failure", "copd_exacerbation": "COPD flare", "atrial_fibrillation": "AF",
         "pneumonia": "Pneumonia", "aki": "AKI", "demand_ischemia": "Demand ischemia", "acs": "ACS", "pe": "PE",
         "upper_gi_bleed": "Upper GI bleed", "stroke": "Stroke", "asthma_exacerbation": "Asthma flare",
         "pyelonephritis_urosepsis": "Urosepsis", "dka": "DKA", "pneumothorax": "Pneumothorax",
         "aortic_dissection": "Aortic dissection", "pericarditis": "Pericarditis", "gerd": "Reflux",
         "peptic_ulcer_gastritis": "Peptic ulcer", "iatrogenic_medication_toxicity": "Drug toxicity",
         "metabolic_encephalopathy": "Metabolic encephalopathy", "urinary_obstruction": "Urinary obstruction",
         views.voi.OTHER: "Not in catalog"}

st.set_page_config(page_title="PRIORI-X", layout="wide")


@st.cache_resource
def orchestrator():
    return build_offline_orchestrator(empirical_priors=True)


@st.cache_resource
def lightning_status():
    from agent.lightning_adapter import detect_lightning_runtime

    return detect_lightning_runtime()


def load_cases() -> dict[str, dict]:
    cases = {}
    for folder in CASE_DIRS:
        for path in sorted(folder.glob("*.json")):
            case = json.loads(path.read_text(encoding="utf-8"))
            cases[case["id"]] = case
    return cases


def name(slug: str) -> str:
    if slug in SHORT:
        return SHORT[slug]
    profile = DISEASE_PROFILES.get(slug)
    return profile.name if profile else PROFILES.get(slug, (slug.replace("_", " ").title(),))[0]


def pct(p: float) -> str:
    return "<1%" if 0 < p < 0.01 else (">99%" if 0.99 < p < 1 else f"{p:.0%}")


def usd(x: float) -> str:
    return f"USD {x:,.0f}"


cases = load_cases()
with st.sidebar:
    st.markdown("### PRIORI-X")
    case_id = st.selectbox("Synthetic case", list(cases), format_func=lambda k: cases[k]["title"])
    per_unit = st.select_slider("Value of avoiding one unit of harm", options=[250, 500, 1000, 2000, 5000],
                                value=int(config()["dollars_per_harm_unit"]), format_func=usd,
                                help="Exchange rate between dollars and harm. Lower = more frugal testing.")
    registry = lexicon.load_registry()
    learned_version = registry["active_version"]
    learned_entries = lexicon.version_entries(registry, learned_version)
    use_learned = st.toggle(f"Learned reader ({learned_version}, {len(learned_entries)} phrases)", value=True,
                            help="Phrases the system taught itself and kept only after passing its gates (section 4).")
    if (st.button("Reset case") or st.session_state.get("case_id") != case_id
            or st.session_state.get("learned") != use_learned):
        st.session_state.update(case_id=case_id, learned=use_learned, structured={}, ordered=[], log=[], snapshots=[])
    st.caption("Research use only. Synthetic cases; no patient data. Not a clinical decision tool. "
               "Deterministic engine: no language model in the reasoning path.")

case = cases[case_id]
text = f"{case['vignette']}\n\n{case['history_and_exam']}"
for slug in st.session_state["ordered"]:
    result = case["results"].get(slug)
    if result and result.get("text") and not result.get("findings"):
        text += f"\n\n{result['text']}"
reader = learned_entries if use_learned else []
with lexicon.using(reader):
    report = _analyze(orchestrator(), case_id, text, st.session_state["structured"], st.session_state["ordered"])
post = views.posterior_map(report)
single = {e.slug: float(e.posterior) for e in report.differential.ranked}
complaint = parse_presentation(text).complaint
values, joint, risk = value_tests(report.context.findings, single, complaint, TEST_CATALOG.values(),
                                  dollars_per_unit=per_unit, completed=set(st.session_state["ordered"]))
spent = 2 * CLINICIAN_VISIT_COST + sum(step["cost"] for step in st.session_state["log"])
snapshots = st.session_state["snapshots"]
if len(snapshots) <= len(st.session_state["log"]):
    snapshots.append({"label": "History & exam" if not snapshots else st.session_state["log"][-1]["name"],
                      "marginals": dict(joint.marginals), "cost": spent})

st.markdown(f"## {case['title']}")
st.caption(case["notice"])
with st.expander("Presentation"):
    st.write(text)

named = sorted(((k, v) for k, v in post.items() if k != views.voi.OTHER), key=lambda kv: -kv[1])
co_existing = joint.co_existing(0.5)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(f"Single label: {name(named[0][0])}" if named else "Single label", pct(named[0][1]) if named else "n/a")
m2.metric("Outside the catalog", pct(post.get(views.voi.OTHER, 0.0)))
m3.metric("Conditions likely present (>50%)", str(len(co_existing)))
m4.metric("Expected harm now", f"{risk.total:.1f} units")
m5.metric("Workup so far", usd(spent))
if co_existing:
    st.caption("Likely present together: " + " + ".join(f"{name(d)} ({pct(p)})" for d, p in co_existing))

# ---------------------------------------------------------------- 1. what is going on --------------------------------
st.markdown("### 1. What is going on: one diagnosis, or several?")
left, right = st.columns([3, 2])
with left:
    shown = sorted(joint.diseases, key=lambda d: -joint.marginals[d])[:8]
    figure = go.Figure()
    figure.add_bar(y=[name(d) for d in shown], x=[single.get(d, 0.0) for d in shown], orientation="h",
                   name="Single label (conditions compete)", marker_color=LIGHT, hovertemplate="%{x:.0%}<extra></extra>")
    figure.add_bar(y=[name(d) for d in shown], x=[joint.marginals[d] for d in shown], orientation="h",
                   name="Joint model (each present or not)", marker_color=BLUE, hovertemplate="%{x:.0%}<extra></extra>")
    figure.update_layout(barmode="group", height=70 + 42 * len(shown), yaxis=dict(autorange="reversed"),
                         xaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=GRID), legend=dict(orientation="h", y=-0.12),
                         margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figure, use_container_width=True)
with right:
    st.markdown("**Most probable combinations**")
    for diseases, p in joint.configurations[:4]:
        st.write(f"{pct(p)} · " + (" + ".join(name(d) for d in diseases) if diseases else "none of these"))
    st.markdown("**Physiology inferred**")
    st.write(" · ".join(f"{name(m)} {pct(joint.marginals[m])}" for m in joint.mechanisms))
    st.caption(f"Open world: {pct(post.get(views.voi.OTHER, 0.0))} of the probability is on diagnoses outside the "
               f"27-diagnosis catalog (priors from 155,539 MIMIC-IV ED admissions). Prior cell: {report.differential.prior_source}.")

# ---------------------------------------------------------------- 2. what to do next ----------------------------------
st.markdown("### 2. What to do next: treat, test, or stop")
left, right = st.columns([3, 2])
with left:
    rows = sorted(joint.diseases, key=lambda d: -joint.marginals[d])[:8]
    figure = go.Figure()
    figure.add_bar(y=[name(d) for d in rows], x=[joint.marginals[d] for d in rows], orientation="h",
                   marker_color=[BLUE if d in risk.treat else LIGHT for d in rows], name="P(present)",
                   hovertemplate="%{x:.0%}<extra></extra>")
    figure.add_scatter(y=[name(d) for d in rows], x=[risk.thresholds[d] for d in rows], mode="markers",
                       name="treatment threshold", marker=dict(symbol="line-ns", size=24, line=dict(width=3, color=ORANGE)),
                       hovertemplate="threshold %{x:.0%}<extra></extra>")
    figure.update_layout(height=70 + 40 * len(rows), yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.12),
                         xaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=GRID), margin=dict(l=10, r=10, t=10, b=10),
                         plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figure, use_container_width=True)
    st.caption("Treat a condition when its probability crosses its threshold: harm of needless treatment / (that + harm "
               "of missing it) (Pauker & Kassirer). Blue = treat now. Several can be treated together.")
with right:
    best = values[0] if values else None
    voi_rows = views.test_chart(post, set(report.context.completed_tests), 2e-5)
    voi_pick = next((r["name"] for r in voi_rows if r["recommended"]), "stop")
    if best and best.net > 0:
        st.info(f"**Order: {best.name}.** Expected harm avoided {best.value:.2f} units; price {usd(best.price)} plus one "
                f"review ({best.cost_units:.2f} units) and test risk {best.harm_units:.2f} units. Net {best.net:+.2f}.")
        choice = best.slug
    else:
        st.success("**Stop testing.** No test avoids more expected harm than it costs. Treat: "
                   + (", ".join(name(d) for d in risk.treat) or "nothing yet") + ".")
        choice = None
    st.caption(f"An accuracy-only policy (VOI) would pick: {voi_pick}.")
    options = [v.slug for v in values]
    manual = st.selectbox("Or order another test", ["(recommended)"] + options,
                          format_func=lambda s: s if s == "(recommended)" else TEST_CATALOG[s].name)
    slug = choice if manual == "(recommended)" else manual
    if slug and st.button(f"Order {TEST_CATALOG[slug].name}", type="primary"):
        st.session_state["ordered"].append(slug)
        result = case["results"].get(slug)
        for key, present in (result or {}).get("findings", {}).items():
            st.session_state["structured"][key] = ClinicalFinding(key=key, label=key.replace("_", " "), present=present,
                                                                  source_type="user_supplied")
        st.session_state["log"].append({
            "name": TEST_CATALOG[slug].name, "cost": TEST_CATALOG[slug].direct_cost + CLINICIAN_VISIT_COST,
            "result": result["text"] if result else "Not in the synthetic record: charged, no information."})
        st.rerun()

if len(snapshots) > 1:
    tracked = [d for d in sorted(joint.diseases, key=lambda d: -joint.marginals[d])[:4]]
    figure = go.Figure()
    for slug, color in zip(tracked, LINE_COLORS):
        figure.add_scatter(x=[s["label"] for s in snapshots], y=[s["marginals"].get(slug, 0.0) for s in snapshots],
                           name=name(slug), mode="lines+markers", line=dict(color=color, width=2),
                           hovertemplate="%{y:.0%}<extra>%{fullData.name}</extra>")
    figure.update_layout(height=280, yaxis=dict(tickformat=".0%", range=[0, 1], title="P(present)", gridcolor=GRID),
                         legend=dict(orientation="h"), margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(figure, use_container_width=True)
for step in st.session_state["log"]:
    st.write(f"**{step['name']}** ({usd(step['cost'])} incl. review): {step['result']}")

# ---------------------------------------------------------------- 3. why ----------------------------------------------
st.markdown("### 3. Why")
tab_graph, tab_explain, tab_sources = st.tabs(["Causal graph", "Which condition explains each finding", "Where the numbers come from"])
with tab_graph:
    nodes = [n for n in joint.nodes if joint.marginals[n] >= 0.15]
    node_set = set(nodes)
    edges = [e for e in all_edges() if e.parent in node_set and e.child in node_set]
    depth = {n: 0 for n in nodes}
    for _ in nodes:
        for e in edges:
            depth[e.child] = max(depth[e.child], depth[e.parent] + 1)
    layers: dict[int, list[str]] = {}
    for n in nodes:
        layers.setdefault(depth[n], []).append(n)
    pos = {n: (1.6 * d, 1.3 * (i - (len(m) - 1) / 2) + 0.35 * (d % 2))
           for d, m in layers.items() for i, n in enumerate(sorted(m, key=lambda x: -joint.marginals[x]))}
    strength = {(a, b): p for a, b, p in joint.active_edges}
    graph = go.Figure()
    for e in edges:
        p = strength.get((e.parent, e.child), 0.0)
        (x0, y0), (x1, y1) = pos[e.parent], pos[e.child]
        graph.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                             arrowhead=2, arrowwidth=1 + 4 * p, standoff=14, startstandoff=14,
                             arrowcolor=INK2 if p >= 0.2 else GRID)
    graph.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                      text=[f"{name(n)} {pct(joint.marginals[n])}" for n in nodes], textposition="bottom center",
                      textfont=dict(size=13), hoverinfo="text",
                      marker=dict(size=[14 + 30 * joint.marginals[n] for n in nodes],
                                  color=[GREEN if n in MECHANISMS else BLUE for n in nodes],
                                  line=dict(color="#fcfcfb", width=2)))
    graph.update_layout(height=120 + 95 * max((len(v) for v in layers.values()), default=1), showlegend=False,
                        margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False), yaxis=dict(visible=False),
                        plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(graph, use_container_width=True)
    st.caption("Blue = conditions, green = physiology. Size = probability; arrow weight = probability both ends are "
               "present. Directions: clinical knowledge. Disease-to-disease strengths: MIMIC-IV co-coding, age-adjusted.")
with tab_explain:
    for finding, shares in joint.explained_by.items():
        st.write(f"**{finding.replace('_', ' ')}**: " + ", ".join(f"{name(p)} {pct(s)}" for p, s in shares[:3]))
    st.caption("A finding counts once. Crackles and BNP read out congestion; once congestion is explained, they stop "
               "pushing other causes (explaining away).")
with tab_sources:
    if named:
        entry = next(e for e in report.differential.ranked if e.slug == named[0][0])
        _, steps, _ = views.waterfall(entry)
        published = views.provenance_share(steps, frozenset({"sourced", "approximate"}))
        if published is not None:
            st.write(f"**{name(entry.slug)}**: {published:.0%} of the evidence weight rests on published "
                     "sensitivity/specificity (sourced or approximate); the rest is estimated and flagged.")
        st.dataframe(views.step_sources(entry, steps), use_container_width=True, hide_index=True)
    st.caption("LR+ = sensitivity / (1 - specificity); LR- = (1 - sensitivity) / specificity. Tiers: sourced (read in "
               "the PubMed abstract), approximate (published value via a secondary summary), estimated (clinical "
               "judgment, owner review).")

# ---------------------------------------------------------------- 4. how it learns -----------------------------------
st.markdown("### 4. How it learns, safely")
st.caption("Only the reader learns. The probabilities, likelihood ratios, priors and test logic never train. A proposer "
           "(offline span learner, or Microsoft Agent Lightning APO) suggests phrases from synthetic notes; each phrase "
           "must pass a precision screen, a synthetic holdout, and a local check on real notes that no model ever sees. "
           "Fail any gate and the active reader stays as it was.")
left, right = st.columns([2, 3])
with left:
    st.markdown("**On this case**")
    on, off = extract_states(text, learned_entries), extract_states(text, [])
    gained = [k for k, v in on.items() if v and off.get(k) is not True]
    if gained:
        labels = lexicon.finding_labels()
        lowered = text.lower()
        for key in gained:
            phrase = next((e.phrase for e in learned_entries if e.key == key and lexicon.signal_state(lowered, e.phrase)), "")
            st.write(f"'{phrase}' -> {labels.get(key, key)}")
        with lexicon.using([]):
            baseline = _analyze(orchestrator(), case_id, text, st.session_state["structured"], st.session_state["ordered"])
        base_post = views.posterior_map(baseline)
        base_named = sorted(((k, v) for k, v in base_post.items() if k != views.voi.OTHER), key=lambda kv: -kv[1])
        base_joint = from_report(baseline).co_existing(0.5)
        st.caption(f"Hand-written reader only: {len([k for k, v in off.items() if v])} findings, top label "
                   f"{name(base_named[0][0]) if base_named else 'none'} {pct(base_named[0][1]) if base_named else ''}, "
                   f"{len(base_joint)} likely conditions, {pct(base_post.get(views.voi.OTHER, 0.0))} outside the catalog. "
                   f"With learned phrases: {len([k for k, v in on.items() if v])} findings.")
    else:
        st.write("No learned phrase changes how this note is read.")
with right:
    st.markdown("**Every version the ratchet tried**")
    history = []
    for row in registry["versions"]:
        gate = row.get("gate") or {}
        hold = (gate.get("synthetic_holdout") or {})
        real = gate.get("real") or {}
        b, c = real.get("all_dev_base") or {}, real.get("all_dev_candidate") or {}
        history.append({
            "version": row["version"], "proposer": row["source"], "decision": row["status"],
            "phrases": len(row["entries"]),
            "synthetic recall": (f"{hold['base']['recall']:.0%} -> {hold['candidate']['recall']:.0%}" if hold else ""),
            "real notes top-1": (f"{b['top1']:.1%} -> {c['top1']:.1%}" if b.get("top1") is not None else ""),
            "real notes log loss": (f"{b['logloss']:.3f} -> {c['logloss']:.3f}" if b.get("logloss") is not None else ""),
        })
    st.dataframe(history, use_container_width=True, hide_index=True)
    active_row = next(v for v in registry["versions"] if v["version"] == learned_version)
    real = (active_row.get("gate") or {}).get("real") or {}
    if real.get("all_dev_base"):
        b, c = real["all_dev_base"], real["all_dev_candidate"]
        dropped = ", ".join(k.replace("_", " ") for k in real.get("groups_dropped_on_A", [])) or "none"
        st.write(f"**{learned_version} on real notes** (DiReCT dev, {b['n_in_scope']} in-scope + {b['n_out_of_scope']} "
                 f"out-of-catalog): top-1 {b['top1']:.1%} -> {c['top1']:.1%}, log loss {b['logloss']:.3f} -> "
                 f"{c['logloss']:.3f}, confident out-of-catalog errors {b['oos_silent_confident']:.1%} -> "
                 f"{c['oos_silent_confident']:.1%}. Phrase groups the real notes rejected: {dropped}.")
    lightning = lightning_status()
    st.caption(f"Agent Lightning here: {lightning.mode} ({lightning.reason}) Real-notes columns: DiReCT dev, local, "
               "aggregates only; the frozen held-out sets were not used.")
