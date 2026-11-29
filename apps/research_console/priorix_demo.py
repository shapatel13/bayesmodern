"""PRIORI-X: open-world, multi-condition, cost- and harm-aware Bayesian diagnosis.

    streamlit run apps/research_console/priorix_demo.py

Three views:
- Diagnose a note: paste or type any note (or start from an example) and the engine reads, reasons and recommends
  live. Read -> Think -> Act, with the words it used highlighted in the note.
- Real-world validation: the frozen Dec 2 held-out results (DiReCT and SDBench), aggregates only.
- How it learns: the gated, versioned reader lexicon.

Design choices for understanding (cognitive science):
- Natural frequencies ("88 out of 100") instead of bare percentages (Gigerenzer & Hoffrage 1995).
- Evidence highlighted where it sits in the note (spatial contiguity, Mayer), with a one-line hover explanation.
- One question per block, three to four items per group (working memory), details behind expanders.
- One color per condition everywhere; position and length carry the numbers.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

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
from learning.context_rules import mention_state  # noqa: E402
from learning.ratchet import extract_states  # noqa: E402
from llm.extraction import KEYWORD_FINDINGS, NEGATED_FINDING_ALIASES, NEGATION_PREFIXES  # noqa: E402
from ui import dec2_views as views  # noqa: E402

HERE = Path(__file__).parent
CASE_DIRS = (HERE / "demo_cases_comorbidity", HERE / "demo_cases")
VALIDATION_BINS = HERE / "data" / "validation_bins.json"
OTHER = views.voi.OTHER
OWN = "__own__"

# Tokens. Ink and surfaces are cool clinical greys; the categorical slots are the validated reference palette
# (dataviz skill, slots 1-3 pass all-pairs CVD checks); identity is always also carried by a text label.
INK, INK2, INK3, LINE, SURFACE, PAGE = "#14213d", "#4b5568", "#8a94a6", "#dfe4ec", "#ffffff", "#f3f5f8"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a")
REST, UNLISTED, ACT = "#c9d0db", "#7c8596", "#b7791f"
FONT = "Public Sans, system-ui, -apple-system, Segoe UI, sans-serif"

SHORT = {"m_inflammation": "Inflammation", "m_airflow": "Airflow obstruction", "m_hypoperfusion": "Low blood flow",
         "m_wob": "Work of breathing", "m_congestion": "Fluid congestion", "m_injury": "Heart muscle injury",
         "heart_failure": "Heart failure", "copd_exacerbation": "COPD flare", "atrial_fibrillation": "Atrial fibrillation",
         "pneumonia": "Pneumonia", "aki": "Acute kidney injury", "demand_ischemia": "Demand ischemia",
         "acs": "Heart attack (ACS)", "pe": "Pulmonary embolism", "upper_gi_bleed": "Upper GI bleed", "stroke": "Stroke",
         "asthma_exacerbation": "Asthma flare", "pyelonephritis_urosepsis": "Urosepsis", "dka": "DKA",
         "pneumothorax": "Pneumothorax", "aortic_dissection": "Aortic dissection", "pericarditis": "Pericarditis",
         "gerd": "Reflux", "peptic_ulcer_gastritis": "Peptic ulcer", "iatrogenic_medication_toxicity": "Drug toxicity",
         "metabolic_encephalopathy": "Metabolic encephalopathy", "urinary_obstruction": "Urinary obstruction",
         OTHER: "Not on the engine's list"}

for option, value in (("theme.base", "light"), ("theme.primaryColor", INK), ("theme.backgroundColor", PAGE),
                      ("theme.secondaryBackgroundColor", "#e9edf2"), ("theme.textColor", INK)):
    st._config.set_option(option, value)  # same as .streamlit/config.toml, so the app looks right however it is launched
st.set_page_config(page_title="PRIORI-X", page_icon="◐", layout="wide", initial_sidebar_state="collapsed")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root {{ --ink:{INK}; --ink2:{INK2}; --ink3:{INK3}; --line:{LINE}; --surface:{SURFACE}; --page:{PAGE}; --act:{ACT}; }}
html, body, .stApp, [data-testid="stAppViewContainer"] {{ background: var(--page); color: var(--ink);
  font-family: {FONT}; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp button p, [data-baseweb="select"] div {{ font-family: {FONT}; }}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], [data-testid="collapsedControl"],
#MainMenu, footer {{ display: none !important; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 4rem; max-width: 1360px; }}
h1, h2, h3, h4 {{ font-family: {FONT}; color: var(--ink); letter-spacing: -0.01em; }}

.brand {{ display:flex; align-items:baseline; gap:14px; margin-bottom: 2px; }}
.brand b {{ font-size: 30px; font-weight: 700; letter-spacing: -0.02em; }}
.brand span {{ color: var(--ink2); font-size: 16px; }}
.tagline {{ color: var(--ink2); font-size: 14px; margin: 0 0 6px 0; max-width: 78ch; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ font-size: 16px; font-weight: 600; padding: 10px 16px; color: var(--ink2); }}
.stTabs [aria-selected="true"] {{ color: var(--ink); }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: var(--ink); }}

.step {{ display:flex; gap:12px; align-items:flex-start; margin: 6px 0 10px 0; }}
.step .n {{ flex: none; width: 30px; height: 30px; border-radius: 50%; background: var(--ink); color:#fff;
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:15px; margin-top:2px; }}
.step h3 {{ margin: 0; padding: 0; font-size: 21px; font-weight: 700; }}
.step p {{ margin: 2px 0 0 0; color: var(--ink2); font-size: 14.5px; }}
.sub {{ font-weight: 650; font-size: 15.5px; margin: 14px 0 2px 0; color: var(--ink); }}
.one {{ color: var(--ink2); font-size: 13.5px; margin: 0 0 8px 0; }}

.tip {{ position: relative; cursor: help; }}
.tip .i {{ display:inline-flex; width:17px; height:17px; border-radius:50%; border:1.5px solid var(--ink3); color: var(--ink3);
  font-size: 11px; font-weight: 700; align-items:center; justify-content:center; margin-left: 6px; vertical-align: 1px; }}
.tip:hover::after, .tip:focus::after {{ content: attr(data-tip); position: absolute; left: 0; top: calc(100% + 6px);
  width: max-content; max-width: 340px; background: var(--ink); color: #fff; padding: 9px 11px; border-radius: 8px;
  font-size: 13px; font-weight: 400; line-height: 1.45; z-index: 9999; white-space: normal; box-shadow: 0 6px 24px rgba(20,33,61,.22); }}

.note {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 17.5px; line-height: 1.75; background: var(--surface);
  border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; color: var(--ink); max-width: 72ch; }}
.note mark {{ background: none; color: inherit; padding: 0 1px; border-bottom: 2.5px solid #2a78d6; cursor: help;
  position: relative; }}
.note mark.neg {{ border-bottom: 2.5px dotted {INK3}; color: {INK2}; }}
.note mark.learned {{ border-bottom-color: #1baf7a; }}
.note mark:hover::after {{ content: attr(data-tip); position: absolute; left: 0; top: calc(100% + 6px); width: max-content;
  max-width: 320px; background: var(--ink); color:#fff; font-family: {FONT}; font-size: 13px; line-height: 1.45;
  padding: 8px 10px; border-radius: 8px; z-index: 9999; white-space: normal; }}
.note .res {{ display:block; margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--line); }}
.note .res b {{ font-family: {FONT}; font-size: 13px; color: var(--ink2); font-weight: 600; }}
.key {{ display:flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--ink2); margin: 8px 0 0 0; }}
.key i {{ display:inline-block; width: 22px; height: 0; border-bottom: 2.5px solid #2a78d6; vertical-align: 4px; margin-right: 6px; }}
.chips {{ display:flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; }}
.chip {{ background: var(--surface); border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px; font-size: 13px; color: var(--ink2); }}

.answer {{ font-size: 26px; font-weight: 700; line-height: 1.25; letter-spacing: -0.015em; margin: 0 0 4px 0; }}
.answer-sub {{ font-size: 16px; color: var(--ink2); margin: 0 0 14px 0; }}
.dist {{ display:flex; flex-wrap: wrap; gap: 18px 28px; align-items: center; }}
.grid {{ display: grid; grid-template-columns: repeat(10, 22px); gap: 5px; margin: 4px 0 10px 0; }}
.grid div {{ width: 22px; height: 22px; border-radius: 5px; }}
.grid div.u {{ background: repeating-linear-gradient(45deg, {UNLISTED} 0 3px, #e9ecf1 3px 6px); }}
.legend-row {{ display:flex; align-items:center; gap: 10px; font-size: 15px; margin: 3px 0; }}
.legend-row .sw {{ width: 14px; height: 14px; border-radius: 4px; flex: none; }}
.legend-row .sw.u {{ background: repeating-linear-gradient(45deg, {UNLISTED} 0 3px, #e9ecf1 3px 6px); }}
.legend-row b {{ min-width: 34px; text-align: right; font-variant-numeric: tabular-nums; }}

.card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; }}
.card.act {{ border-left: 5px solid var(--act); }}
.card .verb {{ font-size: 13px; color: var(--ink2); font-weight: 600; margin-bottom: 2px; }}
.card .what {{ font-size: 22px; font-weight: 700; margin-bottom: 4px; }}
.card .why {{ font-size: 14.5px; color: var(--ink2); }}
.treat {{ display:flex; gap:8px; align-items:center; font-size: 15px; margin: 4px 0; }}
.treat .dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--act); }}

.kpi {{ background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; height: 100%; }}
.kpi .q {{ font-size: 14px; color: var(--ink2); font-weight: 600; }}
.kpi .big {{ font-size: 34px; font-weight: 700; letter-spacing: -0.02em; margin: 4px 0 2px 0; font-variant-numeric: tabular-nums; }}
.kpi .big s {{ color: var(--ink3); font-weight: 500; font-size: 22px; text-decoration: none; margin-right: 6px; }}
.kpi .one {{ margin: 4px 0 0 0; }}
.fine {{ color: var(--ink3); font-size: 12.5px; }}
.funnel {{ display:flex; gap: 0; align-items: stretch; margin: 6px 0 4px 0; }}
.funnel div {{ flex: 1; padding: 10px 12px; border: 1px solid var(--line); background: var(--surface); margin-right: -1px; }}
.funnel div:first-child {{ border-radius: 10px 0 0 10px; }}
.funnel div:last-child {{ border-radius: 0 10px 10px 0; }}
.funnel b {{ display:block; font-size: 24px; font-variant-numeric: tabular-nums; }}
.funnel span {{ font-size: 13px; color: var(--ink2); }}
div[data-testid="stExpander"] details {{ border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }}
div[data-testid="stExpander"] summary p {{ font-weight: 600; font-size: 15px; }}
textarea {{ font-family: 'Source Serif 4', Georgia, serif !important; font-size: 16.5px !important; line-height: 1.6 !important; }}
.stButton button[kind="primary"] {{ background: var(--ink); border-color: var(--ink); }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------- helpers
@st.cache_resource
def orchestrator():
    return build_offline_orchestrator(empirical_priors=True)


@st.cache_data
def load_cases() -> dict[str, dict]:
    cases = {}
    for folder in CASE_DIRS:
        for path in sorted(folder.glob("*.json")):
            case = json.loads(path.read_text(encoding="utf-8"))
            case["title"] = re.sub(r"^\([a-z]\)\s*", "", case["title"])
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
    return f"${x:,.0f}"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def tip(text: str, label: str = "") -> str:
    """A hover explanation: an (i) badge, or a label with one."""
    return f'<span class="tip" tabindex="0" data-tip="{esc(text)}">{label}<span class="i">i</span></span>'


def step(n: int, title: str, line: str) -> None:
    st.html(f'<div class="step"><div class="n">{n}</div><div><h3>{esc(title)}</h3><p>{line}</p></div></div>')


def sub(title: str, line: str = "", hover: str = "") -> None:
    st.html(f'<div class="sub">{esc(title)}{tip(hover) if hover else ""}</div>'
            + (f'<p class="one">{line}</p>' if line else ""))


def chart_layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, size=14, color=INK),
                      hoverlabel=dict(bgcolor=INK, font=dict(family=FONT, size=13, color="#fff"), bordercolor=INK), **kw)
    return fig


PLOT_CONFIG = {"displayModeBar": False}


def phrases_by_key(learned: list) -> dict[str, list[tuple[str, bool]]]:
    out: dict[str, list[tuple[str, bool]]] = {}
    for phrase, (key, _) in {**KEYWORD_FINDINGS, **NEGATED_FINDING_ALIASES}.items():
        out.setdefault(key, []).append((phrase, False))
    for entry in learned:
        out.setdefault(entry.key, []).append((entry.phrase, True))
    return out


def effects_by_finding(report, top: int = 4) -> dict[str, list[tuple[str, float]]]:
    """finding key -> [(diagnosis, likelihood ratio)] for the leading diagnoses."""
    out: dict[str, list[tuple[str, float]]] = {}
    for entry in report.differential.ranked[:top]:
        for item in entry.evidence_for + entry.evidence_against:
            if item.applied_lr > 0 and abs(item.applied_lr - 1.0) > 0.05:
                out.setdefault(item.finding_key, []).append((entry.slug, item.applied_lr))
    return out


def lr_words(lr: float) -> str:
    return f"{lr:.1f}× more likely" if lr >= 1 else f"{1 / lr:.1f}× less likely"


def highlight(text: str, findings, learned: list, effects: dict) -> tuple[str, list[str]]:
    """The note as HTML with every phrase the reader used underlined; returns (html, findings with no phrase)."""
    lowered = text.lower()
    by_key = phrases_by_key(learned)
    spans = []
    for finding in findings:
        for phrase, is_learned in by_key.get(finding.key, []):
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(phrase.lower())}(?![a-z0-9])", lowered):
                state = mention_state(lowered, match.start(), match.end(), NEGATION_PREFIXES)
                if state is None:
                    continue
                spans.append((match.start(), match.end(), finding, bool(state), is_learned))
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    chosen, cursor = [], -1
    for span in spans:
        if span[0] >= cursor:
            chosen.append(span)
            cursor = span[1]
    shown = {s[2].key for s in chosen}
    out, last = [], 0
    for start, end, finding, present, is_learned in chosen:
        out.append(esc(text[last:start]))
        said = f"Read as: {finding.label}" + ("" if present else " — absent") + "."
        moves = effects.get(finding.key, [])
        if moves:
            said += " " + "; ".join(f"{name(d)} {lr_words(lr)}" for d, lr in moves[:3]) + "."
        if is_learned:
            said += " (A phrase the reader taught itself.)"
        css = ("neg " if not present else "") + ("learned" if is_learned else "")
        out.append(f'<mark class="{css.strip()}" data-tip="{esc(said)}">{esc(text[start:end])}</mark>')
        last = end
    out.append(esc(text[last:]))
    body = "".join(out).replace("\n\n", "<br><br>").replace("\n", "<br>")
    unshown = [f.label for f in findings if f.key not in shown and f.present]
    return body, unshown


def slot_colors(ranked_slugs: list[str]) -> dict[str, str]:
    colors = {OTHER: UNLISTED}
    for slug, color in zip([s for s in ranked_slugs if s != OTHER][:3], SLOTS):
        colors[slug] = color
    return colors


# ------------------------------------------------------------------------------------------------- state
cases = load_cases()
registry = lexicon.load_registry()
learned_version = registry["active_version"]
learned_all = lexicon.version_entries(registry, learned_version)

state = st.session_state
state.setdefault("source", "abbreviated-ed-note")
state.setdefault("results", [])          # [{slug, name, cost, text, findings}]
state.setdefault("snapshots", [])
state.setdefault("use_learned", True)
state.setdefault("per_unit", int(config()["dollars_per_harm_unit"]))
if "note_text" not in state:
    first = cases[state["source"]]
    state["note_text"] = f"{first['vignette']}\n\n{first['history_and_exam']}"


def load_source() -> None:
    source = state["source_pick"]
    state["source"] = source
    state["results"], state["snapshots"] = [], []
    if source == OWN:
        state["note_text"] = ""
    else:
        case = cases[source]
        state["note_text"] = f"{case['vignette']}\n\n{case['history_and_exam']}"
    state["note_box"] = state["note_text"]
    state["editing"] = source == OWN


def note_changed() -> None:
    state["note_text"] = state["note_box"]
    state["snapshots"] = []


def order_test(slug: str, recorded: dict | None) -> None:
    text = recorded["text"] if recorded else state.get("typed_result", "")
    state["results"].append({"slug": slug, "name": TEST_CATALOG[slug].name,
                             "cost": TEST_CATALOG[slug].direct_cost + CLINICIAN_VISIT_COST, "text": text,
                             "findings": (recorded or {}).get("findings")})
    state["typed_result"] = ""


def clear_results() -> None:
    state["results"], state["snapshots"] = [], []


# ------------------------------------------------------------------------------------------------- header
head_left, head_right = st.columns([5, 1.2], vertical_alignment="bottom")
with head_left:
    st.html('<div class="brand"><b>PRIORI-X</b><span>Diagnosis that shows its work</span></div>'
            '<p class="tagline">Reads a clinical note, estimates how likely each condition is, including "something '
            'not on its list", and says whether to treat, test or stop. Every number traces to a published study or '
            'a flagged estimate. No language model in the reasoning.</p>')
with head_right:
    with st.popover("Settings", use_container_width=True):
        state["use_learned"] = st.toggle(f"Self-taught reader phrases ({learned_version}, {len(learned_all)})",
                                         value=state["use_learned"],
                                         help="Shorthand phrases the reader learned and kept only after passing "
                                              "its safety gates. Switch off to see the hand-written reader alone.")
        state["per_unit"] = st.select_slider("Dollar value of avoiding one unit of harm",
                                             options=[250, 500, 1000, 2000, 5000], value=state["per_unit"],
                                             format_func=usd,
                                             help="Lower = more frugal testing. Higher = test more readily.")
        st.caption("Research prototype. Not for clinical use. Example notes are synthetic.")

tab_dx, tab_val, tab_learn = st.tabs(["Diagnose a note", "Real-world validation", "How it learns"])
learned = learned_all if state["use_learned"] else []

# ------------------------------------------------------------------------------------------------- diagnose
with tab_dx:
    picks = [OWN, *cases]
    st.selectbox("Start from", picks, index=picks.index(state["source"]), key="source_pick", on_change=load_source,
                 format_func=lambda k: "My own note (type or paste below)" if k == OWN else f"Example: {cases[k]['title']}",
                 help="Every example is a synthetic note written for this demo. Edit it freely: the engine re-reads "
                      "whatever is in the box.")
    case = cases.get(state["source"])

    analysis_text = state["note_text"]
    structured: dict = {}
    for res in state["results"]:
        if res.get("findings"):
            for key, present in res["findings"].items():
                structured[key] = ClinicalFinding(key=key, label=key.replace("_", " "), present=present,
                                                  source_type="user_supplied")
        elif res.get("text"):
            analysis_text += f"\n\n{res['text']}"
    ordered = [r["slug"] for r in state["results"]]

    if not analysis_text.strip():
        report = None
    else:
        with lexicon.using(learned):
            report = _analyze(orchestrator(), state["source"], analysis_text, structured, ordered)

    col_read, col_think = st.columns([1, 1.08], gap="large")
    with col_read:
        step(1, "Read", "What the engine picked up from the note. Hover any underlined words to see how it read them.")
        state.setdefault("editing", not state["note_text"].strip())
        edit = st.toggle("Edit the note", key="editing")
        if edit or report is None:
            state["note_box"] = state["note_text"]
            st.text_area("Clinical note", key="note_box", height=230, on_change=note_changed,
                         label_visibility="collapsed",
                         placeholder="e.g. 72F with 3 days of worsening dyspnea and orthopnea. JVD, bibasilar crackles, "
                                     "2+ leg edema. BP 150/90, HR 104, SpO2 89% on room air.")
            st.caption("Press Ctrl+Enter or click outside the box to re-read. Switch off 'Edit the note' to see what "
                       "was picked up.")
        if report is not None:
            effects = effects_by_finding(report)
            body, unshown = highlight(state["note_text"], report.context.findings, learned, effects)
            for res in state["results"]:
                body += (f'<span class="res"><b>{esc(res["name"])} result</b><br>{esc(res["text"])}</span>')
            if edit and state["results"]:
                st.html("".join(f'<p class="one"><b>{esc(r["name"])}:</b> {esc(r["text"])}</p>' for r in state["results"]))
            if not edit:
                st.html(f'<div class="note">{body}</div>')
                st.html('<div class="key"><span><i></i>present</span><span><i style="border-bottom-style:dotted;'
                        f'border-color:{INK3}"></i>stated as absent</span><span><i style="border-color:#1baf7a"></i>'
                        'phrase the reader taught itself</span></div>')
            present = [f for f in report.context.findings if f.present]
            if unshown:
                st.html('<p class="one" style="margin-top:12px">Also read from numbers and context: '
                        + ", ".join(esc(u) for u in unshown[:8]) + "</p>")
            st.html(f'<p class="fine">{len(present)} findings present, '
                    f'{len(report.context.findings) - len(present)} stated as absent.</p>')

    if report is None:
        with col_think:
            step(2, "Think", "Type or paste a note on the left and the engine will reason over it here.")
    else:
        post = views.posterior_map(report)
        single = {e.slug: float(e.posterior) for e in report.differential.ranked}
        complaint = parse_presentation(analysis_text).complaint
        values, joint_risk, risk = value_tests(report.context.findings, single, complaint, TEST_CATALOG.values(),
                                               dollars_per_unit=state["per_unit"], completed=set(ordered))
        marginals = joint_risk.marginals
        spent = 2 * CLINICIAN_VISIT_COST + sum(r["cost"] for r in state["results"])
        if len(state["snapshots"]) <= len(state["results"]):
            state["snapshots"].append({"label": "Note" if not state["snapshots"] else state["results"][-1]["name"],
                                       "marginals": dict(marginals), "cost": spent})

        icons = views.icon_array(post, 100)
        counts: dict[str, int] = {}
        for slug in icons:
            counts[slug] = counts.get(slug, 0) + 1
        ranked = sorted(counts, key=lambda s: (s == OTHER, -counts[s]))
        colors = slot_colors(ranked)

        with col_think:
            step(2, "Think", "How likely each explanation is. Read the squares as 100 patients with this exact note.")
            top = next((s for s in ranked if s != OTHER), None)
            unlisted = counts.get(OTHER, 0)
            if top and counts[top] >= 50:
                headline = f"Most likely: {name(top)}"
                line = f"About {counts[top]} of 100 patients with this note would have it."
            elif top and unlisted < 60:
                headline = f"Leading: {name(top)}, not settled"
                line = (f"About {counts[top]} of 100 patients with this note would have it"
                        + (f", and {unlisted} something outside its list" if unlisted >= 10 else "")
                        + ". The next test is chosen to settle it.")
            else:
                headline = "Probably something the engine doesn't cover"
                line = (f"About {unlisted} of 100 patients with this note would have a condition outside its 27. "
                        "It says so rather than forcing a guess.")
            st.html(f'<div class="answer">{esc(headline)}</div><div class="answer-sub">{esc(line)}</div>')
            cells = "".join(
                f'<div class="u" title="{esc(name(s))}"></div>' if s == OTHER else
                f'<div style="background:{colors.get(s, REST)}" title="{esc(name(s))}"></div>' for s in
                sorted(icons, key=lambda s: (ranked.index(s) if s in ranked else 99)))
            rows, rest = [], 0
            for slug in ranked:
                if slug != OTHER and slug in colors:
                    rows.append(f'<div class="legend-row"><span class="sw" style="background:{colors[slug]}"></span>'
                                f'<b>{counts[slug]}</b> {esc(name(slug))}</div>')
                elif slug != OTHER:
                    rest += counts[slug]
            if rest:
                rows.append(f'<div class="legend-row"><span class="sw" style="background:{REST}"></span><b>{rest}</b> '
                            'other conditions on its list</div>')
            if unlisted:
                rows.append(f'<div class="legend-row"><span class="sw u"></span><b>{unlisted}</b> not on its list '
                            + tip("The engine knows 27 conditions. Instead of forcing every patient into one of them, "
                                  "it keeps a share for 'something else', learned from 155,539 real ED admissions "
                                  "(MIMIC-IV). On held-out real notes this cut confident wrong answers from 22% to 8%.")
                            + "</div>")
            st.html(f'<div class="dist"><div class="grid">{cells}</div><div>{"".join(rows)}</div></div>')

            together = [(d, p) for d, p in joint_risk.configurations[:4] if d]
            multi = [(d, p) for d, p in together if len(d) > 1]
            sub("More than one thing at once?", "Patients often have several problems. Most likely combinations:",
                "The squares above assume one explanation per patient. This second model lets conditions co-exist and links them by "
                "physiology (e.g. a GI bleed can starve the heart of oxygen: demand ischemia). Strengths come from "
                "MIMIC-IV co-coding.")
            combo = "".join(f'<span class="chip"><b style="color:{INK}">{pct(p)}</b>&nbsp; '
                            f'{esc(" + ".join(name(x) for x in d) + (" alone" if len(d) == 1 else ""))}</span>' for d, p in together[:4])
            st.html(f'<div class="chips">{combo}</div>' + ("" if multi else
                    '<p class="fine">No combination of two or more stands out yet.</p>'))

        # ------------------------------------------------------------------ act
        st.html('<div style="height:8px"></div>')
        step(3, "Act", "Treat what is likely enough to treat, order the one test worth its cost and risk, or stop.")
        act_left, act_right = st.columns([1, 1.08], gap="large")
        with act_left:
            best = values[0] if values and values[0].net > 0 else None
            if best:
                why = (f"Expected to prevent {best.value:.1f} units of harm for {usd(best.price)} plus the risk of the test "
                       f"itself. Nothing else on the menu does more good per dollar.")
                st.html(f'<div class="card act"><div class="verb">Next test</div><div class="what">{esc(best.name)}</div>'
                        f'<div class="why">{esc(why)} {tip("Value = expected harm avoided by the decisions this result could change, minus its price (in harm units at your dollar setting), the cost of a review, and the test’s own risk. Ranked across all 21 tests.")}</div></div>')
                choice = best.slug
            else:
                st.html('<div class="card act"><div class="verb">Next test</div><div class="what">Stop testing</div>'
                        '<div class="why">No test is expected to prevent more harm than it costs. Act on the treat '
                        'list below.</div></div>')
                choice = None
            if risk.treat:
                st.html('<div class="sub">Treat now ' + tip("Treat when the chance a condition is present passes its "
                        "threshold: harm of treating needlessly ÷ (that + harm of missing it). Pauker & Kassirer, 1980.")
                        + "</div>" + "".join(f'<div class="treat"><span class="dot"></span>{esc(name(d))} '
                                             f'<span class="fine">({pct(marginals[d])}, needs {pct(risk.thresholds[d])})</span></div>'
                                             for d in risk.treat))
            options = [v.slug for v in values]
            st.html('<div style="height:6px"></div>')
            pick_col, btn_col = st.columns([1.6, 1], vertical_alignment="bottom")
            with pick_col:
                manual = st.selectbox("Test to order", ["(recommended)"] + options,
                                      format_func=lambda s: f"Recommended: {TEST_CATALOG[choice].name}" if s == "(recommended)"
                                      and choice else ("Choose a test" if s == "(recommended)" else TEST_CATALOG[s].name))
            slug = choice if manual == "(recommended)" else manual
            recorded = (case or {}).get("results", {}).get(slug) if slug else None
            with btn_col:
                st.button(f"Order {TEST_CATALOG[slug].name}" if slug else "Order", type="primary",
                          disabled=slug is None or (recorded is None and not state.get("typed_result", "").strip()),
                          use_container_width=True, on_click=order_test, args=(slug, recorded))
            if slug and recorded is None:
                if case:
                    st.html('<p class="one">This example has no recorded result for that test. Type one to see '
                            'how it would change the picture.</p>')
                st.text_input(f"What did the {TEST_CATALOG[slug].name} show?", key="typed_result",
                              placeholder="Write it as you would in the chart, e.g. 'Troponin 0.11, rising'.",
                              help="The engine reads the result like the rest of the note.")
            if state["results"]:
                st.button("Clear test results", type="tertiary", on_click=clear_results)
            st.html(f'<p class="fine">Spent so far {usd(spent)} (two clinician reviews plus tests).</p>')
        with act_right:
            rows = sorted(joint_risk.diseases, key=lambda d: -marginals[d])[:6]
            fig = go.Figure()
            fig.add_bar(y=[name(d) for d in rows], x=[marginals[d] for d in rows], orientation="h",
                        marker=dict(color=[INK if d in risk.treat else REST for d in rows], cornerradius=4),
                        customdata=[[risk.thresholds[d], "Treat now" if d in risk.treat else "Not yet"] for d in rows],
                        hovertemplate="<b>%{y}</b><br>Chance present: %{x:.0%}<br>Treat above: %{customdata[0]:.0%}"
                                      "<br>%{customdata[1]}<extra></extra>", name="Chance present")
            fig.add_scatter(y=[name(d) for d in rows], x=[risk.thresholds[d] for d in rows], mode="markers",
                            marker=dict(symbol="line-ns", size=26, line=dict(width=3.5, color=ACT)), name="Treat above",
                            hovertemplate="Treat when above %{x:.0%}<extra></extra>")
            chart_layout(fig, 64 + 44 * len(rows), barmode="overlay", showlegend=False,
                         yaxis=dict(autorange="reversed", ticks="", showline=False),
                         xaxis=dict(tickformat=".0%", range=[0, 1.02], gridcolor=LINE, zeroline=False))
            sub("Chance each condition is present, against the line where treating becomes worth it",
                f"Dark bar = past its line: treat. The orange tick is how sure we need to be. "
                f"Expected harm right now: {risk.total:.1f} units.")
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

        # ------------------------------------------------------------------ why
        st.html('<div style="height:10px"></div>')
        step(4, "Why", "Open any panel for the reasoning behind the numbers.")
        lead = next((e for e in report.differential.ranked if e.slug == top), None)
        with st.expander(f"How the evidence moved {name(top) if top else 'the leading diagnosis'}", expanded=True):
            if lead:
                _, steps, _ = views.waterfall(lead)
                items = sorted([s for s in steps if s.provenance != "competition"], key=lambda s: -abs(s.delta))[:7]
                sub("Each finding multiplies the odds", f"Starting point: {pct(lead.prior)} of ED patients with this "
                    f"complaint had {name(lead.slug)} (MIMIC-IV). After the evidence: {pct(lead.posterior)}.",
                    "Each finding has a likelihood ratio from published sensitivity and specificity. Ratios multiply the "
                    "odds; bars show them on a log scale so 2× up and 2× down are the same length.")
                if items:
                    fig = go.Figure()
                    lrs = [pow(2.718281828, s.delta) for s in items]
                    fig.add_bar(y=[s.label for s in items], x=[s.delta for s in items], orientation="h",
                                marker=dict(color=[colors.get(lead.slug, SLOTS[0]) if s.delta > 0 else REST for s in items],
                                            cornerradius=4),
                                text=[lr_words(lr) for lr in lrs], textposition="outside", cliponaxis=False,
                                customdata=[s.provenance for s in items],
                                hovertemplate="<b>%{y}</b><br>%{text}<br>Source tier: %{customdata}<extra></extra>")
                    pos_max = max([s.delta for s in items if s.delta > 0], default=0.0)
                    neg_max = max([-s.delta for s in items if s.delta < 0], default=0.0)
                    unit = max(pos_max, neg_max)
                    chart_layout(fig, 60 + 40 * len(items), showlegend=False,
                                 yaxis=dict(autorange="reversed", ticks=""),
                                 xaxis=dict(range=[-(neg_max * 1.6 + 0.25 * unit), pos_max * 1.6 + 0.25 * unit], zeroline=True, zerolinecolor=INK3, zerolinewidth=1.5,
                                            showticklabels=False, gridcolor=LINE))
                    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
                    st.html('<p class="fine">Right of the line pushes toward the diagnosis, left pushes away. '
                            'The remaining shift comes from competition with the other candidates.</p>')
                else:
                    st.write("No finding in the note changes this diagnosis yet; it rests on how common it is.")

        with st.expander("How the picture changed with each test", expanded=len(state["snapshots"]) > 1):
            snaps = state["snapshots"]
            if len(snaps) > 1:
                tracked = sorted(joint_risk.diseases, key=lambda d: -marginals[d])[:4]
                line_colors = {**{d: c for d, c in colors.items() if d != OTHER}}
                fallback = iter(("#6250d6", "#e87ba4", "#008300"))
                fig = go.Figure()
                for d in tracked:
                    fig.add_scatter(x=[s["label"] for s in snaps], y=[s["marginals"].get(d, 0.0) for s in snaps], name=name(d),
                                    mode="lines+markers", line=dict(width=2.5, color=line_colors.get(d) or next(fallback)),
                                    marker=dict(size=9, line=dict(width=2, color=SURFACE)),
                                    hovertemplate="%{x}: %{y:.0%}<extra>" + name(d) + "</extra>")
                chart_layout(fig, 300, showlegend=True, legend=dict(orientation="h", y=-0.2),
                             yaxis=dict(tickformat=".0%", range=[0, 1.02], gridcolor=LINE, title="Chance present"),
                             xaxis=dict(gridcolor=LINE))
                st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
            else:
                st.write("Order a test and its effect on each condition appears here.")

        with st.expander("How conditions cause each other (causal graph)"):
            nodes = [n for n in joint_risk.nodes if joint_risk.marginals[n] >= 0.15]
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
                   for d, m in layers.items() for i, n in enumerate(sorted(m, key=lambda x: -joint_risk.marginals[x]))}
            strength = {(a, b): p for a, b, p in joint_risk.active_edges}
            graph = go.Figure()
            for e in edges:
                p = strength.get((e.parent, e.child), 0.0)
                (x0, y0), (x1, y1) = pos[e.parent], pos[e.child]
                graph.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                                     arrowhead=2, arrowwidth=1 + 4 * p, standoff=16, startstandoff=16,
                                     arrowcolor=INK2 if p >= 0.2 else LINE)
            graph.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                              text=[f"{name(n)} {pct(joint_risk.marginals[n])}" for n in nodes], textposition="bottom center",
                              hovertext=[("Body process" if n in MECHANISMS else "Condition") + f": {name(n)}, "
                                         f"{pct(joint_risk.marginals[n])} likely" for n in nodes], hoverinfo="text",
                              marker=dict(size=[16 + 30 * joint_risk.marginals[n] for n in nodes],
                                          color=["#1baf7a" if n in MECHANISMS else SLOTS[0] for n in nodes],
                                          line=dict(color=SURFACE, width=2)))
            chart_layout(graph, 140 + 95 * max((len(v) for v in layers.values()), default=1), showlegend=False,
                         xaxis=dict(visible=False), yaxis=dict(visible=False))
            st.html('<p class="one">Blue = conditions, green = body processes they share. Bigger = more likely; thicker '
                    'arrow = more likely both ends are present. Arrow directions come from clinical knowledge.</p>')
            st.plotly_chart(graph, use_container_width=True, config=PLOT_CONFIG)
            explained = list(joint_risk.explained_by.items())[:6]
            if explained:
                sub("Which condition explains each finding",
                    "A finding counts once. When one condition explains it, it stops pushing the others (explaining away).")
                st.html("".join(f'<div class="treat">{esc(f.replace("_", " "))}: '
                                + ", ".join(f"{esc(name(p))} {pct(s)}" for p, s in shares[:3]) + "</div>"
                                for f, shares in explained))

        with st.expander("Where every number comes from"):
            if lead:
                _, steps, _ = views.waterfall(lead)
                published = views.provenance_share(steps, frozenset({"sourced", "approximate"}))
                if published is not None:
                    st.html(f'<p class="one"><b>{esc(name(lead.slug))}</b>: {published:.0%} of the evidence weight rests '
                            'on published sensitivity and specificity; the rest is a flagged clinical estimate.</p>')
                st.dataframe(views.step_sources(lead, steps), use_container_width=True, hide_index=True)
            st.html(f'<p class="fine">Prior: {esc(report.differential.prior_source)}. Tiers: sourced = read in the '
                    'PubMed abstract; approximate = published value via a secondary summary; estimated = clinical '
                    'judgment awaiting review.</p>')

# ------------------------------------------------------------------------------------------------- validation
with tab_val:
    st.html('<div class="answer" style="margin-top:10px">Tested on real patient notes it had never seen</div>'
            '<div class="answer-sub">Two held-out sets, frozen before testing: 336 MIMIC-IV discharge notes (DiReCT) '
            'and 312 published diagnostic cases (SDBench). Each compares the old closed-world engine with the '
            'current open-world one on the same cases.</div>')
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpis = (
        (k1, "Right more often", "<s>60.5%</s>72.6%",
         "Top-1 accuracy on 124 real notes with a diagnosis it covers. Paired test p = 0.004.",
         "DiReCT test, in-scope notes. 95% CI 64–80%. On SDBench: 32% → 48% (65 cases, p = 0.08)."),
        (k2, "Honest probabilities", "<s>0.094</s>0.007",
         "Calibration error: when it says 70%, it is right about 70% of the time.",
         "All-class expected calibration error on DiReCT test; SDBench 0.128 → 0.010. Lower is better."),
        (k3, "Knows its limits", "<s>21.7%</s>8.0%",
         "Confident wrong answers on the 212 notes whose diagnosis it does not cover.",
         "Out-of-scope notes where the engine put ≥ 50% on a wrong named diagnosis. DiReCT test, 95% CI 5–13%."),
        (k4, "Frugal", "$651",
         "Per case to reach 40% accuracy, vs ≥ $3,296 for the recorded workup's 43%.",
         "SDBench sequential testing, 65 in-scope cases, value-of-information policy. Cost-blind testing needed "
         "$1,293 for the same 40%."),
    )
    for col, q, big, line, more in kpis:
        with col:
            st.html(f'<div class="kpi"><div class="q">{esc(q)}{tip(more)}</div><div class="big">{big}</div>'
                    f'<p class="one">{esc(line)}</p></div>')

    st.html('<div style="height:14px"></div>')
    cal_col, cost_col = st.columns(2, gap="large")
    with cal_col:
        sub("When it says X%, is it right X% of the time?",
            "Each dot groups predictions of similar confidence. On the dashed line = perfectly honest.",
            "All-class reliability on DiReCT test. Bins with fewer than 30 predictions are hidden. Vertical bars = 95% "
            "Wilson intervals.")
        bins = json.loads(VALIDATION_BINS.read_text(encoding="utf-8"))["sets"]
        which = st.segmented_control("Held-out set", ["DiReCT (MIMIC-IV notes)", "SDBench (published cases)"],
                                     default="DiReCT (MIMIC-IV notes)", label_visibility="collapsed")
        prefix = "sdbench" if which and which.startswith("SDBench") else "direct"
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=INK3, dash="dash", width=1.5),
                        hoverinfo="skip", showlegend=False)
        for world, color, label in (("closed", SLOTS[1], "Before: closed world"), ("open", SLOTS[0], "Now: open world")):
            data = bins[f"{prefix}_{world}"]["bins"]
            fig.add_scatter(x=[b["mean_predicted"] for b in data], y=[b["observed"] for b in data], name=label,
                            mode="lines+markers", line=dict(color=color, width=2.5),
                            marker=dict(size=10, line=dict(width=2, color=SURFACE)),
                            error_y=dict(type="data", symmetric=False, thickness=1.2, width=4, color=color,
                                         array=[b["ci_high"] - b["observed"] for b in data],
                                         arrayminus=[b["observed"] - b["ci_low"] for b in data]),
                            customdata=[b["n"] for b in data],
                            hovertemplate="Said %{x:.0%}, right %{y:.0%} of the time<br>%{customdata} predictions"
                                          f"<extra>{label}</extra>")
        chart_layout(fig, 400, legend=dict(orientation="h", y=1.08, x=0),
                     xaxis=dict(title="What the engine said", tickformat=".0%", range=[0, 1], gridcolor=LINE),
                     yaxis=dict(title="How often it was right", tickformat=".0%", range=[0, 1], gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
    with cost_col:
        sub("Accuracy for the money", "Sequential testing on SDBench: how much each ordering strategy spends to "
            "reach its accuracy. Up and to the left is better.",
            "65 in-scope cases; 95% CIs are wide (about ±12 points). The recorded workup reveals every recorded "
            "result: an information ceiling, and its cost is a lower bound.")
        policies = [("Opening vignette only", 300, 0.138), ("History & exam", 600, 0.308),
                    ("PRIORI-X (value of information)", 651, 0.400), ("Most testing (no cost penalty)", 1196, 0.400),
                    ("Cost-blind information gain, 1 test", 1293, 0.400), ("Cheapest test first, 4 tests", 1864, 0.308),
                    ("Recorded workup (all results)", 3296, 0.431), ("Cheapest test first, 8 tests", 3210, 0.354),
                    ("Cost-blind information gain, 8 tests", 5198, 0.446), ("Random order, 8 tests", 5401, 0.355)]
        fig = go.Figure()
        for label, cost, acc in policies:
            ours = label.startswith("PRIORI-X")
            fig.add_scatter(x=[cost], y=[acc], mode="markers+text", text=[label if ours or "Recorded" in label else ""],
                            textposition="top right" if ours else "top center",
                            textfont=dict(size=13, color=INK if ours else INK2),
                            marker=dict(size=16 if ours else 11, color=SLOTS[0] if ours else REST,
                                        line=dict(width=2, color=SURFACE)),
                            hovertemplate=f"<b>{label}</b><br>%{{y:.0%}} accuracy at ${cost:,}" +
                                          (" (lower bound)" if "Recorded" in label else "") + "<extra></extra>",
                            showlegend=False)
        chart_layout(fig, 400, xaxis=dict(title="Mean cost per case", type="log", gridcolor=LINE,
                                          tickvals=[300, 600, 1000, 2000, 4000, 6000],
                                          ticktext=["$300", "$600", "$1,000", "$2,000", "$4,000", "$6,000"]),
                     yaxis=dict(title="Accuracy (top-1, in scope)", tickformat=".0%", range=[0, 0.55], gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

    with st.expander("What these results do and don't show"):
        st.html('<ul class="one" style="font-size:14.5px;line-height:1.6">'
                '<li>Both held-out sets were frozen before testing and have now been used twice (Nov 24 and Dec 2); '
                'no engine change was made after the freeze.</li>'
                '<li>Remaining overconfidence: on SDBench, predictions in the 70–90% range were right 57% of the '
                'time (n = 49).</li>'
                '<li>Top-3 accuracy did not change (DiReCT 96% → 95%); the gain is in the top answer and in honest '
                'probabilities.</li>'
                '<li>Not a head-to-head with LLM systems: published references (GPT-5 77% at ~$4,240; MAI-DxO 80% '
                'at ~$4,980) cover all diagnoses with an LLM gatekeeper and judge.</li>'
                '<li>Patient notes were processed locally under the PhysioNet data use agreement; only aggregate '
                'results leave the machine.</li></ul>')

# ------------------------------------------------------------------------------------------------- learning
with tab_learn:
    st.html('<div class="answer" style="margin-top:10px">It teaches itself to read, and refuses to learn the wrong '
            'thing</div><div class="answer-sub">Only the note reader learns. The probabilities, likelihood ratios '
            'and test logic never train. A new phrase ships only if it passes three gates in a row.</div>')
    st.html('<div class="funnel">'
            '<div><b>80</b><span>phrases proposed from 45 synthetic notes</span></div>'
            '<div><b>66</b><span>pass the rules and the precision screen</span></div>'
            '<div><b>57% → 92%</b><span>finding recall on 25 unseen synthetic notes, 0 false findings</span></div>'
            '<div><b>59</b><span>kept after checking against real notes (4 groups rejected)</span></div>'
            '</div>')
    st.html('<p class="one">Why the reader: on real development notes, the cases the engine gets wrong had half the '
            'supporting evidence extracted (1.35 vs 2.69 findings). Real notes are checked locally and only pass/fail '
            'rates leave the machine; no language model ever sees them.</p>')
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        sub("What the self-taught phrases change on the note you're reading",
            "Same note, read with and without the learned phrases.")
        note_now = state.get("note_text", "")
        if note_now.strip():
            on, off = extract_states(note_now, learned_all), extract_states(note_now, [])
            gained = [k for k, v in on.items() if v and off.get(k) is not True]
            if gained:
                labels = lexicon.finding_labels()
                lowered = note_now.lower()
                rows = []
                for key in gained:
                    phrase = next((e.phrase for e in learned_all if e.key == key and lexicon.signal_state(lowered, e.phrase)), "")
                    rows.append(f'<div class="treat"><span class="dot" style="background:#1baf7a"></span>'
                                f'"{esc(phrase)}" → {esc(labels.get(key, key))}</div>')
                with lexicon.using([]):
                    baseline = _analyze(orchestrator(), state["source"], note_now, {}, [])
                with lexicon.using(learned_all):
                    current = _analyze(orchestrator(), state["source"], note_now, {}, [])
                b_post, c_post = views.posterior_map(baseline), views.posterior_map(current)
                b_top = max((kv for kv in b_post.items() if kv[0] != OTHER), key=lambda kv: kv[1], default=None)
                c_top = max((kv for kv in c_post.items() if kv[0] != OTHER), key=lambda kv: kv[1], default=None)
                st.html("".join(rows))
                if b_top and c_top:
                    st.html(f'<p class="one" style="margin-top:10px">Without them: leading {esc(name(b_top[0]))} '
                            f'{pct(b_top[1])}, {pct(b_post.get(OTHER, 0))} "not on its list". With them: '
                            f'{esc(name(c_top[0]))} {pct(c_top[1])}.</p>')
            else:
                st.write("No learned phrase changes how this note is read.")
        else:
            st.write("Enter a note on the first tab.")
    with right:
        sub("Every version the ratchet tried", "Each row is one learning round and the gate's decision.",
            "Real-note columns: DiReCT development split only (local, aggregates). The frozen held-out sets were "
            "not used for learning.")
        history = []
        for row in registry["versions"]:
            gate = row.get("gate") or {}
            hold = gate.get("synthetic_holdout") or {}
            real = gate.get("real") or {}
            b, c = real.get("all_dev_base") or {}, real.get("all_dev_candidate") or {}
            source = {"offline": "Span learner", "lightning": "LLM prompt optimizer (retired)"}.get(row["source"],
                                                                                                    row["source"])
            history.append({
                "Version": row["version"], "Proposer": source if row["version"] != "lex-v0" else "Starting point",
                "Decision": {"active": "In use", "archived": "Superseded", "rejected": "Rejected",
                             "candidate": "Staged"}.get(row["status"], row["status"]),
                "Phrases": len(row["entries"]),
                "Synthetic recall": (f"{hold['base']['recall']:.0%} → {hold['candidate']['recall']:.0%}" if hold else ""),
                "Real notes top-1": (f"{b['top1']:.1%} → {c['top1']:.1%}" if b.get("top1") is not None else ""),
                "Real notes log loss": (f"{b['logloss']:.3f} → {c['logloss']:.3f}" if b.get("logloss") is not None else ""),
            })
        st.dataframe(history, use_container_width=True, hide_index=True)
        active_row = next(v for v in registry["versions"] if v["version"] == learned_version)
        real = (active_row.get("gate") or {}).get("real") or {}
        if real.get("all_dev_base"):
            b, c = real["all_dev_base"], real["all_dev_candidate"]
            dropped = ", ".join(k.replace("_", " ") for k in real.get("groups_dropped_on_A", [])) or "none"
            st.html(f'<p class="one">{learned_version} on real development notes ({b["n_in_scope"]} in scope, '
                    f'{b["n_out_of_scope"]} out): top-1 {b["top1"]:.1%} → {c["top1"]:.1%}, log loss '
                    f'{b["logloss"]:.3f} → {c["logloss"]:.3f}, confident out-of-list errors '
                    f'{b["oos_silent_confident"]:.1%} → {c["oos_silent_confident"]:.1%}. Groups the real notes '
                    f'rejected: {esc(dropped)}. Honest summary: safe, and a big help on shorthand, but no accuracy '
                    'gain on these notes yet.</p>')
