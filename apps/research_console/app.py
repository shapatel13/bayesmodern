from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[2] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from utils.bootstrap import prefer_local_package

prefer_local_package("datasets", SRC_PATH / "datasets")

import pandas as pd
import streamlit as st

from agent.lightning_adapter import detect_lightning_runtime
from agent.lightning_train import train_curriculum_prompt
from agent.offline_rollout import run_curriculum_offline_experiment, run_dataset_offline_experiment
from agent.orchestrator import PRIORIXOrchestrator
from agent.prompt_registry import get_active_prompt_record
from agent.policy_optimizer import optimize_curriculum_policy, optimize_dataset_policy
from core.policy import list_reasoning_policies
from datasets.catalog import get_dataset_spec, list_dataset_specs
from datasets.curricula import get_lightning_curriculum, list_lightning_curricula
from datasets.reviewed_case_store import (
    REVIEWED_CASE_TAGS,
    append_reviewed_case,
    build_reviewed_case_row,
    load_reviewed_cases,
    resolve_reviewed_cases_destination,
    summarize_reviewed_cases,
    update_reviewed_case_status,
)
from eval.experiment_registry import compare_experiment_summaries, list_experiment_summaries
from eval.presets import get_research_preset, list_research_presets
from llm.openai_case_review import AIReviewerFeedback, review_case_with_openai
from security.secrets import validate_live_llm_config
from ui.charts.probabilities import calibration_figure, differential_figure
from ui.components.report_cards import headline_cards
from ui.viewmodels.cockpit import (
    action_rows,
    action_tradeoff_rows,
    build_clinician_brief,
    build_cost_consciousness_summary,
    build_differential_display,
    differential_rows,
    grouped_action_rows,
    grouped_next_test_rows,
    mechanism_rows,
    next_test_rows,
    plain_calibration_label,
    provenance_rows,
    reassessment_rows,
    summarize_action_plan,
    summarize_next_steps,
    technical_next_test_rows,
)
from ui.viewmodels.research_lab import (
    benchmark_summary_cards,
    build_default_improvement_actions,
    build_training_readiness_rows,
    comparison_rows,
    curriculum_rows,
    dataset_catalog_rows,
    experiment_rows,
    format_ui_error,
    preset_rows,
)
from utils.config import get_settings


EXPERIMENTS_ROOT = Path("artifacts/evals/experiments")
GUIDED_DEMO_CASES: dict[str, str] = {
    "Pulmonary Embolism": (
        "52-year-old with pleuritic chest pain, tachycardia, and hypoxemia after recent immobility. "
        "No fever. Concern for pulmonary embolism versus pneumonia."
    ),
    "Heart Failure": "68-year-old with orthopnea, crackles, bilateral leg edema, and worsening dyspnea over several days.",
    "Medication Safety": "Patient on warfarin with melena and symptomatic anemia after recent dose escalation.",
    "ED Triage": "Crushing chest pain with diaphoresis, hypotension, and concern for immediate resuscitation.",
    "Rare Disease": "Young adult with renal dysfunction, neuropathic pain, and angiokeratoma-like skin lesions.",
}


def _store_rollout_result(experiment_summary, traces, report) -> None:
    st.session_state["lab_experiment_summary"] = experiment_summary.model_dump()
    st.session_state["lab_experiment_report"] = report
    st.session_state["lab_trace_count"] = len(traces)
    st.session_state.pop("lab_error", None)


def _normalize_slugish(value: str | None) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def _merge_review_tags(*groups: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for raw_tag in group:
            tag = str(raw_tag or "").strip().lower()
            if not tag or tag in seen:
                continue
            seen.add(tag)
            merged.append(tag)
    return merged


def _format_tag_counts(tag_counts: dict[str, int], *, limit: int = 5) -> str:
    if not tag_counts:
        return "No review tags yet."
    top_items = list(tag_counts.items())[:limit]
    return ", ".join(f"`{tag}` ({count})" for tag, count in top_items)


def _set_ui_error(state_key: str, action: str, exc: Exception) -> None:
    st.session_state[state_key] = format_ui_error(action, exc)


def _run_preset_rollout(preset_key: str, settings) -> None:
    preset = get_research_preset(preset_key)
    experiment_summary, traces, report = run_dataset_offline_experiment(
        preset.dataset_key,
        EXPERIMENTS_ROOT,
        subset=preset.subset,
        train_limit=preset.train_limit,
        validation_limit=preset.validation_limit,
        settings=settings,
        prompt_version=preset.prompt_version,
        policy_version=preset.policy_version,
    )
    _store_rollout_result(experiment_summary, traces, report)


def main() -> None:
    settings = get_settings()
    secret_status = validate_live_llm_config(settings)
    lightning_runtime = detect_lightning_runtime(settings)
    policy_options = list_reasoning_policies()
    orchestrator = PRIORIXOrchestrator(settings)
    dataset_specs = list_dataset_specs()
    lightning_curricula = list_lightning_curricula()
    active_prompt = get_active_prompt_record()
    reviewed_cases_destination = resolve_reviewed_cases_destination(settings)
    reviewed_cases_summary = summarize_reviewed_cases(settings)
    reviewed_recent_rows = load_reviewed_cases(settings, limit=5)
    reviewed_manage_rows = load_reviewed_cases(settings, limit=50)
    research_presets = list_research_presets()
    experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
    api_base_url = os.environ.get("PRIORI_API_BASE_URL")
    startup_command = "python run_priori_x.py"

    st.set_page_config(page_title="PRIORI-X Research Console", page_icon="PX", layout="wide")
    st.markdown(
        """
        <style>
            :root {
                --pri-slate: #0f172a;
                --pri-panel: #f8fafc;
                --pri-accent: #0b7285;
                --pri-amber: #f08c00;
                --pri-green: #2f9e44;
            }
            .pri-shell {
                padding: 1.25rem 1.5rem;
                border-radius: 24px;
                background:
                    radial-gradient(circle at top right, rgba(11,114,133,0.14), transparent 28%),
                    linear-gradient(145deg, #f8fbfd 0%, #eef5f8 100%);
                border: 1px solid rgba(15, 23, 42, 0.08);
                box-shadow: 0 18px 48px rgba(15, 23, 42, 0.08);
                margin-bottom: 1rem;
            }
            .pri-kpi {
                padding: 0.9rem 1rem;
                border-radius: 18px;
                background: white;
                border: 1px solid rgba(15, 23, 42, 0.08);
                min-height: 110px;
            }
            .pri-kpi-label {
                color: #475569;
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }
            .pri-kpi-value {
                color: var(--pri-slate);
                font-size: 1.2rem;
                font-weight: 700;
                margin-top: 0.3rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="pri-shell">', unsafe_allow_html=True)
    st.title("PRIORI-X")
    st.caption("Academic decision-science lab plus premium clinical cockpit for offline physician-facing research.")

    st.warning(
        "Research only. PRIORI-X is not a clinical autopilot and must not be used for autonomous "
        "patient care decisions."
    )
    with st.expander("Quick Handbook", expanded=False):
        st.markdown(
            "\n".join(
                [
                    "**Start here if the app feels overwhelming.**",
                    "",
                    "1. Paste a case into `Case Intake`.",
                    "2. Leave `Case Policy` on `v1-deterministic`.",
                    "3. Click `Analyze Case`.",
                    "4. Read results in this order: `Diagnostic Cockpit` -> `Mechanism Layer` -> `Next Best Test` -> `Decision Support` -> `Safety & Provenance` -> `Calibration Lab`.",
                    "5. Ignore most of `Research Lab` until you want benchmarking or prompt improvement.",
                    "",
                    "**Use each section like this:**",
                    "",
                    "- `Diagnostic Cockpit`: understand the ranked differential and uncertainty.",
                    "- `Mechanism Layer`: inspect overlapping physiology and mixed-state reasoning.",
                    "- `Next Best Test`: choose the most discriminative, stewardship-aware, and mechanistically clarifying next step.",
                    "- `Decision Support`: review immediate supportive actions, escalation options, and reassessment changes.",
                    "- `Safety & Provenance`: check urgency, contradictions, provenance, medications, and ADE signals.",
                    "- `Calibration Lab`: compare confidence versus fragility, mainly for evaluation.",
                    "- `Audit Trail`: inspect the full structured output and save examples for later review.",
                    "",
                    "**When to optimize prompts:**",
                    "",
                    "- after running benchmark datasets",
                    "- after collecting reviewed misses",
                    "- not after a single raw case",
                    "",
                    "**Best default improvement path:**",
                    "",
                    "- use the `continuous_improvement_feedback_lab` curriculum",
                    "- add de-identified reviewed cases through `PRIORI_REVIEWED_CASES_PATH`",
                    "- run offline prompt improvement only after review",
                    "",
                    "**Full handbook:** `docs/HANDBOOK.md`",
                ]
            )
        )

    sample_case = GUIDED_DEMO_CASES["Pulmonary Embolism"]
    with st.sidebar:
        st.header("Research Mode")
        sidebar_lines = [
            f"- Safety mode: `{settings.safety_mode}`",
            f"- Live external LLMs: `{settings.allow_live_llm}`",
            f"- Provider: `{settings.default_model_provider}`",
            f"- OpenAI parser: `{settings.openai_parser_model}`",
            f"- OpenAI reasoner: `{settings.openai_reasoning_model}`",
            f"- GPT review model: `{settings.openai_case_review_model}`",
            f"- Provider ready: `{secret_status.provider_ready}`",
            f"- Microsoft Agent Lightning: `{lightning_runtime.mode}`",
            f"- Active prompt: `{active_prompt.version}`",
            f"- Trace redaction: `{settings.redact_traces}`",
            f"- Namespace: `{settings.experiment_namespace}`",
        ]
        if api_base_url:
            sidebar_lines.append(f"- API: `{api_base_url}`")
        st.markdown("\n".join(sidebar_lines))
        if lightning_runtime.mode == "export_only":
            st.info(lightning_runtime.reason)
        else:
            st.success(lightning_runtime.reason)
        selected_case_policy = st.selectbox(
            "Case Policy",
            [policy.version for policy in policy_options],
            index=0,
            help="Switch the deterministic reasoning policy used for live case analysis.",
        )
        selected_demo_case = st.selectbox("Starter Case Template", list(GUIDED_DEMO_CASES.keys()), key="guided_demo_case")
        if st.button("Load Starter Case"):
            st.session_state["case_text"] = GUIDED_DEMO_CASES[selected_demo_case]
        st.caption("Every output remains inspectable, versionable, and explicitly research-only.")

    st.session_state.setdefault("case_text", sample_case)
    case_text = st.text_area("Case Intake", value=st.session_state["case_text"], height=180)
    run = st.button("Analyze Case", type="primary", use_container_width=True)

    if run:
        try:
            report = orchestrator.analyze_text_case("console-case", case_text, policy_version=selected_case_policy)
            st.session_state["report_json"] = report.model_dump()
            st.session_state.pop("ai_review_json", None)
            st.session_state.pop("ai_review_error", None)
            st.session_state.pop("analysis_error", None)
            st.session_state.pop("reassessment_report_json", None)
            st.session_state.pop("reassessment_error", None)
        except Exception as exc:
            _set_ui_error("analysis_error", "Case analysis", exc)

    if "analysis_error" in st.session_state:
        analysis_error = st.session_state["analysis_error"]
        st.error(analysis_error["summary"])
        with st.expander("Technical details", expanded=False):
            st.code(analysis_error["detail"])

    report_json = st.session_state.get("report_json")
    if report_json:
        from llm.structured_output import ResearchReport

        report = ResearchReport.model_validate(report_json)
        reassessment_report_json = st.session_state.get("reassessment_report_json")
        reassessment_report = ResearchReport.model_validate(reassessment_report_json) if reassessment_report_json else None
        differential_display = build_differential_display(
            report,
            named_limit=settings.differential_named_display_limit,
            low_support_threshold=settings.differential_low_support_threshold,
        )
        if report.decision_quality.needs_clinician_review:
            st.warning(
                "Clinician review recommended: "
                + " ".join(report.decision_quality.reasons[:3])
            )
        suggested_top = report.differential.ranked[0].slug if report.differential.ranked else ""
        suggested_tests = [recommendation.slug for recommendation in report.next_best_tests[:5]]
        default_tests = suggested_tests[:2]
        suggested_mechanisms = [estimate.slug for estimate in report.mechanism_states.ranked[:5]]
        default_mechanisms = suggested_mechanisms[: min(2, len(suggested_mechanisms))]
        kpis = headline_cards(report)
        columns = st.columns(len(kpis))
        for column, (label, value) in zip(columns, kpis, strict=True):
            column.markdown(
                f'<div class="pri-kpi"><div class="pri-kpi-label">{label}</div><div class="pri-kpi-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

        advanced_view = st.toggle(
            "Show advanced Bayesian details",
            value=False,
            help="Keep this off for the simplest read. Turn it on to see intervals, calibration labels, and technical scoring tables.",
        )
        brief = build_clinician_brief(report)
        brief_cols = st.columns(3)
        brief_sections = [
            ("What I Think", brief["what_i_think"]),
            ("What I'm Worried About", brief["what_im_worried_about"]),
            ("What To Do Now", brief["what_to_do_now"]),
        ]
        for column, (title, section) in zip(brief_cols, brief_sections, strict=True):
            with column:
                st.markdown(f"**{title}**")
                st.markdown(f"**{section['headline']}**")
                st.caption(str(section["summary"]))
                for bullet in section["bullets"]:
                    st.markdown(f"- {bullet}")

        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
            ["Diagnostic Cockpit", "Mechanism Layer", "Next Best Test", "Decision Support", "Safety & Provenance", "Calibration Lab", "Audit Trail"]
        )
        with tab1:
            left, right = st.columns([1.2, 1])
            left.caption("Read top to bottom: more likely to less likely.")
            left.plotly_chart(
                differential_figure(report, entries=differential_display["named_entries"]),
                use_container_width=True,
            )
            right.dataframe(pd.DataFrame(differential_display["display_rows"]), use_container_width=True, hide_index=True)
            if advanced_view:
                with right.expander("Advanced Differential Details", expanded=False):
                    right.dataframe(
                        pd.DataFrame(differential_rows(report)),
                        use_container_width=True,
                        hide_index=True,
                    )
            if differential_display["hidden_count"]:
                right.caption(
                    f"{differential_display['hidden_count']} low-support diagnosis"
                    f"{'es' if differential_display['hidden_count'] != 1 else ''} "
                    f"collapsed by default (combined posterior {differential_display['hidden_mass']})."
                )
                tail_expander = right.expander("Show Low-Support Tail", expanded=False)
                tail_expander.dataframe(
                    pd.DataFrame(differential_display["hidden_rows"]),
                    use_container_width=True,
                    hide_index=True,
                )
            if report.graph_reasoning_notes:
                with right.expander("Why These Diagnoses Fit", expanded=True):
                    for note in report.graph_reasoning_notes[:4]:
                        right.markdown(f"- {note}")
        with tab2:
            st.markdown(f"**Mechanism Summary:** {report.mechanism_states.summary}")
            mechanism_left, mechanism_right = st.columns([1.1, 1])
            mechanism_left.dataframe(
                pd.DataFrame(mechanism_rows(report)),
                use_container_width=True,
                hide_index=True,
            )
            mechanism_right.markdown("**What this means**")
            mechanism_right.caption(
                "This is the physiology layer. It can keep overlapping processes active at the same time instead of forcing a single diagnosis."
            )
            mechanism_right.markdown(f"- Active states: {', '.join(report.mechanism_states.active_states) or 'None clearly active'}")
            mechanism_right.markdown(f"- Mixed physiology: {'Yes' if report.mechanism_states.mixed_physiology else 'No'}")
            if report.mechanism_explanation.bullets:
                mechanism_right.markdown("**Why these mechanisms fit**")
                mechanism_right.caption(report.mechanism_explanation.summary)
                for bullet in report.mechanism_explanation.bullets:
                    mechanism_right.markdown(f"- {bullet}")
            if advanced_view:
                with mechanism_right.expander("Advanced Mechanism Details", expanded=False):
                    mechanism_right.json(
                        {
                            "active_states": report.mechanism_states.active_states,
                            "mixed_physiology": report.mechanism_states.mixed_physiology,
                            "model_note": report.mechanism_states.model_note,
                            "mechanism_explanation": report.mechanism_explanation.model_dump(),
                        }
                    )
        with tab3:
            next_step_summary = summarize_next_steps(report)
            cost_summary = build_cost_consciousness_summary(report)
            status_col, detail_col = st.columns([0.9, 2.1])
            status_col.metric("Action Now", str(next_step_summary["status"]))
            detail_col.info(str(next_step_summary["message"]))
            st.caption(
                "This section favors tests that materially change the decision while keeping cost, risk, and downstream cascade in view."
            )
            st.markdown("**Cost-Conscious Strategy**")
            st.caption(str(cost_summary["headline"]))
            for bullet in cost_summary["bullets"]:
                st.markdown(f"- {bullet}")
            grouped_tests = grouped_next_test_rows(report)
            for section_name in ("Do now", "Can wait", "Not helpful now"):
                st.markdown(f"**{section_name}**")
                rows = grouped_tests[section_name]
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("None in this group.")
            if grouped_tests["Already done"]:
                with st.expander("Already Done", expanded=False):
                    st.dataframe(pd.DataFrame(grouped_tests["Already done"]), use_container_width=True, hide_index=True)
            if advanced_view:
                with st.expander("Advanced Test Details", expanded=False):
                    st.dataframe(pd.DataFrame(next_test_rows(report)), use_container_width=True, hide_index=True)
                    st.dataframe(pd.DataFrame(technical_next_test_rows(report)), use_container_width=True, hide_index=True)
                    for recommendation in report.next_best_tests[:5]:
                        label = {
                            "worth_it_now": "Do now",
                            "defer": "Can wait",
                            "unnecessary": "Usually not helpful now",
                            "already_answered": "Already done",
                        }.get(recommendation.disposition, recommendation.disposition.replace("_", " "))
                        st.info(f"{label}: {recommendation.name}. {recommendation.rationale}")
        with tab4:
            action_summary = summarize_action_plan(report)
            st.markdown("**Best Next Actions**")
            decision_status_col, decision_detail_col = st.columns([0.9, 2.1])
            decision_status_col.metric("Action Now", str(action_summary["status"]))
            decision_detail_col.info(f"{action_summary['headline']}: {action_summary['message']}")
            st.caption(
                "This layer is structured decision support. It keeps diagnostic next tests, supportive moves, and escalation steps separate."
            )
            grouped_actions = grouped_action_rows(report)
            for section_name in (
                "Do now",
                "Reasonable next step",
                "Consider if condition worsens",
                "Low value right now",
                "Potentially harmful in this physiology",
            ):
                st.markdown(f"**{section_name}**")
                rows = grouped_actions[section_name]
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("None in this group.")
            if report.action_tradeoffs:
                with st.expander("Action Tradeoffs", expanded=True):
                    st.dataframe(pd.DataFrame(action_tradeoff_rows(report)), use_container_width=True, hide_index=True)
            with st.expander("Add Reassessment Update (optional)", expanded=False):
                st.caption(
                    "Paste what changed after initial tests or interventions. PRIORI-X will compare T0 to T1 and show what shifted."
                )
                reassessment_text = st.text_area(
                    "Reassessment Update",
                    value=st.session_state.get("reassessment_case_text", ""),
                    height=120,
                    key="reassessment_case_text",
                    help="Examples: after BiPAP work of breathing improved; after fluids crackles worsened; repeat echo showed RV strain; repeat creatinine rose.",
                )
                if st.button("Compare After Reassessment", use_container_width=True):
                    try:
                        reassessed_report = orchestrator.reassess_text_case(
                            "console-case",
                            case_text,
                            reassessment_text,
                            baseline_report=report,
                            policy_version=selected_case_policy,
                        )
                        st.session_state["reassessment_report_json"] = reassessed_report.model_dump()
                        st.session_state.pop("reassessment_error", None)
                        st.rerun()
                    except Exception as exc:
                        _set_ui_error("reassessment_error", "Reassessment comparison", exc)
                if "reassessment_error" in st.session_state:
                    reassessment_error = st.session_state["reassessment_error"]
                    st.error(reassessment_error["summary"])
                    with st.expander("Technical details", expanded=False):
                        st.code(reassessment_error["detail"])
            if reassessment_report is not None and reassessment_report.reassessment_delta.available:
                delta = reassessment_report.reassessment_delta
                st.markdown("**What Changed After Reassessment**")
                st.caption(delta.summary)
                for label, rows in reassessment_rows(reassessment_report).items():
                    if not rows:
                        continue
                    st.markdown(f"**{label}**")
                    for item in rows:
                        st.markdown(f"- {item}")
            if advanced_view:
                with st.expander("Advanced Action Details", expanded=False):
                    st.dataframe(pd.DataFrame(action_rows(report)), use_container_width=True, hide_index=True)
                    st.json([item.model_dump() for item in report.action_ranking])
        with tab5:
            runtime_col_1, runtime_col_2, runtime_col_3, runtime_col_4 = st.columns(4)
            runtime_col_1.metric("Triage", report.triage.urgency.title())
            runtime_col_2.metric("Threshold Action", report.threshold_decision.action.replace("_", " ").title())
            runtime_col_3.metric(
                "Reasoning Mode",
                "Hybrid Open-World" if report.reasoning_runtime.mode == "hybrid_open_world" else "Curated Bayesian",
            )
            runtime_col_4.metric(
                "Review Gate",
                "Needs Review" if report.decision_quality.needs_clinician_review else "Clear",
            )
            if report.reasoning_runtime.mode == "hybrid_open_world":
                st.info(report.reasoning_runtime.gate_reason)
            else:
                st.caption(report.reasoning_runtime.gate_reason)
            if report.decision_quality.reasons:
                st.warning("\n".join(report.decision_quality.reasons))
            with st.expander("Reasoning Trace", expanded=False):
                st.json(report.reasoning_runtime.model_dump())
            with st.expander("Decision Quality", expanded=False):
                st.json(report.decision_quality.model_dump())
            if report.reasoning_runtime.special_reasoning_notes:
                with st.expander("Evidence Balance Notes", expanded=True):
                    for note in report.reasoning_runtime.special_reasoning_notes:
                        st.markdown(f"- {note}")
            if report.reasoning_runtime.test_dependency_notes:
                with st.expander("Dependent Repeat Test Handling", expanded=True):
                    for note in report.reasoning_runtime.test_dependency_notes:
                        st.markdown(f"- {note}")
            if report.ontology_trace.highlighted_edges or report.ontology_trace.notes:
                with st.expander("Ontology Trace", expanded=False):
                    st.json(report.ontology_trace.model_dump())
            st.dataframe(pd.DataFrame(provenance_rows(report)), use_container_width=True, hide_index=True)
            if report.context.medications or report.context.adverse_events:
                st.json(
                    {
                        "medications": report.context.medications,
                        "adverse_events": report.context.adverse_events,
                        "completed_tests": report.context.completed_tests,
                    }
                )
            if report.contradictions:
                st.error("\n".join(report.contradictions))
            if report.provenance_warnings:
                st.warning("\n".join(report.provenance_warnings))
        with tab6:
            left, right = st.columns([1, 1])
            left.plotly_chart(calibration_figure(report), use_container_width=True)
            right.markdown("**Confidence Readout**")
            if report.differential.ranked:
                top_entry = report.differential.ranked[0]
                right.markdown(f"- Lead diagnosis: {top_entry.name}")
                right.markdown(f"- Confidence label: {plain_calibration_label(top_entry.calibration_state)}")
            right.markdown(
                f"- Top three diagnoses together account for about {round(report.differential.posterior_mass_top3 * 100):.0f}% of the visible probability mass."
            )
            if advanced_view:
                with right.expander("Advanced Calibration Details", expanded=False):
                    right.json(
                        {
                            "top_hypothesis": report.differential.ranked[0].name if report.differential.ranked else None,
                            "calibration_state": report.differential.ranked[0].calibration_state if report.differential.ranked else None,
                            "posterior_mass_top3": round(report.differential.posterior_mass_top3, 3),
                            "top_mechanism": report.mechanism_states.ranked[0].name if report.mechanism_states.ranked else None,
                        }
                    )
        with tab7:
            st.code(json.dumps(report.model_dump(), indent=2), language="json")

        with st.expander("Submit This Case To GPT-5.4 Review", expanded=False):
            st.caption(
                "This sends the case text plus the current PRIORI-X output to a stronger GPT-5.4 reviewer. "
                "Nothing enters the reviewed-case or Lightning loop until you explicitly approve it."
            )
            if not settings.allow_live_llm or not settings.openai_api_key:
                st.info(
                    "AI review needs `PRIORI_ALLOW_LIVE_LLM=true` and a valid `OPENAI_API_KEY`. "
                    "Your manual reviewed-case workflow still works without it."
                )
            else:
                if st.button("Submit Case To GPT-5.4 Review", key="submit_case_ai_review", use_container_width=True):
                    try:
                        with st.spinner(f"Submitting case to {settings.openai_case_review_model}..."):
                            ai_review = review_case_with_openai(case_text, report, settings)
                        st.session_state["ai_review_json"] = ai_review.model_dump()
                        st.session_state.pop("ai_review_error", None)
                    except Exception as exc:
                        _set_ui_error("ai_review_error", "AI review", exc)

                if "ai_review_error" in st.session_state:
                    ai_review_error = st.session_state["ai_review_error"]
                    st.error(ai_review_error["summary"])
                    with st.expander("Technical details", expanded=False):
                        st.code(ai_review_error["detail"])

                ai_review_json = st.session_state.get("ai_review_json")
                if ai_review_json:
                    ai_review = AIReviewerFeedback.model_validate(ai_review_json)
                    review_status_label = "Recommended for approval" if ai_review.review_status_recommendation == "approved" else "Recommended as draft"
                    if ai_review.reviewer_confidence >= 0.8:
                        st.success(f"{review_status_label}. Reviewer confidence: {ai_review.reviewer_confidence:.0%}")
                    else:
                        st.warning(f"{review_status_label}. Reviewer confidence: {ai_review.reviewer_confidence:.0%}")

                    review_summary_col, review_detail_col = st.columns([1.2, 1])
                    review_summary_col.markdown(f"**AI Review Summary:** {ai_review.summary}")
                    review_summary_col.markdown(
                        "\n".join(
                            [
                                f"- Reviewed diagnosis: `{ai_review.gold_diagnosis or 'not forced'}`",
                                f"- Reviewed triage: `{ai_review.gold_triage or 'unchanged / not specified'}`",
                                f"- Reviewed mechanisms: `{', '.join(ai_review.reviewed_mechanism_states) or 'none specified'}`",
                                f"- Acceptable tests: `{', '.join(ai_review.acceptable_tests) or 'none specified'}`",
                            ]
                        )
                    )
                    review_detail_col.json(
                        {
                            "review_tags": ai_review.review_tags,
                            "preferred_next_action": ai_review.preferred_next_action,
                            "review_status_recommendation": ai_review.review_status_recommendation,
                            "reviewed_contributing_processes": ai_review.reviewed_contributing_processes,
                            "mechanism_feedback_summary": ai_review.mechanism_feedback_summary,
                            "review_notes": ai_review.review_notes,
                        }
                    )

                    review_save_col_1, review_save_col_2 = st.columns(2)
                    if review_save_col_1.button(
                        "Approve GPT Review To Inbox",
                        key="approve_ai_review_to_inbox",
                        use_container_width=True,
                    ):
                        try:
                            row = build_reviewed_case_row(
                                note_text=case_text,
                                gold_diagnosis=ai_review.gold_diagnosis,
                                acceptable_tests=ai_review.acceptable_tests,
                                gold_triage=ai_review.gold_triage or report.triage.urgency,
                                review_status="approved",
                                reviewer_id=f"ai_review:{settings.openai_case_review_model}",
                                review_notes=ai_review.review_notes,
                                suggested_top_diagnosis=suggested_top or None,
                                suggested_next_tests=suggested_tests,
                                reviewed_mechanism_states=ai_review.reviewed_mechanism_states,
                                reviewed_contributing_processes=ai_review.reviewed_contributing_processes,
                                mechanism_feedback_summary=ai_review.mechanism_feedback_summary,
                                preferred_next_action=ai_review.preferred_next_action,
                                suggested_mechanism_states=suggested_mechanisms,
                                suggested_mechanism_summary=report.mechanism_states.summary,
                                policy_version=selected_case_policy,
                                prompt_version=active_prompt.version,
                                tags=ai_review.review_tags,
                            )
                            destination = append_reviewed_case(row, settings)
                            st.success(
                                f"Saved GPT-reviewed case `{row['id']}` to {destination}. "
                                "It is now available for approved offline improvement runs."
                            )
                        except Exception as exc:
                            save_error = format_ui_error("Saving approved GPT review", exc)
                            st.error(save_error["summary"])
                            with st.expander("Technical details", expanded=False):
                                st.code(save_error["detail"])
                    if review_save_col_2.button(
                        "Save GPT Review As Draft",
                        key="save_ai_review_as_draft",
                        use_container_width=True,
                    ):
                        try:
                            row = build_reviewed_case_row(
                                note_text=case_text,
                                gold_diagnosis=ai_review.gold_diagnosis,
                                acceptable_tests=ai_review.acceptable_tests,
                                gold_triage=ai_review.gold_triage or report.triage.urgency,
                                review_status="draft",
                                reviewer_id=f"ai_review:{settings.openai_case_review_model}",
                                review_notes=ai_review.review_notes,
                                suggested_top_diagnosis=suggested_top or None,
                                suggested_next_tests=suggested_tests,
                                reviewed_mechanism_states=ai_review.reviewed_mechanism_states,
                                reviewed_contributing_processes=ai_review.reviewed_contributing_processes,
                                mechanism_feedback_summary=ai_review.mechanism_feedback_summary,
                                preferred_next_action=ai_review.preferred_next_action,
                                suggested_mechanism_states=suggested_mechanisms,
                                suggested_mechanism_summary=report.mechanism_states.summary,
                                policy_version=selected_case_policy,
                                prompt_version=active_prompt.version,
                                tags=ai_review.review_tags,
                            )
                            destination = append_reviewed_case(row, settings)
                            st.success(
                                f"Saved GPT-reviewed case `{row['id']}` to {destination} as draft. "
                                "Draft rows stay out of the improvement loop until approved."
                            )
                        except Exception as exc:
                            save_error = format_ui_error("Saving GPT review as draft", exc)
                            st.error(save_error["summary"])
                            with st.expander("Technical details", expanded=False):
                                st.code(save_error["detail"])

        with st.expander("Save This Case To Reviewed Cases", expanded=False):
            st.caption(
                "Use this to turn a good or bad run into a reviewed case for offline Lightning improvement. "
                f"Saved rows go to `{reviewed_cases_destination}` and will be picked up by the reviewed-cases curriculum."
            )
            with st.form("reviewed_case_capture_form", clear_on_submit=False):
                reviewed_diagnosis = st.text_input(
                    "Reviewed Diagnosis",
                    value=suggested_top,
                    help="Enter your reviewed gold diagnosis. Edit the suggestion if the model was wrong.",
                )
                reviewed_tests = st.multiselect(
                    "Acceptable Tests",
                    options=suggested_tests,
                    default=default_tests,
                    help="Choose tests that would count as acceptable next steps for this case.",
                )
                reviewed_mechanisms = st.multiselect(
                    "Reviewed Mechanism States",
                    options=suggested_mechanisms,
                    default=default_mechanisms,
                    help="Capture the key physiologic/mechanistic states that should have been active for this case.",
                )
                reviewed_contributors_text = st.text_input(
                    "Important Contributing Processes",
                    value="",
                    help="Optional comma-separated contributors like active blood loss, drug effect, congestion, hypoperfusion, or toxicity.",
                )
                preferred_next_action = st.text_area(
                    "Preferred Next Action",
                    value="",
                    height=90,
                    help="Describe the best next test or immediate action if the current recommendation was not right.",
                )
                urgency_options = ["routine", "expedited", "urgent", "emergent"]
                urgency_index = urgency_options.index(report.triage.urgency) if report.triage.urgency in urgency_options else 2
                reviewed_triage = st.selectbox(
                    "Reviewed Triage",
                    urgency_options,
                    index=urgency_index,
                )
                review_status = st.selectbox(
                    "Review Status",
                    ["approved", "draft"],
                    index=0,
                    help="Use `approved` when you are comfortable using this case in offline improvement runs.",
                )
                review_tags = st.multiselect(
                    "Review Tags",
                    options=list(REVIEWED_CASE_TAGS),
                    default=[],
                    help=(
                        "Tag why you are saving this case so Lightning experiments and error analysis can target the "
                        "right failure mode."
                    ),
                )
                reviewer_id = st.text_input("Reviewer ID", value="local_reviewer")
                review_notes = st.text_area(
                    "Review Notes",
                    value=(
                        f"Captured from PRIORI-X. Model top diagnosis was `{suggested_top or 'unknown'}`; "
                        f"current top tests were {', '.join(suggested_tests[:3]) or 'none'}; "
                        f"mechanism summary was: {report.mechanism_states.summary}"
                        + (
                            f" Evidence-balance notes: {' '.join(report.reasoning_runtime.special_reasoning_notes[:3])}"
                            if report.reasoning_runtime.special_reasoning_notes
                            else ""
                        )
                        + (
                            f" Dependent-test notes: {' '.join(report.reasoning_runtime.test_dependency_notes[:2])}"
                            if report.reasoning_runtime.test_dependency_notes
                            else ""
                        )
                    ),
                    height=120,
                )
                save_reviewed_case = st.form_submit_button("Save To Reviewed Cases", use_container_width=True)

            if save_reviewed_case:
                try:
                    auto_tags: list[str] = []
                    if _normalize_slugish(reviewed_diagnosis) and _normalize_slugish(reviewed_diagnosis) != _normalize_slugish(
                        suggested_top
                    ):
                        auto_tags.append("wrong_top_diagnosis")
                    if _normalize_slugish(reviewed_triage) != _normalize_slugish(report.triage.urgency):
                        auto_tags.append("urgency_error")
                    if sorted(reviewed_mechanisms) != sorted(default_mechanisms):
                        auto_tags.append("bad_mechanism_inference")
                    contributor_processes = [
                        item.strip() for item in reviewed_contributors_text.split(",") if item.strip()
                    ]
                    final_review_tags = _merge_review_tags(review_tags, auto_tags)
                    row = build_reviewed_case_row(
                        note_text=case_text,
                        gold_diagnosis=reviewed_diagnosis,
                        acceptable_tests=reviewed_tests,
                        gold_triage=reviewed_triage,
                        review_status=review_status,
                        reviewer_id=reviewer_id,
                        review_notes=review_notes,
                        suggested_top_diagnosis=suggested_top or None,
                        suggested_next_tests=suggested_tests,
                        reviewed_mechanism_states=reviewed_mechanisms,
                        reviewed_contributing_processes=contributor_processes,
                        mechanism_feedback_summary=review_notes,
                        preferred_next_action=preferred_next_action,
                        suggested_mechanism_states=suggested_mechanisms,
                        suggested_mechanism_summary=report.mechanism_states.summary,
                        policy_version=selected_case_policy,
                        prompt_version=active_prompt.version,
                        tags=final_review_tags,
                    )
                    destination = append_reviewed_case(row, settings)
                    st.success(
                        f"Saved reviewed case `{row['id']}` to {destination}. "
                        "It can now feed the reviewed-cases and continuous-improvement curricula."
                    )
                    if final_review_tags:
                        st.caption(f"Saved tags: {', '.join(final_review_tags)}")
                except Exception as exc:
                    save_error = format_ui_error("Saving reviewed case", exc)
                    st.error(save_error["summary"])
                    with st.expander("Technical details", expanded=False):
                        st.code(save_error["detail"])

    st.divider()
    st.subheader("Improve the App")
    st.caption(
        "This default surface shows only workflows that can improve prompt or app behavior. "
        "Evaluation-only tools and expert experiments live under `Advanced Research`."
    )

    latest_experiment = experiment_summaries[0] if experiment_summaries else None
    reviewed_action, broad_action = build_default_improvement_actions(settings, lightning_runtime)
    training_ready = lightning_runtime.native_training_ready

    st.markdown("#### Reviewed Cases Inbox")
    inbox_col_1, inbox_col_2, inbox_col_3, inbox_col_4 = st.columns(4)
    inbox_col_1.metric("Reviewed Cases", reviewed_cases_summary["total_cases"])
    inbox_col_2.metric("Approved", reviewed_cases_summary["approved_cases"])
    inbox_col_3.metric("Draft", reviewed_cases_summary["draft_cases"])
    inbox_col_4.metric("Tagged", reviewed_cases_summary["tagged_cases"])
    st.caption(f"Local reviewed-case inbox: `{reviewed_cases_destination}`")
    st.caption("`approved` rows can improve the app. `draft` rows stay saved but out of training.")
    st.caption(f"Top review tags: {_format_tag_counts(reviewed_cases_summary['tag_counts'])}")
    if reviewed_recent_rows:
        inbox_table = pd.DataFrame(
            [
                {
                    "id": row.get("id"),
                    "diagnosis": row.get("gold_diagnosis"),
                    "triage": row.get("gold_triage"),
                    "status": row.get("review_status"),
                    "tags": ", ".join(row.get("tags") or []),
                    "captured_at": row.get("captured_at"),
                }
                for row in reviewed_recent_rows
            ]
        )
        st.dataframe(inbox_table, use_container_width=True, hide_index=True)
    else:
        st.info("No local reviewed cases saved yet. Save a case after a run, then approve it for improvement.")

    if reviewed_manage_rows:
        with st.expander("Manage Reviewed Cases", expanded=False):
            selected_inbox_case_id = st.selectbox(
                "Saved Case",
                [str(row.get("id")) for row in reviewed_manage_rows],
                format_func=lambda case_id: next(
                    (
                        f"{row.get('id')} | {row.get('review_status')} | {row.get('gold_triage') or 'no triage'} | "
                        f"{(row.get('gold_diagnosis') or row.get('mechanism_feedback_summary') or 'reviewed case')[:70]}"
                        for row in reviewed_manage_rows
                        if str(row.get("id")) == case_id
                    ),
                    case_id,
                ),
                key="reviewed_case_inbox_selector",
            )
            selected_inbox_case = next(
                (row for row in reviewed_manage_rows if str(row.get("id")) == selected_inbox_case_id),
                None,
            )
            if selected_inbox_case:
                inbox_manage_col_1, inbox_manage_col_2 = st.columns([1.2, 1])
                inbox_manage_col_1.json(
                    {
                        "id": selected_inbox_case.get("id"),
                        "review_status": selected_inbox_case.get("review_status"),
                        "tags": selected_inbox_case.get("tags") or [],
                        "reviewer_id": selected_inbox_case.get("reviewer_id"),
                        "captured_at": selected_inbox_case.get("captured_at"),
                        "preferred_next_action": selected_inbox_case.get("preferred_next_action"),
                    }
                )
                inbox_manage_col_2.markdown(
                    "\n".join(
                        [
                            f"**Triage:** `{selected_inbox_case.get('gold_triage') or 'unknown'}`",
                            f"**Diagnosis:** `{selected_inbox_case.get('gold_diagnosis') or 'not forced'}`",
                            f"**Mechanisms:** `{', '.join(selected_inbox_case.get('reviewed_mechanism_states') or []) or 'none listed'}`",
                        ]
                    )
                )
                inbox_action_cols = st.columns(3)
                if inbox_action_cols[0].button("Mark Approved", use_container_width=True):
                    try:
                        update_reviewed_case_status(selected_inbox_case_id, "approved", settings)
                        st.success(f"Reviewed case `{selected_inbox_case_id}` is now approved.")
                        st.rerun()
                    except Exception as exc:
                        inbox_error = format_ui_error("Updating reviewed case", exc)
                        st.error(inbox_error["summary"])
                        with st.expander("Technical details", expanded=False):
                            st.code(inbox_error["detail"])
                if inbox_action_cols[1].button("Mark Draft", use_container_width=True):
                    try:
                        update_reviewed_case_status(selected_inbox_case_id, "draft", settings)
                        st.success(f"Reviewed case `{selected_inbox_case_id}` is now draft.")
                        st.rerun()
                    except Exception as exc:
                        inbox_error = format_ui_error("Updating reviewed case", exc)
                        st.error(inbox_error["summary"])
                        with st.expander("Technical details", expanded=False):
                            st.code(inbox_error["detail"])
                inbox_action_cols[2].caption("Use draft to keep a case saved while excluding it from improvement.")

    st.markdown("#### Improvement Actions")
    improve_col_1, improve_col_2, improve_col_3 = st.columns([1.05, 1.05, 0.9])
    with improve_col_1:
        st.markdown(f"**{reviewed_action.label}**")
        st.caption(reviewed_action.description)
        st.caption(
            f"Cost / time: {reviewed_action.cost_label} / {reviewed_action.time_label}. "
            f"Defaults: `{reviewed_action.training_profile}` profile, {reviewed_action.train_cap} train, "
            f"{reviewed_action.validation_cap} validation, {reviewed_action.n_runners} runner."
        )
        if reviewed_cases_summary["approved_cases"] == 0:
            st.info("You need at least one approved reviewed case before this repair loop can run.")
        if st.button(
            reviewed_action.label,
            use_container_width=True,
            disabled=(not training_ready or reviewed_cases_summary["approved_cases"] == 0),
        ):
            with st.spinner("Running low-cost reviewed-case improvement..."):
                try:
                    reviewed_settings = settings.model_copy(
                        update={"lightning_training_profile": reviewed_action.training_profile}
                    )
                    training_summary = train_curriculum_prompt(
                        reviewed_action.curriculum_key,
                        EXPERIMENTS_ROOT,
                        settings=reviewed_settings,
                        prompt_version="active",
                        policy_version="v1-deterministic",
                        train_cap_per_component=reviewed_action.train_cap,
                        validation_cap_per_component=reviewed_action.validation_cap,
                        n_runners=reviewed_action.n_runners,
                    )
                    st.session_state["prompt_training_summary"] = training_summary.model_dump()
                    st.session_state.pop("prompt_training_error", None)
                    experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
                except Exception as exc:
                    _set_ui_error("prompt_training_error", reviewed_action.label, exc)

    with improve_col_2:
        st.markdown(f"**{broad_action.label}**")
        st.caption(broad_action.description)
        st.caption(
            f"Cost / time: {broad_action.cost_label} / {broad_action.time_label}. "
            f"Defaults: `{broad_action.training_profile}` profile, {broad_action.train_cap} train, "
            f"{broad_action.validation_cap} validation, {broad_action.n_runners} runner."
        )
        st.caption("Use this after a few reviewed misses or when you want a broader periodic tune-up.")
        if st.button(broad_action.label, use_container_width=True, disabled=not training_ready):
            with st.spinner("Running broader prompt improvement..."):
                try:
                    broad_settings = settings.model_copy(
                        update={"lightning_training_profile": broad_action.training_profile}
                    )
                    training_summary = train_curriculum_prompt(
                        broad_action.curriculum_key,
                        EXPERIMENTS_ROOT,
                        settings=broad_settings,
                        prompt_version="active",
                        policy_version="v1-deterministic",
                        train_cap_per_component=broad_action.train_cap,
                        validation_cap_per_component=broad_action.validation_cap,
                        n_runners=broad_action.n_runners,
                    )
                    st.session_state["prompt_training_summary"] = training_summary.model_dump()
                    st.session_state.pop("prompt_training_error", None)
                    experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
                except Exception as exc:
                    _set_ui_error("prompt_training_error", broad_action.label, exc)

    with improve_col_3:
        st.markdown("**Readiness and Cost**")
        for label, value in build_training_readiness_rows(settings, lightning_runtime):
            st.markdown(f"- **{label}:** {value}")
        if training_ready:
            st.success("Native Lightning training is ready here.")
        else:
            st.warning(lightning_runtime.reason)
            st.caption("Next step: run improvement inside WSL/Linux after enabling live OpenAI credentials.")
        st.caption("Default strategy is reviewed-first: repair real misses cheaply before paying for broader public tuning.")

    st.markdown("#### Latest Improvement")
    if "prompt_training_error" in st.session_state:
        prompt_training_error = st.session_state["prompt_training_error"]
        st.error(prompt_training_error["summary"])
        with st.expander("Technical details", expanded=False):
            st.code(prompt_training_error["detail"])
    if "prompt_training_summary" in st.session_state:
        training_summary = st.session_state["prompt_training_summary"]
        verdict = training_summary.get("status", "blocked")
        status_cols = st.columns(4)
        status_cols[0].metric("Status", verdict.replace("_", " ").title())
        status_cols[1].metric("Objective", str(training_summary.get("objective_key", "unknown")))
        status_cols[2].metric("Selected Prompt", str(training_summary.get("selected_prompt_version", "unknown")))
        status_cols[3].metric("Runtime", str(training_summary.get("lightning_runtime_mode", "unknown")))
        if verdict == "trained_and_promoted":
            st.success("A candidate prompt cleared the held-out gate and is now active.")
        elif verdict == "trained_and_held":
            st.warning("Training finished, but the candidate did not clear the held-out promotion gate.")
        elif verdict == "blocked":
            st.info("Improvement is configured, but this environment is not yet ready to train natively.")
        notes = training_summary.get("notes") or []
        if notes:
            st.caption(" ".join(str(note) for note in notes[:3]))
        with st.expander("Show raw improvement summary", expanded=False):
            st.json(training_summary)
    elif latest_experiment:
        st.info(
            f"No prompt-improvement run in this session yet. Latest recorded experiment: "
            f"`{latest_experiment.experiment_id}` from `{latest_experiment.dataset_key}`."
        )
    else:
        st.info("No improvements have been recorded yet.")

    with st.expander("Advanced Research", expanded=False):
        st.caption(
            "Use this area for evaluation-only workflows, expert-only experiments, exports, and detailed comparisons. "
            "It is not needed for the default improvement loop."
        )
        st.info(
            "Evaluate only: smoke tracks, manual dataset rollouts, specialty tracks, curriculum exports, and experiment compare. "
            "Train/improve: use the two default improvement actions above."
        )
        if "lab_error" in st.session_state:
            lab_error = st.session_state["lab_error"]
            st.error(lab_error["summary"])
            with st.expander("Technical details", expanded=False):
                st.code(lab_error["detail"])

        demo_presets = [
            preset
            for preset in research_presets
            if preset.key in {"clinical_reasoning_demo_lab", "ed_triage_demo_lab", "medication_safety_demo_lab"}
        ]
        if demo_presets:
            st.markdown("#### Quick Benchmarking")
            demo_columns = st.columns(len(demo_presets))
            for column, preset in zip(demo_columns, demo_presets, strict=True):
                if column.button(preset.label, use_container_width=True):
                    with st.spinner(f"Running {preset.label}..."):
                        try:
                            _run_preset_rollout(preset.key, settings)
                            experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
                            st.success(f"Completed {preset.label}.")
                        except Exception as exc:
                            _set_ui_error("lab_error", "Quick benchmark", exc)

        manual_col, preset_col, catalog_col = st.columns([1, 1, 1.2])
        with manual_col:
            st.markdown("#### Manual Rollout")
            selected_dataset = st.selectbox("Benchmark Dataset", [spec.key for spec in dataset_specs], key="lab_dataset")
            selected_spec = get_dataset_spec(selected_dataset)
            subset_value = st.text_input(
                "Subset / Config",
                value=selected_spec.default_subset or "",
                help="Leave blank to use the dataset's default configuration.",
            )
            train_limit = st.slider("Train Cases", min_value=1, max_value=32, value=8)
            validation_limit = st.slider("Validation Cases", min_value=0, max_value=16, value=4)
            prompt_version = st.text_input("Prompt Version", value="active")
            policy_version = st.selectbox(
                "Policy Version",
                [policy.version for policy in policy_options],
                index=0,
                key="manual_rollout_policy_version",
            )
            if st.button("Run Offline Dataset Rollout", type="primary", use_container_width=True):
                with st.spinner("Running offline benchmark and exporting Lightning bundle..."):
                    try:
                        experiment_summary, traces, report = run_dataset_offline_experiment(
                            selected_dataset,
                            EXPERIMENTS_ROOT,
                            subset=subset_value or None,
                            train_limit=train_limit,
                            validation_limit=validation_limit,
                            settings=settings,
                            prompt_version=prompt_version,
                            policy_version=policy_version,
                        )
                        st.session_state["lab_experiment_summary"] = experiment_summary.model_dump()
                        st.session_state["lab_experiment_report"] = report
                        st.session_state["lab_trace_count"] = len(traces)
                        experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
                        st.session_state.pop("lab_error", None)
                        st.success(f"Stored experiment `{experiment_summary.experiment_id}` in {experiment_summary.artifact_dir}")
                    except Exception as exc:
                        _set_ui_error("lab_error", "Manual rollout", exc)

        with preset_col:
            st.markdown("#### Specialty Tracks")
            selected_preset_key = st.selectbox("Research Preset", [preset.key for preset in research_presets], key="lab_preset")
            selected_preset = get_research_preset(selected_preset_key)
            st.markdown(f"**{selected_preset.label}**")
            st.caption(selected_preset.description)
            st.markdown(
                "\n".join(
                    [
                        f"- Dataset: `{selected_preset.dataset_key}`",
                        f"- Mode: `{selected_preset.clinical_mode}`",
                        f"- Task family: `{selected_preset.task_family}`",
                        f"- Train/val: `{selected_preset.train_limit}` / `{selected_preset.validation_limit}`",
                        f"- Credentials required: `{selected_preset.requires_credentials}`",
                    ]
                )
            )
            if selected_preset.notes:
                st.info(selected_preset.notes)
            preset_policy_version = st.selectbox(
                "Preset Policy Override",
                [policy.version for policy in policy_options],
                index=0,
                key="preset_policy_version",
                help="Use a different deterministic policy while keeping the preset's dataset and prompt defaults.",
            )
            if st.button("Run Specialty Track", use_container_width=True):
                with st.spinner(f"Running {selected_preset.label}..."):
                    try:
                        experiment_summary, traces, report = run_dataset_offline_experiment(
                            selected_preset.dataset_key,
                            EXPERIMENTS_ROOT,
                            subset=selected_preset.subset,
                            train_limit=selected_preset.train_limit,
                            validation_limit=selected_preset.validation_limit,
                            settings=settings,
                            prompt_version=selected_preset.prompt_version,
                            policy_version=preset_policy_version,
                        )
                        st.session_state["lab_experiment_summary"] = experiment_summary.model_dump()
                        st.session_state["lab_experiment_report"] = report
                        st.session_state["lab_trace_count"] = len(traces)
                        experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
                        st.session_state.pop("lab_error", None)
                        st.success(f"Stored experiment `{experiment_summary.experiment_id}` in {experiment_summary.artifact_dir}")
                    except Exception as exc:
                        _set_ui_error("lab_error", "Specialty track", exc)

            st.dataframe(pd.DataFrame(preset_rows(research_presets)), use_container_width=True, hide_index=True)

        with catalog_col:
            st.markdown("#### Dataset Catalog")
            st.dataframe(pd.DataFrame(dataset_catalog_rows(dataset_specs)), use_container_width=True, hide_index=True)

        st.markdown("#### Lightning Feedback Curricula")
        curriculum_col, curriculum_table_col = st.columns([1, 1.4])
        with curriculum_col:
            selected_curriculum_key = st.selectbox(
                "Lightning Curriculum",
                [curriculum.key for curriculum in lightning_curricula],
                key="lightning_curriculum",
            )
            selected_curriculum = get_lightning_curriculum(selected_curriculum_key)
            curriculum_train_cap = st.number_input(
                "Train Cap Per Dataset",
                min_value=1,
                max_value=64,
                value=8,
                step=1,
                help="Use a smaller cap for a faster public-HF curriculum pass.",
            )
            curriculum_validation_cap = st.number_input(
                "Validation Cap Per Dataset",
                min_value=0,
                max_value=32,
                value=4,
                step=1,
                help="Set to 0 to skip validation export if you only want a quick training bundle.",
            )
            st.markdown(f"**{selected_curriculum.label}**")
            st.caption(selected_curriculum.description)
            st.markdown(
                "\n".join(
                    [
                        f"- Access: `{selected_curriculum.access_mode}`",
                        f"- Objective: {selected_curriculum.objective}",
                        f"- Datasets: `{', '.join(component.dataset_key for component in selected_curriculum.components)}`",
                        f"- Focus: `{', '.join(selected_curriculum.focus_areas)}`",
                    ]
                )
            )
            if selected_curriculum.notes:
                st.info(selected_curriculum.notes)
            if st.button("Run Lightning Feedback Curriculum", use_container_width=True):
                with st.spinner(f"Running {selected_curriculum.label}..."):
                    try:
                        experiment_summary, traces, report = run_curriculum_offline_experiment(
                            selected_curriculum.key,
                            EXPERIMENTS_ROOT,
                            settings=settings,
                            train_cap_per_component=int(curriculum_train_cap),
                            validation_cap_per_component=int(curriculum_validation_cap),
                        )
                        _store_rollout_result(experiment_summary, traces, report)
                        experiment_summaries = list_experiment_summaries(EXPERIMENTS_ROOT)
                        st.success(f"Stored curriculum experiment `{experiment_summary.experiment_id}`.")
                    except Exception as exc:
                        _set_ui_error("lab_error", "Lightning curriculum export", exc)
        with curriculum_table_col:
            st.dataframe(pd.DataFrame(curriculum_rows(lightning_curricula)), use_container_width=True, hide_index=True)

        st.markdown("#### Offline Policy Search")
        search_col_1, search_col_2 = st.columns([1, 1.2])
        with search_col_1:
            search_mode = st.radio("Optimization Target", ["Dataset", "Curriculum"], horizontal=True)
            baseline_policy_version = st.selectbox(
                "Baseline Policy",
                [policy.version for policy in policy_options],
                index=0,
                key="policy_search_baseline",
            )
            candidate_policy_versions = [
                policy.version
                for policy in policy_options
                if policy.version != baseline_policy_version
            ]
            if search_mode == "Dataset":
                if st.button("Optimize Selected Dataset Policy", use_container_width=True):
                    with st.spinner("Running offline policy optimization on the selected dataset..."):
                        try:
                            optimization = optimize_dataset_policy(
                                selected_dataset,
                                EXPERIMENTS_ROOT,
                                subset=subset_value or None,
                                train_limit=train_limit,
                                validation_limit=validation_limit,
                                settings=settings,
                                prompt_version=prompt_version,
                                baseline_policy_version=baseline_policy_version,
                                candidate_policy_versions=candidate_policy_versions,
                            )
                            st.session_state["lab_policy_optimization"] = optimization.model_dump()
                            st.success(f"Selected policy `{optimization.selected_policy_version}`.")
                        except Exception as exc:
                            _set_ui_error("lab_error", "Dataset policy search", exc)
            else:
                if st.button("Optimize Selected Curriculum Policy", use_container_width=True):
                    with st.spinner("Running offline policy optimization on the selected curriculum..."):
                        try:
                            optimization = optimize_curriculum_policy(
                                selected_curriculum.key,
                                EXPERIMENTS_ROOT,
                                settings=settings,
                                baseline_policy_version=baseline_policy_version,
                                candidate_policy_versions=candidate_policy_versions,
                                train_cap_per_component=int(curriculum_train_cap),
                                validation_cap_per_component=int(curriculum_validation_cap),
                            )
                            st.session_state["lab_policy_optimization"] = optimization.model_dump()
                            st.success(f"Selected policy `{optimization.selected_policy_version}`.")
                        except Exception as exc:
                            _set_ui_error("lab_error", "Curriculum policy search", exc)
        with search_col_2:
            if "lab_policy_optimization" in st.session_state:
                optimization = st.session_state["lab_policy_optimization"]
                st.json(optimization)
            else:
                st.info("Run dataset or curriculum policy optimization to compare deterministic Bayesian policies offline.")

        if "lab_experiment_summary" in st.session_state:
            from eval.experiment_registry import ExperimentSummary

            lab_summary = ExperimentSummary.model_validate(st.session_state["lab_experiment_summary"])
            st.markdown("#### Latest Offline Rollout")
            summary_columns = st.columns(len(benchmark_summary_cards(lab_summary.benchmark_summary)))
            for column, (label, value) in zip(summary_columns, benchmark_summary_cards(lab_summary.benchmark_summary), strict=True):
                column.metric(label, value)
            st.caption(f"Artifacts: `{lab_summary.artifact_dir}`")
            st.markdown(st.session_state.get("lab_experiment_report", ""))
            manifest_path = Path(lab_summary.artifact_dir) / "lightning_bundle_manifest.json"
            if manifest_path.exists():
                st.json(json.loads(manifest_path.read_text(encoding="utf-8")))

        st.markdown("#### Experiment Registry")
        if experiment_summaries:
            st.dataframe(pd.DataFrame(experiment_rows(experiment_summaries)), use_container_width=True, hide_index=True)
        else:
            st.info("No offline experiments have been recorded yet.")

        st.markdown("#### Experiment Compare")
        if len(experiment_summaries) >= 2:
            experiment_ids = [summary.experiment_id for summary in experiment_summaries]
            compare_left, compare_right = st.columns(2)
            baseline_id = compare_left.selectbox("Baseline Experiment", experiment_ids, index=min(1, len(experiment_ids) - 1))
            candidate_id = compare_right.selectbox("Candidate Experiment", experiment_ids, index=0)
            if baseline_id == candidate_id:
                st.warning("Choose two different experiment IDs to compare.")
            else:
                baseline = next(summary for summary in experiment_summaries if summary.experiment_id == baseline_id)
                candidate = next(summary for summary in experiment_summaries if summary.experiment_id == candidate_id)
                comparison = compare_experiment_summaries(baseline, candidate)
                st.dataframe(pd.DataFrame(comparison_rows(comparison)), use_container_width=True, hide_index=True)
                promoted = ", ".join(comparison.promoted_dimensions) or "None"
                regressed = ", ".join(comparison.regressed_dimensions) or "None"
                summary_col_1, summary_col_2 = st.columns(2)
                summary_col_1.info(f"Promoted: {promoted}")
                summary_col_2.warning(f"Regressed: {regressed}")
                if comparison.promotion_gate:
                    verdict = comparison.promotion_gate.verdict
                    message = (
                        f"Promotion gate: {verdict.upper()}. "
                        f"Rationale: {', '.join(comparison.promotion_gate.rationale) or 'No meaningful improvements yet.'}"
                    )
                    if verdict == "promote":
                        st.success(message)
                    elif verdict == "hold":
                        st.info(message)
                    else:
                        st.error(
                            f"{message} Blockers: {', '.join(comparison.promotion_gate.blockers) or 'unspecified regression'}"
                        )
        else:
            st.caption("Two or more experiments are needed before side-by-side comparison becomes available.")

    st.markdown("#### System")
    system_col_1, system_col_2 = st.columns([1, 1])
    system_col_1.markdown("**Launcher**")
    system_col_1.code(startup_command, language="bash")
    system_col_1.code(f"{startup_command} --check", language="bash")
    if api_base_url:
        system_col_1.success(f"Integrated API available at `{api_base_url}`")
    else:
        system_col_1.info("Use the launcher command above to start the API and Streamlit workbench together.")

    system_col_2.markdown("**Runtime**")
    system_col_2.json(
        {
            "provider_ready": secret_status.provider_ready,
            "allow_live_llm": secret_status.allow_live_llm,
            "missing_required_secrets": secret_status.missing_required_secrets,
            "lightning_mode": lightning_runtime.mode,
            "mietic_path": settings.mietic_path,
            "n2c2_2018_track2_path": settings.n2c2_2018_track2_path,
            "medval_bench_path": settings.medval_bench_path,
        }
    )

    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
