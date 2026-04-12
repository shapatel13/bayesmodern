from __future__ import annotations

from agent.lightning_adapter import LightningRuntimeStatus
from ui.viewmodels.research_lab import (
    build_default_improvement_actions,
    build_training_readiness_rows,
    format_ui_error,
)
from utils.config import Settings


def _settings() -> Settings:
    return Settings(_env_file=None)


def _runtime(*, native_training_ready: bool, mode: str) -> LightningRuntimeStatus:
    return LightningRuntimeStatus(
        mode=mode,
        package_available=True,
        package_version="0.3.0",
        platform_supported=True,
        native_training_ready=native_training_ready,
        wsl_distribution_installed=True,
        reason="demo runtime",
    )


def test_default_improvement_actions_are_reviewed_first_and_cost_capped() -> None:
    actions = build_default_improvement_actions(_settings(), _runtime(native_training_ready=False, mode="export_only"))

    reviewed, broad = actions
    assert reviewed.curriculum_key == "reviewed_cases_feedback_lab"
    assert reviewed.training_profile == "fast"
    assert reviewed.n_runners == 1
    assert reviewed.train_cap == 4
    assert reviewed.validation_cap == 1

    assert broad.curriculum_key == "continuous_improvement_feedback_lab"
    assert broad.training_profile == "fast"
    assert broad.n_runners == 1
    assert broad.train_cap == 4
    assert broad.validation_cap == 2


def test_broad_improvement_uses_balanced_profile_when_native_training_is_ready() -> None:
    actions = build_default_improvement_actions(_settings(), _runtime(native_training_ready=True, mode="native_ready"))

    assert actions[1].training_profile == "balanced"


def test_training_readiness_rows_surface_cost_strategy_and_models() -> None:
    rows = dict(build_training_readiness_rows(_settings(), _runtime(native_training_ready=False, mode="export_only")))

    assert rows["Cost strategy"] == "reviewed-first"
    assert rows["Native training"] == "export only"
    assert "gpt-5.4" in rows["Review model"]


def test_format_ui_error_classifies_auth_and_network_failures() -> None:
    auth_error = format_ui_error("Case analysis", "401 invalid_api_key")
    network_error = format_ui_error("Prompt improvement", "network timeout while contacting provider")

    assert "Authentication" in auth_error["summary"]
    assert "network problem" in network_error["summary"].lower()
