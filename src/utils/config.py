from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


SafetyMode = Literal["conservative", "standard", "research"]
LightningTrainingProfile = Literal["fast", "balanced", "deep"]
TrainingCostStrategy = Literal["reviewed_first", "balanced", "broad"]


class Settings(BaseSettings):
    app_name: str = Field(default="PRIORI-X", alias="PRIORI_APP_NAME")
    environment: str = Field(default="development", alias="PRIORI_ENV")
    log_level: str = Field(default="INFO", alias="PRIORI_LOG_LEVEL")
    safety_mode: SafetyMode = Field(default="conservative", alias="PRIORI_SAFETY_MODE")
    allow_live_llm: bool = Field(default=False, alias="PRIORI_ALLOW_LIVE_LLM")
    default_model_provider: str = Field(default="offline", alias="PRIORI_DEFAULT_MODEL_PROVIDER")
    default_reasoner: str = Field(default="hybrid-bayesian", alias="PRIORI_DEFAULT_REASONER")
    openai_parser_model: str = Field(
        default="gpt-5.4-nano-2026-03-17", alias="PRIORI_OPENAI_PARSER_MODEL"
    )
    openai_reasoning_model: str = Field(
        default="gpt-5.4-nano-2026-03-17", alias="PRIORI_OPENAI_REASONING_MODEL"
    )
    openai_verifier_model: str = Field(
        default="gpt-5.4-nano-2026-03-17", alias="PRIORI_OPENAI_VERIFIER_MODEL"
    )
    openai_case_review_model: str = Field(
        default="gpt-5.4", alias="PRIORI_OPENAI_CASE_REVIEW_MODEL"
    )
    redact_traces: bool = Field(default=True, alias="PRIORI_REDACT_TRACES")
    trace_retention_days: int = Field(default=30, alias="PRIORI_TRACE_RETENTION_DAYS")
    seed: int = Field(default=17, alias="PRIORI_SEED")
    experiment_namespace: str = Field(default="local-dev", alias="PRIORI_EXPERIMENT_NAMESPACE")
    lightning_training_profile: LightningTrainingProfile = Field(
        default="balanced", alias="PRIORI_LIGHTNING_TRAINING_PROFILE"
    )
    lightning_disable_agentops: bool = Field(default=True, alias="PRIORI_LIGHTNING_DISABLE_AGENTOPS")
    lightning_rollout_batch_timeout_sec: float = Field(
        default=900.0, alias="PRIORI_LIGHTNING_ROLLOUT_BATCH_TIMEOUT_SEC"
    )
    training_cost_strategy: TrainingCostStrategy = Field(
        default="reviewed_first", alias="PRIORI_TRAINING_COST_STRATEGY"
    )
    reviewed_repair_train_cap: int = Field(default=4, alias="PRIORI_REVIEWED_REPAIR_TRAIN_CAP")
    reviewed_repair_validation_cap: int = Field(default=1, alias="PRIORI_REVIEWED_REPAIR_VALIDATION_CAP")
    reviewed_repair_n_runners: int = Field(default=1, alias="PRIORI_REVIEWED_REPAIR_N_RUNNERS")
    broad_improvement_train_cap: int = Field(default=4, alias="PRIORI_BROAD_IMPROVEMENT_TRAIN_CAP")
    broad_improvement_validation_cap: int = Field(default=2, alias="PRIORI_BROAD_IMPROVEMENT_VALIDATION_CAP")
    broad_improvement_n_runners: int = Field(default=1, alias="PRIORI_BROAD_IMPROVEMENT_N_RUNNERS")
    candidate_generation_enabled: bool = Field(default=True, alias="PRIORI_CANDIDATE_GENERATION_ENABLED")
    candidate_generation_min_relevance: float = Field(default=0.24, alias="PRIORI_CANDIDATE_GENERATION_MIN_RELEVANCE")
    candidate_generation_cross_cluster_threshold: float = Field(
        default=0.34, alias="PRIORI_CANDIDATE_GENERATION_CROSS_CLUSTER_THRESHOLD"
    )
    differential_named_display_limit: int = Field(default=5, alias="PRIORI_DIFFERENTIAL_NAMED_DISPLAY_LIMIT")
    differential_low_support_threshold: float = Field(default=0.025, alias="PRIORI_DIFFERENTIAL_LOW_SUPPORT_THRESHOLD")
    mechanism_dag_enabled: bool = Field(default=True, alias="PRIORI_MECHANISM_DAG_ENABLED")
    # Open-world mode (default): complaint/age/sex-conditioned priors from MIMIC-IV-ED plus an explicit
    # unlisted-diagnosis class. PRIORI_CLOSED_WORLD_LEGACY=true restores the pre-Dec-2 behaviour exactly.
    empirical_priors_enabled: bool = Field(default=True, alias="PRIORI_EMPIRICAL_PRIORS_ENABLED")
    closed_world_legacy: bool = Field(default=False, alias="PRIORI_CLOSED_WORLD_LEGACY")
    # Heuristic adjustments stacked on the Bayesian update (contextual, coverage, contradiction and
    # candidate-weight multipliers, explaining-away). None = follow the mode: off in open-world mode (T1/T2:
    # they degrade calibration), on in closed-world mode. An explicit value always wins.
    heuristic_multipliers_enabled: bool | None = Field(default=None, alias="PRIORI_HEURISTIC_MULTIPLIERS_ENABLED")
    # T2 within-family damping of correlated findings (0 < alpha <= 1; None/1 = off). Legacy mode forces off.
    family_damping_alpha: float | None = Field(default=None, alias="PRIORI_FAMILY_DAMPING_ALPHA")
    open_world_reasoning_enabled: bool = Field(default=True, alias="PRIORI_OPEN_WORLD_REASONING_ENABLED")
    open_world_expand_uncertain_only: bool = Field(default=True, alias="PRIORI_OPEN_WORLD_EXPAND_UNCERTAIN_ONLY")
    open_world_max_hypotheses: int = Field(default=6, alias="PRIORI_OPEN_WORLD_MAX_HYPOTHESES")
    open_world_max_tests: int = Field(default=6, alias="PRIORI_OPEN_WORLD_MAX_TESTS")
    mietic_path: str | None = Field(default=None, alias="PRIORI_MIETIC_PATH")
    n2c2_2018_track2_path: str | None = Field(default=None, alias="PRIORI_N2C2_2018_TRACK2_PATH")
    medval_bench_path: str | None = Field(default=None, alias="PRIORI_MEDVAL_BENCH_PATH")
    reviewed_cases_path: str | None = Field(default=None, alias="PRIORI_REVIEWED_CASES_PATH")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    @model_validator(mode="after")
    def _resolve_reasoning_mode(self) -> "Settings":
        if self.closed_world_legacy:
            self.empirical_priors_enabled = False
            self.heuristic_multipliers_enabled = True
            self.family_damping_alpha = None
        elif self.heuristic_multipliers_enabled is None:
            self.heuristic_multipliers_enabled = not self.empirical_priors_enabled
        return self

    @property
    def live_llm_provider_ready(self) -> bool:
        return any([self.openai_api_key, self.google_api_key])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
