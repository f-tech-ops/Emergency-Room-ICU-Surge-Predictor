"""Typed configuration loading using Pydantic and YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
DEFAULT_SYNTHETIC_CONFIG_PATH = Path("configs/synthetic.yaml")


class ProjectConfig(BaseModel):
    name: str = "Emergency-Room-ICU-Surge-Predictor"
    timezone: str = "UTC"
    random_seed: int = 42
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")


class TargetConfig(BaseModel):
    enabled: bool = True
    display_name: str
    kind: Literal["count", "signed_flow"]
    point_objective: Literal["poisson", "tweedie", "huber", "regression"] = "poisson"
    tweedie_variance_power: float | None = 1.3
    clip_min: float | None = 0.0
    unit: str = "patients"


class AsymmetricCostConfig(BaseModel):
    under_prediction_weight: float = 3.0
    over_prediction_weight: float = 1.0


class CVConfig(BaseModel):
    n_splits: int = 5
    mode: Literal["expanding", "rolling"] = "expanding"
    val_window_days: int = 60
    min_train_days: int = 450
    rolling_train_days: int = 730
    surge_quantile: float = 0.90


class ModelingConfig(BaseModel):
    recency_half_life_days: float = 365.0
    surge_sample_weight_boost: float = 1.25
    include_sarimax: bool = False
    lgbm_params: dict[str, Any] = Field(default_factory=dict)
    early_stopping_rounds: int = 40


class PrivacyConfig(BaseModel):
    min_cell_count: int = 5
    blocked_phi_columns: list[str] = Field(default_factory=list)


class FacilityDefaultsConfig(BaseModel):
    facility_id: str = "HOSP_MAIN"
    er_bays: int = 55
    icu_staffed_beds: int = 40
    ventilators: int = 28


class AlertsConfig(BaseModel):
    icu_occupancy_watch: float = 0.80
    icu_occupancy_surge: float = 0.90
    icu_p90_watch: float = 0.90
    icu_p90_surge: float = 1.00
    er_capacity_ratio_watch: float = 0.82
    er_capacity_ratio_surge: float = 0.95
    er_p90_ratio_watch: float = 0.92
    er_p90_ratio_surge: float = 1.05
    vent_watch: float = 0.78
    vent_surge: float = 0.90
    vent_p90_watch: float = 0.88
    vent_p90_surge: float = 1.00
    boarders_surge_threshold: int = 18


class DriftConfig(BaseModel):
    reference_days: int = 180
    recent_days: int = 30
    psi_watch: float = 0.10
    psi_drift: float = 0.20
    ks_alpha: float = 0.01
    residual_mae_ratio_alert: float = 1.25
    coverage_p90_min: float = 0.80
    coverage_p80_min: float = 0.70
    bias_z_alert: float = 2.0


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    granularities: list[Literal["24h", "6h"]] = Field(default_factory=lambda: ["24h", "6h"])
    horizons_hours: list[int] = Field(default_factory=lambda: [24, 48, 72])
    targets: dict[str, TargetConfig]
    quantiles: list[float] = Field(default_factory=lambda: [0.5, 0.8, 0.9])
    asymmetric_cost: AsymmetricCostConfig = Field(default_factory=AsymmetricCostConfig)
    cv: CVConfig = Field(default_factory=CVConfig)
    modeling: ModelingConfig = Field(default_factory=ModelingConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    facility_defaults: FacilityDefaultsConfig = Field(default_factory=FacilityDefaultsConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)

    @property
    def enabled_targets(self) -> list[str]:
        return [name for name, cfg in self.targets.items() if cfg.enabled]


class SyntheticFacilityConfig(BaseModel):
    facility_id: str = "HOSP_MAIN"
    er_bays: int = 55
    icu_staffed_beds: int = 40
    ventilators: int = 28
    base_er_arrivals_per_day: float = 215.0
    base_icu_census: int = 28
    base_icu_admit_prob: float = 0.085
    base_vent_prob_given_icu: float = 0.56
    ambulance_share_base: float = 0.24


class ChangepointConfig(BaseModel):
    enabled: bool = True
    date: str = "2024-10-01"
    er_arrival_shift_pct: float = 0.08
    icu_admit_prob_delta: float = 0.012
    description: str = "EHR migration & urgent care triage policy shift"


class MissingnessConfig(BaseModel):
    aqi_missing_rate: float = 0.015
    weather_missing_rate: float = 0.005
    epi_delay_days_min: int = 5
    epi_delay_days_max: int = 7


class ForecastNoiseConfig(BaseModel):
    temp_std_24h: float = 1.0
    temp_std_48h: float = 1.8
    temp_std_72h: float = 2.6
    precip_rel_noise_72h: float = 0.35
    pressure_std_72h: float = 2.8


class SyntheticConfig(BaseModel):
    preset_name: str = "tertiary_main"
    start_date: str = "2023-01-01"
    n_days: int = 1095
    seed: int = 42
    facility: SyntheticFacilityConfig = Field(default_factory=SyntheticFacilityConfig)
    changepoint: ChangepointConfig = Field(default_factory=ChangepointConfig)
    missingness: MissingnessConfig = Field(default_factory=MissingnessConfig)
    forecast_noise: ForecastNoiseConfig = Field(default_factory=ForecastNoiseConfig)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load the main application configuration YAML."""
    return AppConfig.model_validate(_read_yaml(Path(path)))


def load_synthetic_config(path: str | Path = DEFAULT_SYNTHETIC_CONFIG_PATH) -> SyntheticConfig:
    """Load a synthetic hospital generator preset YAML."""
    return SyntheticConfig.model_validate(_read_yaml(Path(path)))
