"""Unified point-in-time supervised dataset builder for (granularity, target, horizon)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from surge_predictor.features.calendar_features import build_calendar_features
from surge_predictor.features.exogenous_features import build_exogenous_features
from surge_predictor.features.temporal_features import build_temporal_features


@dataclass
class SupervisedDataset:
    granularity: str
    target_name: str
    horizon_hours: int
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    feature_columns: list[str]
    include_exogenous: bool


def build_supervised_dataset(
    panel: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    target_name: str,
    horizon_hours: int,
    granularity: str = "24h",
    include_exogenous: bool = True,
    warmup_days: int = 14,
    drop_na_target: bool = True,
) -> SupervisedDataset:
    """Construct leakage-free ``(X, y, meta)`` for issuing forecasts at ``t = window_end``.

    Each row ``i`` represents:
    - ``issue_ts = panel.window_end[i]`` (latest observable data is strictly ``<= issue_ts``)
    - ``target_window_end = issue_ts + horizon_hours``
    - ``y[i]`` = target value in the window ending at ``target_window_end``
    """
    step_h = 24 if granularity == "24h" else 6
    if horizon_hours % step_h != 0:
        raise ValueError(f"horizon_hours={horizon_hours} must be divisible by step={step_h}h")
    horizon_steps = horizon_hours // step_h

    df = panel.sort_values("window_end").reset_index(drop=True)
    issue_times = pd.DatetimeIndex(df["window_end"])
    target_ts = issue_times + pd.Timedelta(hours=horizon_hours)

    # Build causal feature blocks
    cal_df = build_calendar_features(target_ts, tables["calendar_events"])
    temp_df = build_temporal_features(df, granularity=granularity, horizon_hours=horizon_hours)

    blocks = [cal_df, temp_df]
    if include_exogenous:
        exog_df = build_exogenous_features(
            issue_times=issue_times,
            weather_actuals=tables["weather_actuals"],
            weather_forecasts=tables["weather_forecasts"],
            air_quality=tables["air_quality"],
            epi_weekly=tables["epi_weekly"],
            horizon_hours=horizon_hours,
        )
        blocks.append(exog_df)

    X_full = pd.concat(blocks, axis=1)
    y_full = df[target_name].shift(-horizon_steps).astype(float)

    # Auxiliary metadata needed for census reconstruction, alert tiers, baselines, and CV
    meta_full = pd.DataFrame(
        {
            "facility_id": df["facility_id"],
            "issue_ts": issue_times,
            "target_window_end": target_ts,
            "horizon_hours": horizon_hours,
            "granularity": granularity,
            "icu_census_at_t": df["icu_census"].astype(float),
            "icu_staffed_beds": df["icu_staffed_beds"].astype(float),
            "er_bays": df["er_bays"].astype(float),
            "ventilators": df["ventilators"].astype(float),
            "er_boarders_at_t": df["er_boarders"].astype(float),
            "policy_note": df["policy_note"].astype(str),
            "baseline_seasonal_naive": df[target_name].shift((168 - horizon_hours) // step_h).astype(float),
            "baseline_rolling_7d": df[target_name].rolling(7 * (24 // step_h), min_periods=1).mean().astype(float),
            # Actual ICU census at target window end (evaluation only — NEVER used as a feature!)
            "actual_icu_census_target": df["icu_census"].shift(-horizon_steps).astype(float),
        }
    )

    # Warmup drop so lag/rolling features are well populated
    warmup_steps = warmup_days * (24 // step_h)
    keep_mask = pd.Series(True, index=df.index)
    keep_mask.iloc[:warmup_steps] = False
    if drop_na_target:
        keep_mask &= y_full.notna()

    X = X_full.loc[keep_mask].reset_index(drop=True)
    y = y_full.loc[keep_mask].reset_index(drop=True)
    meta = meta_full.loc[keep_mask].reset_index(drop=True)

    return SupervisedDataset(
        granularity=granularity,
        target_name=target_name,
        horizon_hours=horizon_hours,
        X=X,
        y=y,
        meta=meta,
        feature_columns=list(X.columns),
        include_exogenous=include_exogenous,
    )
