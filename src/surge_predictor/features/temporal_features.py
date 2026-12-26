"""Strictly causal autoregressive lags, rolling stats, and hospital flow-balance features.

All calculations operate on rows ending at or before forecast issue time ``t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """Fast OLS slope over a trailing rolling window."""
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered ** 2))

    def _slope(arr: np.ndarray) -> float:
        return float(np.dot(arr - arr.mean(), x_centered) / denom)

    return series.rolling(window, min_periods=window).apply(_slope, raw=True)


def build_temporal_features(
    panel: pd.DataFrame,
    granularity: str,
    horizon_hours: int,
) -> pd.DataFrame:
    """Build strictly causal lag, rolling, and flow-balance features aligned to ``panel.window_end`` (issue time ``t``)."""
    step_h = 24 if granularity == "24h" else 6
    steps_per_day = 24 // step_h
    w_3d = 3 * steps_per_day
    w_7d = 7 * steps_per_day

    df = panel.sort_values("window_end").reset_index(drop=True)
    out = pd.DataFrame(index=df.index)

    # Core autoregressive series observed up to and including issue time t
    lag_targets = ["er_arrivals", "icu_net_flow", "icu_census", "high_acuity_vent"]
    lag_hours = [0, 24, 48, 168] if granularity == "24h" else [0, 6, 12, 18, 24, 48, 168]

    for col in lag_targets:
        s = df[col].astype(float)
        for lh in lag_hours:
            shift_n = lh // step_h
            out[f"{col}_lag_{lh}h"] = s.shift(shift_n)

        # Target-slot seasonal lag: y[t + h - 7d], guaranteed <= t whenever h <= 168h
        seasonal_offset_h = 168 - horizon_hours
        if seasonal_offset_h >= 0:
            out[f"{col}_seasonal_target_lag_7d"] = s.shift(seasonal_offset_h // step_h)
            out[f"{col}_seasonal_target_lag_14d"] = s.shift((336 - horizon_hours) // step_h)

        # Rolling stats strictly ending at t (closed='right' default in pandas)
        out[f"{col}_roll3d_mean"] = s.rolling(w_3d, min_periods=1).mean()
        out[f"{col}_roll3d_std"] = s.rolling(w_3d, min_periods=2).std()
        out[f"{col}_roll7d_mean"] = s.rolling(w_7d, min_periods=1).mean()
        out[f"{col}_roll7d_std"] = s.rolling(w_7d, min_periods=2).std()
        out[f"{col}_roll7d_max"] = s.rolling(w_7d, min_periods=1).max()
        out[f"{col}_ewm3d"] = s.ewm(span=w_3d, min_periods=1).mean()
        out[f"{col}_trend_7d"] = _rolling_slope(s, w_7d)

    # Same-slot rolling 4-week average for 6h panel (captures diurnal + day-of-week cleanly)
    if granularity == "6h":
        for col in ("er_arrivals", "icu_net_flow", "high_acuity_vent"):
            s = df[col].astype(float)
            slot_lags = [s.shift((168 * k - horizon_hours) // step_h) for k in (1, 2, 3, 4) if 168 * k >= horizon_hours]
            if slot_lags:
                out[f"{col}_same_slot_4wk_mean"] = pd.concat(slot_lags, axis=1).mean(axis=1)

    # Flow-balance & gridlock predictors strictly known at t
    admits = df["icu_admissions"].astype(float)
    disch = df["icu_discharges"].astype(float)
    out["flow_boarders_at_t"] = df["er_boarders"].astype(float)
    out["flow_boarders_roll3d_mean"] = df["er_boarders"].astype(float).rolling(w_3d, min_periods=1).mean()
    out["flow_boarding_h_mean_at_t"] = df["boarding_hours_mean"].astype(float)
    out["flow_boarding_h_p90_at_t"] = df["boarding_hours_p90"].astype(float)
    out["flow_boarding_h_mean_roll3d"] = df["boarding_hours_mean"].astype(float).rolling(w_3d, min_periods=1).mean()

    roll_admits_3d = admits.rolling(w_3d, min_periods=1).sum()
    roll_disch_3d = disch.rolling(w_3d, min_periods=1).sum()
    out["flow_admit_discharge_ratio_3d"] = roll_admits_3d / np.maximum(roll_disch_3d, 1.0)
    roll_admits_7d = admits.rolling(w_7d, min_periods=1).sum()
    roll_disch_7d = disch.rolling(w_7d, min_periods=1).sum()
    out["flow_admit_discharge_ratio_7d"] = roll_admits_7d / np.maximum(roll_disch_7d, 1.0)

    # Capacity-normalized utilization rates (helps small-hospital low-count stabilization)
    out["flow_icu_occ_rate_at_t"] = df["icu_occupancy_rate"].astype(float)
    out["flow_icu_occ_rate_roll3d"] = df["icu_occupancy_rate"].astype(float).rolling(w_3d, min_periods=1).mean()
    out["flow_vent_util_rate_at_t"] = df["vent_utilization_rate"].astype(float)
    out["flow_icu_free_beds_at_t"] = (df["icu_staffed_beds"] - df["icu_census"]).astype(float)

    # Acuity & arrival mode mix
    out["mix_ambulance_share_at_t"] = df["ambulance_share"].astype(float)
    out["mix_ambulance_share_roll3d"] = df["ambulance_share"].astype(float).rolling(w_3d, min_periods=1).mean()
    out["mix_high_acuity_share_at_t"] = df["high_acuity_share"].astype(float)
    out["mix_high_acuity_share_roll3d"] = df["high_acuity_share"].astype(float).rolling(w_3d, min_periods=1).mean()

    # Relative ratio of ER arrivals to staffed ER bays
    out["flow_er_bay_pressure_at_t"] = df["er_arrivals"].astype(float) / np.maximum(df["er_bays"].astype(float), 1.0)

    return out
