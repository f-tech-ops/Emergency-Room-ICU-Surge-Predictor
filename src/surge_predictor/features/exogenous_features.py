"""Point-in-time exogenous signal features: weather actuals/forecast vintages, AQI lags, and epi lags.

Enforces strict temporal boundaries:
- Weather actuals: strictly ``observed_ts <= issue_ts``
- Weather forecasts: strictly ``issue_ts_forecast <= issue_ts`` (never uses realized future weather!)
- Air quality: strictly ``available_ts <= issue_ts``
- Epidemiology: strictly ``published_ts <= issue_ts`` (honors real reporting delay!)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _build_observed_weather_features(
    issue_times: pd.DatetimeIndex,
    weather_actuals: pd.DataFrame,
) -> pd.DataFrame:
    w = weather_actuals.sort_values("observed_ts").reset_index(drop=True).copy()
    # Compute causal hourly rolling shocks strictly ending at observed_ts
    for col in ("temp_c", "apparent_heat_index", "humidity_pct", "precip_mm", "pressure_hpa"):
        w[col] = w[col].astype(float)

    w["wx_temp_drop_24h"] = w["temp_c"].shift(24) - w["temp_c"]
    w["wx_pressure_drop_24h"] = w["pressure_hpa"].shift(24) - w["pressure_hpa"]
    w["wx_heat_roll24h_mean"] = w["apparent_heat_index"].rolling(24, min_periods=1).mean()
    w["wx_heat_roll72h_max"] = w["apparent_heat_index"].rolling(72, min_periods=1).max()
    w["wx_precip_roll24h_sum"] = w["precip_mm"].rolling(24, min_periods=1).sum()
    # Multi-day heatwave indicator: share of past 72h with heat index >= 30C
    w["wx_heatwave_hours_72h"] = (w["apparent_heat_index"] >= 30.0).astype(float).rolling(72, min_periods=1).sum()
    w["wx_heatwave_flag"] = (w["wx_heatwave_hours_72h"] >= 18.0).astype(float)

    cols = [
        "observed_ts",
        "temp_c",
        "apparent_heat_index",
        "humidity_pct",
        "precip_mm",
        "pressure_hpa",
        "wx_temp_drop_24h",
        "wx_pressure_drop_24h",
        "wx_heat_roll24h_mean",
        "wx_heat_roll72h_max",
        "wx_precip_roll24h_sum",
        "wx_heatwave_hours_72h",
        "wx_heatwave_flag",
    ]
    issue_df = pd.DataFrame({"issue_ts": issue_times})
    merged = pd.merge_asof(
        issue_df.sort_values("issue_ts"),
        w[cols],
        left_on="issue_ts",
        right_on="observed_ts",
        direction="backward",
    ).drop(columns=["issue_ts", "observed_ts"])

    rename_map = {
        "temp_c": "wx_obs_temp_c",
        "apparent_heat_index": "wx_obs_heat_index",
        "humidity_pct": "wx_obs_humidity_pct",
        "precip_mm": "wx_obs_precip_mm",
        "pressure_hpa": "wx_obs_pressure_hpa",
    }
    return merged.rename(columns=rename_map).reset_index(drop=True)


def _build_forecast_weather_features(
    issue_times: pd.DatetimeIndex,
    weather_forecasts: pd.DataFrame,
    horizon_hours: int,
) -> pd.DataFrame:
    """Lookup latest forecast vintage with ``fc.issue_ts <= t`` targeting ``t + horizon_hours``."""
    fc = weather_forecasts.sort_values(["issue_ts", "valid_ts"]).copy()
    # Select forecasts whose exact horizon matches requested horizon_hours (or closest within <= horizon+6h)
    fc_h = fc[fc["horizon_hours"] == horizon_hours].copy()
    if fc_h.empty:
        # Fallback: pick nearest available horizon
        avail = fc["horizon_hours"].unique()
        nearest = int(avail[np.argmin(np.abs(avail - horizon_hours))])
        fc_h = fc[fc["horizon_hours"] == nearest].copy()

    # For each issue_time t, pick latest forecast vintage issued at or before t (guaranteed no future leakage)
    fc_h = fc_h.sort_values("issue_ts").drop_duplicates(subset=["issue_ts"], keep="last")
    issue_df = pd.DataFrame({"issue_ts": issue_times})
    merged = pd.merge_asof(
        issue_df.sort_values("issue_ts"),
        fc_h[["issue_ts", "temp_c", "apparent_heat_index", "humidity_pct", "precip_mm", "pressure_hpa"]],
        on="issue_ts",
        direction="backward",
        tolerance=pd.Timedelta(hours=12),
    ).drop(columns=["issue_ts"])

    return merged.rename(
        columns={
            "temp_c": "wx_fc_temp_c",
            "apparent_heat_index": "wx_fc_heat_index",
            "humidity_pct": "wx_fc_humidity_pct",
            "precip_mm": "wx_fc_precip_mm",
            "pressure_hpa": "wx_fc_pressure_hpa",
        }
    ).reset_index(drop=True)


def _build_aqi_features(issue_times: pd.DatetimeIndex, air_quality: pd.DataFrame) -> pd.DataFrame:
    aq = air_quality.sort_values("available_ts").reset_index(drop=True).copy()
    for col in ("pm25", "pm10", "aqi"):
        aq[col] = aq[col].astype(float)

    # Strictly causal lags in hourly resolution relative to availability timestamp
    aq["aqi_lag_0h"] = aq["aqi"]
    aq["aqi_lag_24h"] = aq["aqi"].shift(24)
    aq["aqi_lag_48h"] = aq["aqi"].shift(48)
    aq["aqi_lag_72h"] = aq["aqi"].shift(72)
    aq["pm25_lag_0h"] = aq["pm25"]
    aq["pm25_lag_48h"] = aq["pm25"].shift(48)
    aq["pm10_lag_48h"] = aq["pm10"].shift(48)
    aq["aqi_max_72h"] = aq["aqi"].rolling(72, min_periods=1).max()
    aq["aqi_mean_72h"] = aq["aqi"].rolling(72, min_periods=1).mean()
    aq["aqi_spike_flag_72h"] = (aq["aqi_max_72h"] >= 100.0).astype(float)

    cols = [
        "available_ts",
        "aqi_lag_0h",
        "aqi_lag_24h",
        "aqi_lag_48h",
        "aqi_lag_72h",
        "pm25_lag_0h",
        "pm25_lag_48h",
        "pm10_lag_48h",
        "aqi_max_72h",
        "aqi_mean_72h",
        "aqi_spike_flag_72h",
    ]
    issue_df = pd.DataFrame({"issue_ts": issue_times})
    merged = pd.merge_asof(
        issue_df.sort_values("issue_ts"),
        aq[cols],
        left_on="issue_ts",
        right_on="available_ts",
        direction="backward",
    ).drop(columns=["issue_ts", "available_ts"])
    return merged.reset_index(drop=True)


def _build_epi_features(issue_times: pd.DatetimeIndex, epi_weekly: pd.DataFrame) -> pd.DataFrame:
    epi = epi_weekly.sort_values("published_ts").reset_index(drop=True).copy()
    epi["epi_flu_positivity"] = epi["flu_positivity_rate"].astype(float)
    epi["epi_rsv_covid_positivity"] = epi["rsv_covid_positivity_rate"].astype(float)
    epi["epi_wastewater_index"] = epi["wastewater_index"].astype(float)
    epi["epi_search_proxy"] = epi["search_trend_proxy"].astype(float)
    epi["epi_flu_wow_delta"] = epi["epi_flu_positivity"].diff(1)

    cols = [
        "published_ts",
        "epi_flu_positivity",
        "epi_rsv_covid_positivity",
        "epi_wastewater_index",
        "epi_search_proxy",
        "epi_flu_wow_delta",
    ]
    issue_df = pd.DataFrame({"issue_ts": issue_times})
    merged = pd.merge_asof(
        issue_df.sort_values("issue_ts"),
        epi[cols],
        left_on="issue_ts",
        right_on="published_ts",
        direction="backward",
    ).drop(columns=["issue_ts", "published_ts"])
    return merged.reset_index(drop=True)


def build_exogenous_features(
    issue_times: pd.DatetimeIndex,
    weather_actuals: pd.DataFrame,
    weather_forecasts: pd.DataFrame,
    air_quality: pd.DataFrame,
    epi_weekly: pd.DataFrame,
    horizon_hours: int,
) -> pd.DataFrame:
    """Combine observed weather shocks, vintage weather forecasts, AQI lags, and lagged epi signals."""
    wx_obs = _build_observed_weather_features(issue_times, weather_actuals)
    wx_fc = _build_forecast_weather_features(issue_times, weather_forecasts, horizon_hours)
    aqi = _build_aqi_features(issue_times, air_quality)
    epi = _build_epi_features(issue_times, epi_weekly)

    out = pd.concat([wx_obs, wx_fc, aqi, epi], axis=1)
    # Derived forecast-vs-observed delta (upcoming heatwave / cold snap!)
    out["wx_fc_temp_delta"] = out["wx_fc_temp_c"] - out["wx_obs_temp_c"]
    out["wx_fc_pressure_delta"] = out["wx_fc_pressure_hpa"] - out["wx_obs_pressure_hpa"]
    out["wx_fc_heatwave_flag"] = (out["wx_fc_heat_index"] >= 30.0).astype(float)
    return out
