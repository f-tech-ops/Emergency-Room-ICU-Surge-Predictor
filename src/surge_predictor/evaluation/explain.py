"""Explainability (SHAP), seasonal error stability, largest-error-day forensics & exogenous ablation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from surge_predictor.config import AppConfig
from surge_predictor.evaluation.backtest import run_backtest_for_task
from surge_predictor.evaluation.metrics import mae, pinball_loss, rmse
from surge_predictor.models.lgbm_model import LightGBMForecaster


def compute_shap_summary(
    forecaster: LightGBMForecaster,
    X_sample: pd.DataFrame,
    top_k: int = 15,
    max_rows: int = 300,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Compute TreeSHAP global importances and per-row SHAP contributions for the point model."""
    if forecaster.point_model is None:
        raise RuntimeError("Forecaster point_model is not fitted.")
    Xs = X_sample[forecaster.feature_columns].tail(max_rows).reset_index(drop=True)
    explainer = shap.TreeExplainer(forecaster.point_model)
    shap_values = np.asarray(explainer.shap_values(Xs), dtype=float)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    imp_df = (
        pd.DataFrame({"feature": forecaster.feature_columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return imp_df, shap_values, Xs


def compute_row_shap_drivers(
    shap_row: np.ndarray,
    feature_values: pd.Series,
    feature_names: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top contributing features (positive/negative) for a single forecast row."""
    order = np.argsort(np.abs(shap_row))[::-1][:top_k]
    drivers = []
    for idx in order:
        fname = feature_names[int(idx)]
        val = feature_values.iloc[int(idx)]
        drivers.append(
            {
                "feature": fname,
                "shap_value": round(float(shap_row[int(idx)]), 4),
                "feature_value": None if pd.isna(val) else round(float(val), 3),
                "direction": "up" if shap_row[int(idx)] >= 0 else "down",
            }
        )
    return drivers


def compute_seasonal_stability(oof_df: pd.DataFrame, model: str = "lightgbm") -> pd.DataFrame:
    """Break down MAE, RMSE, bias, and P80 pinball loss by meteorological season."""
    sub = oof_df[oof_df["model"] == model].copy()
    if sub.empty:
        return pd.DataFrame()
    month = pd.to_datetime(sub["target_window_end"], utc=True).dt.month
    season_map = {
        12: "DJF (Winter)", 1: "DJF (Winter)", 2: "DJF (Winter)",
        3: "MAM (Spring)", 4: "MAM (Spring)", 5: "MAM (Spring)",
        6: "JJA (Summer)", 7: "JJA (Summer)", 8: "JJA (Summer)",
        9: "SON (Autumn)", 10: "SON (Autumn)", 11: "SON (Autumn)",
    }
    sub["season"] = month.map(season_map)
    rows = []
    for (g, t, h, season), grp in sub.groupby(["granularity", "target", "horizon_hours", "season"]):
        yt = grp["y_true"].to_numpy(dtype=float)
        yp = grp["y_pred"].to_numpy(dtype=float)
        row = {
            "granularity": g,
            "target": t,
            "horizon_hours": int(h),
            "season": season,
            "n_obs": int(len(grp)),
            "mae": round(mae(yt, yp), 3),
            "rmse": round(rmse(yt, yp), 3),
            "bias": round(float(np.mean(yp - yt)), 3),
        }
        if "p80" in grp.columns:
            row["pinball_p80"] = round(pinball_loss(yt, grp["p80"].to_numpy(dtype=float), 0.8), 3)
            row["coverage_p80"] = round(float(np.mean(yt <= grp["p80"].to_numpy(dtype=float))), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def find_largest_error_days(
    oof_df: pd.DataFrame,
    granularity: str = "24h",
    target: str = "er_arrivals",
    horizon_hours: int = 48,
    model: str = "lightgbm",
    top_n: int = 15,
) -> pd.DataFrame:
    """Return the top-N largest absolute error windows for forensic review."""
    sub = oof_df[
        (oof_df["granularity"] == granularity)
        & (oof_df["target"] == target)
        & (oof_df["horizon_hours"] == horizon_hours)
        & (oof_df["model"] == model)
    ].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["error"] = sub["y_pred"] - sub["y_true"]
    sub["abs_error"] = sub["error"].abs()
    sub["missed_p90"] = sub["y_true"] > sub["p90"] if "p90" in sub.columns else False
    cols = [c for c in ["issue_ts", "target_window_end", "y_true", "y_pred", "p80", "p90", "error", "abs_error", "missed_p90", "er_boarders_at_t"] if c in sub.columns]
    return sub.sort_values("abs_error", ascending=False).head(top_n)[cols].reset_index(drop=True)


def run_exogenous_ablation(
    panel_24h: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    cfg: AppConfig,
    horizon_hours: int = 48,
) -> pd.DataFrame:
    """Compare LightGBM with vs without weather/AQI/epidemiology signals across rolling CV."""
    rows = []
    for target in cfg.enabled_targets:
        if target == "high_acuity_vent" and not bool(panel_24h["has_vent_data"].iloc[0]):
            continue
        for include_exog in (False, True):
            summary_rows, _, _, _ = run_backtest_for_task(
                panel=panel_24h,
                tables=tables,
                cfg=cfg,
                granularity="24h",
                target_name=target,
                horizon_hours=horizon_hours,
                include_exogenous=include_exog,
                include_sarimax=False,
                save_artifacts=False,
            )
            lgb_r = next(r for r in summary_rows if r["model"] == "lightgbm")
            rows.append(
                {
                    "target": target,
                    "horizon_hours": horizon_hours,
                    "variant": "with_exogenous" if include_exog else "internal_only",
                    "mae": round(lgb_r["mae"], 3),
                    "rmse": round(lgb_r["rmse"], 3),
                    "pinball_p80": round(lgb_r["pinball_p80"], 3),
                    "pinball_p90": round(lgb_r["pinball_p90"], 3),
                    "surge_recall": round(lgb_r["surge_recall"], 3),
                }
            )
    return pd.DataFrame(rows)
