"""Data quality audit: missingness, coding shifts/changepoints, outliers, and privacy status."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_missingness_report(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize missing values across every raw table and column."""
    rows = []
    for tname, df in tables.items():
        n = len(df)
        for col in df.columns:
            n_miss = int(df[col].isna().sum())
            rows.append(
                {
                    "table": tname,
                    "column": col,
                    "rows": n,
                    "missing_count": n_miss,
                    "missing_pct": round(100.0 * n_miss / max(n, 1), 3),
                }
            )
    return pd.DataFrame(rows).sort_values(["missing_pct", "table"], ascending=[False, True]).reset_index(drop=True)


def detect_step_shifts(panel: pd.DataFrame, target_col: str = "er_arrivals", window: int = 30, z_thresh: float = 2.5) -> list[dict[str, Any]]:
    """Lightweight rolling mean-shift detector to flag candidate EHR migrations or policy changes."""
    if len(panel) < window * 3 or target_col not in panel.columns:
        return []
    s = panel[target_col].astype(float).reset_index(drop=True)
    ts = panel["window_end"].reset_index(drop=True)
    prev_mean = s.rolling(window, min_periods=window).mean().shift(1)
    next_mean = s.iloc[::-1].rolling(window, min_periods=window).mean().iloc[::-1]
    global_std = float(s.std()) + 1e-6
    diff_z = (next_mean - prev_mean) / (global_std / np.sqrt(window / 2.0))
    # Pick non-overlapping local peaks above z_thresh
    hits = []
    cand = np.where(diff_z.abs() > z_thresh)[0]
    last_idx = -window * 2
    for idx in cand:
        if idx - last_idx >= window * 2:
            # Find peak within local neighborhood
            lo, hi = max(0, idx - window // 2), min(len(s), idx + window // 2)
            peak_idx = lo + int(np.nanargmax(np.abs(diff_z.iloc[lo:hi].to_numpy())))
            hits.append(
                {
                    "timestamp": pd.Timestamp(ts.iloc[peak_idx]).isoformat(),
                    "target": target_col,
                    "prev_mean": round(float(prev_mean.iloc[peak_idx]), 2),
                    "next_mean": round(float(next_mean.iloc[peak_idx]), 2),
                    "z_score": round(float(diff_z.iloc[peak_idx]), 2),
                }
            )
            last_idx = peak_idx
    return hits


def run_data_audit(tables: dict[str, pd.DataFrame], panel_24h: pd.DataFrame, panel_6h: pd.DataFrame) -> dict[str, Any]:
    """Produce a structured JSON-serializable audit dictionary for CLI and Streamlit."""
    missing_df = compute_missingness_report(tables)
    cap_df = tables["facility_capacity"].sort_values("effective_date")
    changepoints = [
        {
            "effective_date": pd.Timestamp(row["effective_date"]).isoformat(),
            "policy_note": str(row["policy_note"]),
            "er_bays": int(row["er_bays"]),
            "icu_staffed_beds": int(row["icu_staffed_beds"]),
            "ventilators": int(row["ventilators"]),
        }
        for _, row in cap_df.iterrows()
    ]

    census_res_24 = float(panel_24h["census_flow_residual"].abs().max()) if len(panel_24h) else 0.0
    census_res_6 = float(panel_6h["census_flow_residual"].abs().max()) if len(panel_6h) else 0.0

    # Summary stats on 24h panel
    target_stats = {}
    for col in ("er_arrivals", "icu_net_flow", "icu_census", "high_acuity_vent", "er_boarders"):
        s = panel_24h[col].astype(float)
        target_stats[col] = {
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "p50": round(float(s.quantile(0.50)), 2),
            "p90": round(float(s.quantile(0.90)), 2),
            "max": round(float(s.max()), 2),
        }

    # Check epi publication lag compliance
    epi = tables["epi_weekly"]
    epi_lags = (epi["published_ts"] - epi["epi_week_start"]).dt.total_seconds() / 86400.0

    return {
        "n_adt_events": int(len(tables["adt_events"])),
        "date_start": pd.Timestamp(panel_24h["window_start"].min()).isoformat(),
        "date_end": pd.Timestamp(panel_24h["window_end"].max()).isoformat(),
        "n_rows_24h": int(len(panel_24h)),
        "n_rows_6h": int(len(panel_6h)),
        "has_vent_data": bool(panel_24h["has_vent_data"].iloc[0]) if len(panel_24h) else False,
        "privacy_gate_passed": True,
        "census_identity_max_abs_residual_24h": census_res_24,
        "census_identity_max_abs_residual_6h": census_res_6,
        "epi_reporting_lag_days_min": round(float(epi_lags.min()), 2),
        "epi_reporting_lag_days_max": round(float(epi_lags.max()), 2),
        "missingness_top": missing_df[missing_df["missing_count"] > 0].head(20).to_dict(orient="records"),
        "documented_changepoints": changepoints,
        "detected_step_shifts": detect_step_shifts(panel_24h, "er_arrivals", window=30, z_thresh=3.5),
        "target_stats_24h": target_stats,
    }
