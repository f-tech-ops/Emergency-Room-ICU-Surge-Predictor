"""Feature drift (PSI & KS-test) and residual/coverage drift monitoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from surge_predictor.config import DriftConfig


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index comparing current distribution to training reference."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_hist / max(ref_hist.sum(), 1), eps, None)
    cur_pct = np.clip(cur_hist / max(cur_hist.sum(), 1), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_feature_drift(
    reference_X: pd.DataFrame,
    recent_X: pd.DataFrame,
    cfg: DriftConfig,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute PSI and two-sample KS-test across monitored feature columns."""
    cols = columns or [c for c in reference_X.columns if c in recent_X.columns]
    rows = []
    for col in cols:
        ref = reference_X[col].to_numpy(dtype=float)
        cur = recent_X[col].to_numpy(dtype=float)
        ref_clean = ref[np.isfinite(ref)]
        cur_clean = cur[np.isfinite(cur)]
        if len(ref_clean) < 20 or len(cur_clean) < 10:
            continue
        psi_val = compute_psi(ref_clean, cur_clean)
        ks_stat, ks_p = ks_2samp(ref_clean, cur_clean)
        if psi_val >= cfg.psi_drift:
            status = "Drift"
        elif psi_val >= cfg.psi_watch or ks_p < cfg.ks_alpha:
            status = "Watch"
        else:
            status = "Stable"
        rows.append(
            {
                "feature": col,
                "ref_mean": round(float(np.mean(ref_clean)), 3),
                "recent_mean": round(float(np.mean(cur_clean)), 3),
                "psi": round(psi_val, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 5),
                "status": status,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["feature", "ref_mean", "recent_mean", "psi", "ks_stat", "ks_pvalue", "status"])
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def compute_residual_drift(
    oof_df: pd.DataFrame,
    granularity: str,
    target: str,
    horizon_hours: int,
    reference_mae: float,
    cfg: DriftConfig,
) -> dict[str, Any]:
    """Compare most recent validation window residuals & coverage against reference backtest baseline."""
    sub = oof_df[
        (oof_df["granularity"] == granularity)
        & (oof_df["target"] == target)
        & (oof_df["horizon_hours"] == horizon_hours)
        & (oof_df["model"] == "lightgbm")
    ].sort_values("target_window_end")
    if sub.empty:
        return {"status": "Insufficient Data", "retrain_recommended": False}

    recent_cutoff = pd.to_datetime(sub["target_window_end"], utc=True).max() - pd.Timedelta(days=cfg.recent_days)
    recent = sub[pd.to_datetime(sub["target_window_end"], utc=True) >= recent_cutoff]
    if len(recent) < 10:
        recent = sub.tail(min(len(sub), 30))

    resid = (recent["y_pred"] - recent["y_true"]).to_numpy(dtype=float)
    recent_mae = float(np.mean(np.abs(resid)))
    mae_ratio = recent_mae / max(reference_mae, 1e-6)
    bias = float(np.mean(resid))
    bias_se = float(np.std(resid) / np.sqrt(max(len(resid), 1))) + 1e-6
    bias_z = abs(bias) / bias_se

    cov_p80 = float(np.mean(recent["y_true"] <= recent["p80"])) if "p80" in recent.columns else float("nan")
    cov_p90 = float(np.mean(recent["y_true"] <= recent["p90"])) if "p90" in recent.columns else float("nan")

    reasons: list[str] = []
    if mae_ratio >= cfg.residual_mae_ratio_alert:
        reasons.append(f"Recent MAE is {mae_ratio:.2f}x reference backtest MAE")
    if bias_z >= cfg.bias_z_alert:
        direction = "over-predicting" if bias > 0 else "under-predicting"
        reasons.append(f"Systematic bias shift ({direction}, z={bias_z:.2f})")
    if np.isfinite(cov_p90) and cov_p90 < cfg.coverage_p90_min:
        reasons.append(f"P90 under-coverage ({cov_p90:.1%} < {cfg.coverage_p90_min:.0%})")
    if np.isfinite(cov_p80) and cov_p80 < cfg.coverage_p80_min:
        reasons.append(f"P80 under-coverage ({cov_p80:.1%} < {cfg.coverage_p80_min:.0%})")

    retrain = len(reasons) > 0
    status = "Drift" if (mae_ratio >= cfg.residual_mae_ratio_alert or (np.isfinite(cov_p90) and cov_p90 < cfg.coverage_p90_min)) else ("Watch" if retrain else "Stable")

    return {
        "granularity": granularity,
        "target": target,
        "horizon_hours": horizon_hours,
        "n_recent": int(len(recent)),
        "reference_mae": round(float(reference_mae), 3),
        "recent_mae": round(recent_mae, 3),
        "mae_ratio": round(mae_ratio, 3),
        "recent_bias": round(bias, 3),
        "bias_z": round(bias_z, 3),
        "recent_coverage_p80": round(cov_p80, 4) if np.isfinite(cov_p80) else None,
        "recent_coverage_p90": round(cov_p90, 4) if np.isfinite(cov_p90) else None,
        "status": status,
        "retrain_recommended": retrain,
        "reasons": reasons or ["Recent residuals and interval coverage are well calibrated."],
        "recommendation": (
            "Consider retraining with a shorter recency window or reviewing recent policy/EHR shifts."
            if retrain
            else "No retraining trigger fired."
        ),
    }
