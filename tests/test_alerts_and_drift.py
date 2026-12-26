"""Tests for Normal/Watch/Surge alert tier rules and PSI/residual drift monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from surge_predictor.config import AlertsConfig, DriftConfig
from surge_predictor.decision.alerts import build_context_flags, evaluate_alert_tier
from surge_predictor.decision.drift import (
    compute_feature_drift,
    compute_psi,
    compute_residual_drift,
)


def test_alert_tier_escalation():
    cfg = AlertsConfig()
    d_norm = evaluate_alert_tier(cfg, icu_occ_p80=0.65, icu_occ_p90=0.72, er_boarders_at_t=4)
    assert d_norm.tier == "Normal"

    d_watch = evaluate_alert_tier(cfg, icu_occ_p80=0.82, icu_occ_p90=0.88, er_boarders_at_t=6)
    assert d_watch.tier == "Watch"

    d_surge = evaluate_alert_tier(cfg, icu_occ_p80=0.92, icu_occ_p90=1.02, er_boarders_at_t=20)
    assert d_surge.tier == "Surge"
    assert any("boarders" in r.lower() for r in d_surge.reasons)

    flags = build_context_flags({"wx_heatwave_flag": 1, "aqi_spike_flag_72h": 1, "aqi_max_72h": 140})
    assert len(flags) == 2


def test_psi_and_feature_drift_detection():
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, 500)
    same = rng.normal(0, 1, 200)
    shifted = rng.normal(2.2, 1.2, 200)
    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) > 0.25

    df_ref = pd.DataFrame({"stable_f": ref, "drifted_f": ref})
    df_cur = pd.DataFrame({"stable_f": same, "drifted_f": shifted})
    res = compute_feature_drift(df_ref, df_cur, DriftConfig())
    status_map = dict(zip(res["feature"], res["status"], strict=True))
    assert status_map["stable_f"] == "Stable"
    assert status_map["drifted_f"] == "Drift"


def test_residual_drift_triggers_retrain():
    ts = pd.date_range("2025-01-01", periods=40, freq="D", tz="UTC")
    oof = pd.DataFrame(
        {
            "granularity": "24h",
            "target": "er_arrivals",
            "horizon_hours": 48,
            "model": "lightgbm",
            "target_window_end": ts,
            "y_true": np.full(40, 250.0),
            "y_pred": np.full(40, 200.0),
            "p80": np.full(40, 215.0),
            "p90": np.full(40, 225.0),
        }
    )
    report = compute_residual_drift(oof, "24h", "er_arrivals", 48, reference_mae=10.0, cfg=DriftConfig())
    assert report["status"] == "Drift"
    assert report["retrain_recommended"] is True
