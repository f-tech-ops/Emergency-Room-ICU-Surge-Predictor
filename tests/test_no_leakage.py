"""Strict leakage guard tests: future perturbation, forecast vintages, and epi reporting delay."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from surge_predictor.config import load_synthetic_config
from surge_predictor.data.panel import build_panel
from surge_predictor.data.synthetic import generate_synthetic_dataset
from surge_predictor.features.builder import build_supervised_dataset


@pytest.fixture(scope="module")
def data_bundle():
    cfg = load_synthetic_config("configs/synthetic.yaml")
    cfg.n_days = 150
    tables = generate_synthetic_dataset(cfg)
    p24 = build_panel(tables, granularity="24h")
    p6 = build_panel(tables, granularity="6h")
    return tables, p24, p6


@pytest.mark.parametrize("granularity,horizon", [("24h", 24), ("24h", 48), ("24h", 72), ("6h", 24), ("6h", 48)])
def test_future_perturbation_does_not_leak(data_bundle, granularity, horizon):
    tables, p24, p6 = data_bundle
    panel = p24 if granularity == "24h" else p6

    ds_orig = build_supervised_dataset(
        panel=panel,
        tables=tables,
        target_name="er_arrivals",
        horizon_hours=horizon,
        granularity=granularity,
    )

    # Pick an issue timestamp roughly two-thirds through the panel
    probe_idx = len(ds_orig.meta) // 2
    probe_issue_ts = pd.Timestamp(ds_orig.meta.loc[probe_idx, "issue_ts"])

    # Corrupt EVERYTHING strictly AFTER probe_issue_ts in panel, weather_actuals, forecast vintages, AQI, and epi
    panel_bad = panel.copy()
    fut_p = panel_bad["window_end"] > probe_issue_ts
    for col in ("er_arrivals", "icu_net_flow", "icu_census", "high_acuity_vent", "er_boarders", "boarding_hours_mean"):
        panel_bad.loc[fut_p, col] = 99999.0

    tables_bad = {k: v.copy() for k, v in tables.items()}
    wa = tables_bad["weather_actuals"]
    wa.loc[wa["observed_ts"] > probe_issue_ts, ["temp_c", "apparent_heat_index", "pressure_hpa"]] = 999.0

    wf = tables_bad["weather_forecasts"]
    wf.loc[wf["issue_ts"] > probe_issue_ts, ["temp_c", "apparent_heat_index", "pressure_hpa"]] = -888.0

    aq = tables_bad["air_quality"]
    aq.loc[aq["available_ts"] > probe_issue_ts, ["aqi", "pm25", "pm10"]] = 777.0

    ep = tables_bad["epi_weekly"]
    ep.loc[ep["published_ts"] > probe_issue_ts, ["flu_positivity_rate", "wastewater_index"]] = 0.99

    ds_bad = build_supervised_dataset(
        panel=panel_bad,
        tables=tables_bad,
        target_name="er_arrivals",
        horizon_hours=horizon,
        granularity=granularity,
    )

    # Feature vector at probe_issue_ts MUST be bit-for-bit identical!
    row_orig = ds_orig.X.loc[probe_idx].to_numpy(dtype=float)
    row_bad = ds_bad.X.loc[probe_idx].to_numpy(dtype=float)
    np.testing.assert_allclose(row_orig, row_bad, rtol=0.0, atol=0.0, equal_nan=True)


def test_epi_publication_delay_positive(data_bundle):
    tables, _, _ = data_bundle
    epi = tables["epi_weekly"]
    delays = (epi["published_ts"] - epi["epi_week_start"]).dt.total_seconds() / 86400.0
    assert (delays >= 5.0).all()
