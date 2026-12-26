"""Tests for quantile monotonicity, census reconstruction, metrics, and LightGBM forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd

from surge_predictor.evaluation.metrics import (
    asymmetric_cost,
    empirical_coverage,
    evaluate_predictions,
    pinball_loss,
    surge_detection_metrics,
)
from surge_predictor.models.lgbm_model import LightGBMForecaster
from surge_predictor.models.postprocess import enforce_quantile_monotonicity, reconstruct_icu_census


def test_quantile_monotonicity_fixes_crossing():
    raw = {
        0.5: np.array([15.0, 2.0]),
        0.8: np.array([10.0, 8.0]),
        0.9: np.array([12.0, -3.0]),
    }
    clean = enforce_quantile_monotonicity(raw, clip_min=0.0)
    assert np.all(clean[0.5] <= clean[0.8])
    assert np.all(clean[0.8] <= clean[0.9])
    assert np.all(clean[0.5] >= 0.0)


def test_reconstruct_icu_census_cumulative():
    census_t = np.array([25.0, 30.0])
    beds = np.array([40.0, 40.0])
    nf = {24: np.array([3.0, -2.0]), 48: np.array([2.0, 4.0]), 72: np.array([1.0, 1.0])}
    c48, occ48 = reconstruct_icu_census(census_t, nf, beds, horizon_hours=48, granularity="24h")
    np.testing.assert_allclose(c48, np.array([30.0, 32.0]))
    np.testing.assert_allclose(occ48, np.array([0.75, 0.80]))


def test_metrics_asymmetric_and_surge():
    yt = np.array([10.0, 12.0, 25.0, 30.0])
    yp_under = np.array([8.0, 10.0, 20.0, 25.0])
    yp_over = np.array([12.0, 14.0, 30.0, 35.0])
    assert asymmetric_cost(yt, yp_under, 3.0, 1.0) > asymmetric_cost(yt, yp_over, 3.0, 1.0)
    assert pinball_loss(yt, yp_over, 0.9) >= 0.0
    assert empirical_coverage(yt, yp_over) == 1.0
    sm = surge_detection_metrics(yt, yp_over, surge_threshold=24.0)
    assert sm["surge_recall"] == 1.0
    res = evaluate_predictions(yt, yp_over, {0.8: yp_over, 0.9: yp_over + 2}, surge_threshold=24.0)
    assert "pinball_p90" in res and "coverage_p80" in res


def test_lgbm_forecaster_fit_predict_smoke():
    rng = np.random.default_rng(0)
    n = 240
    ts = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    X = pd.DataFrame({"x1": rng.normal(0, 1, n), "x2": rng.uniform(0, 10, n)})
    y = np.maximum(0.0, 50 + 5 * X["x1"] + 2 * X["x2"] + rng.normal(0, 2, n))

    model = LightGBMForecaster(
        point_objective="poisson",
        quantiles=(0.5, 0.8, 0.9),
        clip_min=0.0,
        lgbm_params={"n_estimators": 40, "num_leaves": 15, "min_child_samples": 10},
    ).fit(X.iloc[:200], y[:200], pd.Series(ts[:200]))

    pred = model.predict(X.iloc[200:])
    assert len(pred.point) == 40
    assert np.all(pred.point >= 0.0)
    assert np.all(pred.quantiles[0.5] <= pred.quantiles[0.8])
    assert np.all(pred.quantiles[0.8] <= pred.quantiles[0.9])
