"""Optional SARIMAX statistical benchmark and inverse-error ensemble helper."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from surge_predictor.models.baselines import ForecastOutput
from surge_predictor.models.postprocess import clip_predictions, enforce_quantile_monotonicity

SARIMAX_EXOG_CANDIDATES = (
    "cal_is_weekend",
    "cal_is_holiday",
    "cal_is_holiday_rebound",
    "cal_event_scale",
    "wx_fc_heat_index",
    "wx_obs_heat_index",
    "epi_flu_positivity",
    "aqi_lag_48h",
)


class SARIMAXForecaster:
    """Compact SARIMAX benchmark with exogenous regressors and analytical Gaussian quantiles."""

    def __init__(
        self,
        granularity: str = "24h",
        horizon_hours: int = 24,
        quantiles: list[float] | tuple[float, ...] = (0.5, 0.8, 0.9),
        clip_min: float | None = 0.0,
    ) -> None:
        self.name = "sarimax"
        self.granularity = granularity
        self.horizon_hours = horizon_hours
        self.step_h = 24 if granularity == "24h" else 6
        self.horizon_steps = max(1, horizon_hours // self.step_h)
        self.quantiles = tuple(sorted(quantiles))
        self.clip_min = clip_min
        self._exog_cols: list[str] = []
        self._resid_quantiles: dict[float, float] = {}
        self._fallback_mean: float = 0.0
        self._fit_res = None

    def _select_exog(self, X: pd.DataFrame) -> pd.DataFrame | None:
        cols = [c for c in SARIMAX_EXOG_CANDIDATES if c in X.columns]
        if not cols:
            return None
        exog = X[cols].astype(float).ffill().bfill().fillna(0.0)
        return exog

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray | pd.Series) -> SARIMAXForecaster:
        y = pd.Series(np.asarray(y_train, dtype=float)).ffill().bfill().fillna(0.0)
        self._fallback_mean = float(y.mean())
        # Cap history length for fast fitting on 6h series
        max_hist = 420 if self.granularity == "24h" else 560
        y_tail = y.iloc[-max_hist:].reset_index(drop=True)
        exog_all = self._select_exog(X_train)
        exog_tail = exog_all.iloc[-max_hist:].reset_index(drop=True) if exog_all is not None else None
        self._exog_cols = list(exog_tail.columns) if exog_tail is not None else []

        seasonal_period = 7 if self.granularity == "24h" else 28
        order = (1, 0, 1)
        seasonal_order = (1, 0, 0, seasonal_period) if self.granularity == "24h" else (0, 0, 0, 0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mod = SARIMAX(
                    y_tail,
                    exog=exog_tail,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self._fit_res = mod.fit(disp=False, maxiter=60)
                resid = np.asarray(self._fit_res.resid, dtype=float)
                resid = resid[np.isfinite(resid)]
                if len(resid) > 20:
                    for q in self.quantiles:
                        self._resid_quantiles[q] = float(np.quantile(resid, q))
                else:
                    for q in self.quantiles:
                        self._resid_quantiles[q] = 0.0
            except Exception:
                self._fit_res = None
                for q in self.quantiles:
                    self._resid_quantiles[q] = 0.0
        return self

    def predict(self, X_val: pd.DataFrame) -> ForecastOutput:
        n = len(X_val)
        if self._fit_res is None:
            pt = np.full(n, self._fallback_mean, dtype=float)
        else:
            exog_val = None
            if self._exog_cols:
                exog_val = X_val[self._exog_cols].astype(float).ffill().bfill().fillna(0.0).reset_index(drop=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    fc = self._fit_res.get_forecast(steps=n, exog=exog_val)
                    pt = np.asarray(fc.predicted_mean, dtype=float)
                    if not np.all(np.isfinite(pt)):
                        pt = np.where(np.isfinite(pt), pt, self._fallback_mean)
                except Exception:
                    pt = np.full(n, self._fallback_mean, dtype=float)

        pt = clip_predictions(pt, clip_min=self.clip_min)
        q_dict = {q: pt + self._resid_quantiles.get(q, 0.0) for q in self.quantiles}
        q_dict = enforce_quantile_monotonicity(q_dict, clip_min=self.clip_min)
        return ForecastOutput(point=pt, quantiles=q_dict)


def blend_forecasts(
    primary: ForecastOutput,
    secondary: ForecastOutput,
    w_primary: float = 0.80,
    clip_min: float | None = None,
) -> ForecastOutput:
    """Convex combination of two ForecastOutput objects (weights tuned on inner validation)."""
    w1 = float(np.clip(w_primary, 0.0, 1.0))
    w2 = 1.0 - w1
    pt = clip_predictions(w1 * primary.point + w2 * secondary.point, clip_min=clip_min)
    shared_q = sorted(set(primary.quantiles) & set(secondary.quantiles))
    q_blend = {q: w1 * primary.quantiles[q] + w2 * secondary.quantiles[q] for q in shared_q}
    q_blend = enforce_quantile_monotonicity(q_blend, clip_min=clip_min)
    return ForecastOutput(point=pt, quantiles=q_blend)
