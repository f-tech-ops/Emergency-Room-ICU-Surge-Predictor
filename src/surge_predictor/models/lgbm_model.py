"""Direct LightGBM point (Poisson/Tweedie/Huber) & quantile (Q50/Q80/Q90) forecaster."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from surge_predictor.models.baselines import ForecastOutput
from surge_predictor.models.postprocess import clip_predictions, enforce_quantile_monotonicity


def compute_sample_weights(
    issue_ts: pd.Series,
    y_train: np.ndarray,
    recency_half_life_days: float = 365.0,
    surge_quantile: float = 0.90,
    surge_boost: float = 1.25,
) -> np.ndarray:
    """Combine exponential recency decay with mild upper-tail surge weighting."""
    ts = pd.to_datetime(issue_ts, utc=True)
    age_days = (ts.max() - ts).dt.total_seconds().to_numpy() / 86400.0
    if recency_half_life_days and recency_half_life_days > 0:
        w = np.power(0.5, age_days / recency_half_life_days)
    else:
        w = np.ones(len(ts), dtype=float)

    if surge_boost > 1.0 and len(y_train) >= 30:
        thresh = float(np.nanquantile(y_train, surge_quantile))
        w = np.where(y_train >= thresh, w * surge_boost, w)

    # Normalize mean weight to 1.0 for optimizer stability
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 0 else np.ones(len(ts), dtype=float)


class LightGBMForecaster:
    """Trains one point model plus one quantile model per requested quantile level."""

    def __init__(
        self,
        point_objective: str = "poisson",
        tweedie_variance_power: float | None = 1.3,
        quantiles: list[float] | tuple[float, ...] = (0.5, 0.8, 0.9),
        clip_min: float | None = 0.0,
        lgbm_params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 40,
        recency_half_life_days: float = 365.0,
        surge_sample_weight_boost: float = 1.25,
    ) -> None:
        self.name = "lightgbm"
        self.point_objective = point_objective
        self.tweedie_variance_power = tweedie_variance_power
        self.quantiles = tuple(sorted(quantiles))
        self.clip_min = clip_min
        self.lgbm_params = dict(lgbm_params or {})
        self.early_stopping_rounds = early_stopping_rounds
        self.recency_half_life_days = recency_half_life_days
        self.surge_sample_weight_boost = surge_sample_weight_boost

        self.feature_columns: list[str] = []
        self.point_model: lgb.LGBMRegressor | None = None
        self.quantile_models: dict[float, lgb.LGBMRegressor] = {}

    def _base_params(self) -> dict[str, Any]:
        params = {
            "n_estimators": 500,
            "learning_rate": 0.04,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.2,
            "reg_lambda": 1.0,
            "n_jobs": -1,
            "random_state": 42,
            "verbose": -1,
        }
        params.update(self.lgbm_params)
        return params

    def _fit_single(
        self,
        X_fit: pd.DataFrame,
        y_fit: np.ndarray,
        w_fit: np.ndarray,
        X_es: pd.DataFrame | None,
        y_es: np.ndarray | None,
        objective: str,
        extra: dict[str, Any],
    ) -> lgb.LGBMRegressor:
        params = self._base_params()
        params["objective"] = objective
        params.update(extra)
        model = lgb.LGBMRegressor(**params)
        if X_es is not None and y_es is not None and len(X_es) >= 20:
            model.fit(
                X_fit,
                y_fit,
                sample_weight=w_fit,
                eval_X=X_es,
                eval_y=y_es,
                callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
            )
        else:
            model.fit(X_fit, y_fit, sample_weight=w_fit)
        return model

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        issue_ts_train: pd.Series,
        use_internal_early_stopping: bool = True,
    ) -> LightGBMForecaster:
        self.feature_columns = list(X_train.columns)
        X = X_train.reset_index(drop=True)
        y = np.asarray(y_train, dtype=float)
        w = compute_sample_weights(
            issue_ts_train.reset_index(drop=True),
            y,
            recency_half_life_days=self.recency_half_life_days,
            surge_boost=self.surge_sample_weight_boost,
        )

        # Chronological internal split (last 15% of training fold) for leak-free early stopping
        if use_internal_early_stopping and len(X) >= 180:
            split_idx = int(len(X) * 0.85)
            X_fit, X_es = X.iloc[:split_idx], X.iloc[split_idx:]
            y_fit, y_es = y[:split_idx], y[split_idx:]
            w_fit = w[:split_idx]
        else:
            X_fit, y_fit, w_fit = X, y, w
            X_es, y_es = None, None

        point_extra: dict[str, Any] = {}
        if self.point_objective == "tweedie" and self.tweedie_variance_power is not None:
            point_extra["tweedie_variance_power"] = self.tweedie_variance_power
        if self.point_objective in ("poisson", "tweedie"):
            # Guard against strictly negative targets if misconfigured
            y_fit_pt = np.maximum(y_fit, 0.0)
            y_es_pt = np.maximum(y_es, 0.0) if y_es is not None else None
        else:
            y_fit_pt, y_es_pt = y_fit, y_es

        self.point_model = self._fit_single(
            X_fit, y_fit_pt, w_fit, X_es, y_es_pt, objective=self.point_objective, extra=point_extra
        )

        self.quantile_models = {}
        for q in self.quantiles:
            # For quantile regression use unweighted or mild recency weights (preserves calibration!)
            w_q = compute_sample_weights(
                issue_ts_train.reset_index(drop=True),
                y,
                recency_half_life_days=self.recency_half_life_days,
                surge_boost=1.0,
            )
            w_q_fit = w_q[: len(X_fit)]
            self.quantile_models[q] = self._fit_single(
                X_fit,
                y_fit,
                w_q_fit,
                X_es,
                y_es,
                objective="quantile",
                extra={"alpha": float(q)},
            )
        return self

    def predict(self, X_val: pd.DataFrame) -> ForecastOutput:
        if self.point_model is None:
            raise RuntimeError("LightGBMForecaster must be fitted before calling predict().")
        X = X_val[self.feature_columns]
        pt = clip_predictions(self.point_model.predict(X), clip_min=self.clip_min)
        q_raw = {q: m.predict(X) for q, m in self.quantile_models.items()}
        q_clean = enforce_quantile_monotonicity(q_raw, clip_min=self.clip_min)
        return ForecastOutput(point=pt, quantiles=q_clean)
