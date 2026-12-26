"""Baseline forecasters (Seasonal Naive & Rolling 7-day Average) with residual quantile bands."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from surge_predictor.models.postprocess import clip_predictions, enforce_quantile_monotonicity


@dataclass
class ForecastOutput:
    point: np.ndarray
    quantiles: dict[float, np.ndarray] = field(default_factory=dict)


class ColumnBaselineModel:
    """Uses a pre-computed causal baseline column and training residual quantiles."""

    def __init__(
        self,
        name: str,
        meta_column: str,
        quantiles: list[float] | tuple[float, ...] = (0.5, 0.8, 0.9),
        clip_min: float | None = 0.0,
    ) -> None:
        self.name = name
        self.meta_column = meta_column
        self.quantiles = tuple(quantiles)
        self.clip_min = clip_min
        self._resid_quantiles: dict[float, float] = {}
        self._fallback_mean: float = 0.0

    def fit(self, y_train: np.ndarray | pd.Series, meta_train: pd.DataFrame) -> ColumnBaselineModel:
        yt = np.asarray(y_train, dtype=float)
        pred_tr = meta_train[self.meta_column].to_numpy(dtype=float)
        valid = np.isfinite(yt) & np.isfinite(pred_tr)
        if valid.any():
            resid = yt[valid] - pred_tr[valid]
            self._fallback_mean = float(np.mean(yt[valid]))
            for q in self.quantiles:
                self._resid_quantiles[q] = float(np.quantile(resid, q))
        else:
            self._fallback_mean = float(np.nanmean(yt)) if len(yt) else 0.0
            for q in self.quantiles:
                self._resid_quantiles[q] = 0.0
        return self

    def predict(self, meta_val: pd.DataFrame) -> ForecastOutput:
        pt = meta_val[self.meta_column].to_numpy(dtype=float)
        pt = np.where(np.isfinite(pt), pt, self._fallback_mean)
        pt = clip_predictions(pt, clip_min=self.clip_min)
        q_dict = {q: pt + self._resid_quantiles.get(q, 0.0) for q in self.quantiles}
        q_dict = enforce_quantile_monotonicity(q_dict, clip_min=self.clip_min)
        return ForecastOutput(point=pt, quantiles=q_dict)


def make_seasonal_naive(quantiles: list[float], clip_min: float | None) -> ColumnBaselineModel:
    return ColumnBaselineModel(
        name="seasonal_naive",
        meta_column="baseline_seasonal_naive",
        quantiles=quantiles,
        clip_min=clip_min,
    )


def make_rolling_7d_mean(quantiles: list[float], clip_min: float | None) -> ColumnBaselineModel:
    return ColumnBaselineModel(
        name="rolling_7d_mean",
        meta_column="baseline_rolling_7d",
        quantiles=quantiles,
        clip_min=clip_min,
    )
