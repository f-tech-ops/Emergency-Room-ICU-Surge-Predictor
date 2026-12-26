"""Post-processing: quantile monotonicity enforcement, clipping, and ICU census reconstruction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def enforce_quantile_monotonicity(
    quantiles: dict[float, np.ndarray],
    clip_min: float | None = None,
) -> dict[float, np.ndarray]:
    """Sort quantile predictions row-wise so ``P50 <= P80 <= P90`` (eliminates crossing)."""
    keys = sorted(quantiles.keys())
    if not keys:
        return {}
    mat = np.column_stack([np.asarray(quantiles[k], dtype=float) for k in keys])
    mat = np.sort(mat, axis=1)
    if clip_min is not None:
        mat = np.maximum(mat, clip_min)
    return {k: mat[:, idx] for idx, k in enumerate(keys)}


def clip_predictions(arr: np.ndarray, clip_min: float | None = None, clip_max: float | None = None) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if clip_min is not None:
        out = np.maximum(out, clip_min)
    if clip_max is not None:
        out = np.minimum(out, clip_max)
    return out


def reconstruct_icu_census(
    census_at_t: np.ndarray | pd.Series,
    net_flow_preds: dict[int, np.ndarray],
    staffed_beds: np.ndarray | pd.Series,
    horizon_hours: int,
    granularity: str = "24h",
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct projected ICU census and occupancy rate from signed net-flow predictions.

    For the 24h daily panel:
    - 24h horizon adds ``net_flow_hat[24h]``
    - 48h horizon adds ``net_flow_hat[24h] + net_flow_hat[48h]``
    - 72h horizon adds ``net_flow_hat[24h] + net_flow_hat[48h] + net_flow_hat[72h]``
    For the 6h panel, sums all available intermediate 24h steps (scaled by 4 windows/day if sparse).
    """
    base = np.asarray(census_at_t, dtype=float)
    beds = np.maximum(np.asarray(staffed_beds, dtype=float), 1.0)
    avail = sorted(h for h in net_flow_preds if h <= horizon_hours)
    if not avail:
        census_hat = np.clip(base, 0.0, beds)
        return census_hat, census_hat / beds

    if granularity == "24h":
        cum_flow = np.zeros_like(base)
        for h in avail:
            cum_flow = cum_flow + np.asarray(net_flow_preds[h], dtype=float)
    else:
        # Each 24h/48h/72h step on the 6h panel predicts one 6h slot; estimate cumulative flow
        # by scaling average slot flow across the horizon_hours / 6 slots.
        slot_vals = np.column_stack([np.asarray(net_flow_preds[h], dtype=float) for h in avail])
        avg_slot_flow = np.mean(slot_vals, axis=1)
        cum_flow = avg_slot_flow * (horizon_hours / 6.0)

    census_hat = np.clip(base + cum_flow, 0.0, beds * 1.15)
    occ_rate = census_hat / beds
    return census_hat, occ_rate
