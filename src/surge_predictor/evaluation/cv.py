"""Rolling / expanding-window time-series cross-validation with strict purge gap >= horizon."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CVFold:
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_issue_end: pd.Timestamp
    train_label_max_end: pd.Timestamp
    val_issue_start: pd.Timestamp
    val_issue_end: pd.Timestamp
    purge_gap_hours: float


def build_rolling_cv_folds(
    issue_ts: pd.Series,
    target_window_end: pd.Series,
    horizon_hours: int,
    n_splits: int = 5,
    mode: str = "expanding",
    val_window_days: int = 60,
    min_train_days: int = 450,
    rolling_train_days: int = 730,
) -> list[CVFold]:
    """Create chronologically ordered CV folds with strict purge gap ``>= horizon_hours``.

    Guarantee: for every training index ``i`` and validation index ``j``:
        ``target_window_end[i] <= issue_ts[j]``
    so no training label overlaps the validation forecast-issue period.
    """
    iss = pd.to_datetime(issue_ts, utc=True).reset_index(drop=True)
    tgt = pd.to_datetime(target_window_end, utc=True).reset_index(drop=True)
    max_ts = iss.max()
    val_delta = pd.Timedelta(days=val_window_days)
    min_train_ts = iss.min() + pd.Timedelta(days=min_train_days)

    # Walk backward from the end to carve contiguous non-overlapping validation blocks
    blocks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cur_end = max_ts + pd.Timedelta(seconds=1)
    for _ in range(n_splits):
        cur_start = cur_end - val_delta
        if cur_start <= min_train_ts:
            break
        blocks.append((cur_start, cur_end))
        cur_end = cur_start
    blocks.reverse()

    if not blocks:
        raise ValueError(
            "Insufficient data length to build even one purged rolling CV fold. "
            f"Try reducing min_train_days ({min_train_days}) or val_window_days ({val_window_days})."
        )

    folds: list[CVFold] = []
    for k, (val_start, val_end) in enumerate(blocks):
        val_mask = (iss >= val_start) & (iss < val_end)
        # Strict purge: label end MUST be <= validation start so labels never leak into val
        train_mask = tgt <= val_start
        if mode == "rolling":
            train_start = val_start - pd.Timedelta(days=rolling_train_days)
            train_mask &= iss >= train_start

        train_idx = np.where(train_mask.to_numpy())[0]
        val_idx = np.where(val_mask.to_numpy())[0]
        if len(train_idx) == 0 or len(val_idx) == 0:
            continue

        tr_iss_end = pd.Timestamp(iss.iloc[train_idx].max())
        tr_lbl_end = pd.Timestamp(tgt.iloc[train_idx].max())
        vl_iss_start = pd.Timestamp(iss.iloc[val_idx].min())
        vl_iss_end = pd.Timestamp(iss.iloc[val_idx].max())
        gap_h = (vl_iss_start - tr_iss_end).total_seconds() / 3600.0
        if gap_h < horizon_hours - 1e-6:
            raise AssertionError(
                f"Purge gap violation in fold {k}: gap={gap_h:.2f}h < horizon={horizon_hours}h"
            )

        folds.append(
            CVFold(
                fold=k,
                train_idx=train_idx,
                val_idx=val_idx,
                train_issue_end=tr_iss_end,
                train_label_max_end=tr_lbl_end,
                val_issue_start=vl_iss_start,
                val_issue_end=vl_iss_end,
                purge_gap_hours=round(gap_h, 2),
            )
        )

    return folds
