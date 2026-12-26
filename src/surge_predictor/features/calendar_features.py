"""Calendar, holiday proximity, local event, and cyclical encodings (deterministic)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _compute_holiday_distances(dates: pd.DatetimeIndex, is_holiday: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute days to next holiday and days since previous holiday for each calendar date."""
    n = len(dates)
    hol_idx = np.where(is_holiday == 1)[0]
    days_to_next = np.full(n, 30.0, dtype=float)
    days_since_prev = np.full(n, 30.0, dtype=float)
    if len(hol_idx) == 0:
        return days_to_next, days_since_prev

    pos = np.searchsorted(hol_idx, np.arange(n), side="left")
    has_next = pos < len(hol_idx)
    days_to_next[has_next] = np.clip(hol_idx[pos[has_next]] - np.arange(n)[has_next], 0, 60)

    prev_pos = np.searchsorted(hol_idx, np.arange(n), side="right") - 1
    has_prev = prev_pos >= 0
    days_since_prev[has_prev] = np.clip(np.arange(n)[has_prev] - hol_idx[prev_pos[has_prev]], 0, 60)
    return days_to_next, days_since_prev


def build_calendar_features(
    target_ts: pd.DatetimeIndex,
    calendar_events: pd.DataFrame,
    prefix: str = "cal_",
) -> pd.DataFrame:
    """Compute deterministic calendar & event features aligned to target window end ``t + h``."""
    cal = calendar_events.copy().sort_values("date").reset_index(drop=True)
    cal["date_day"] = pd.to_datetime(cal["date"], utc=True).dt.floor("D")
    d_next, d_prev = _compute_holiday_distances(
        pd.DatetimeIndex(cal["date_day"]),
        cal["is_holiday"].to_numpy(),
    )
    cal["days_to_next_holiday"] = d_next
    cal["days_since_last_holiday"] = d_prev
    cal["is_holiday_rebound"] = (d_prev == 1).astype(int)
    cal_lookup = cal.set_index("date_day")

    # Map each target_ts (use target window midpoint/start date for daily holiday alignment)
    target_day = target_ts.floor("D")
    # If target_ts is exact midnight (e.g. window_end of daily panel), use the day ending at target_ts
    adj_day = pd.DatetimeIndex(
        np.where(target_ts.hour == 0, (target_ts - pd.Timedelta(seconds=1)).floor("D"), target_day),
        tz="UTC",
    )
    joined = cal_lookup.reindex(adj_day)

    dow = adj_day.dayofweek.to_numpy().astype(float)
    doy = adj_day.dayofyear.to_numpy().astype(float)
    hour = target_ts.hour.to_numpy().astype(float)

    feats = pd.DataFrame(
        {
            f"{prefix}dow": dow,
            f"{prefix}is_weekend": (dow >= 5).astype(float),
            f"{prefix}is_monday": (dow == 0).astype(float),
            f"{prefix}sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
            f"{prefix}cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
            f"{prefix}sin_dow": np.sin(2.0 * np.pi * dow / 7.0),
            f"{prefix}cos_dow": np.cos(2.0 * np.pi * dow / 7.0),
            f"{prefix}sin_hour": np.sin(2.0 * np.pi * hour / 24.0),
            f"{prefix}cos_hour": np.cos(2.0 * np.pi * hour / 24.0),
            f"{prefix}is_holiday": joined["is_holiday"].fillna(0).to_numpy(dtype=float),
            f"{prefix}is_holiday_rebound": joined["is_holiday_rebound"].fillna(0).to_numpy(dtype=float),
            f"{prefix}days_to_next_holiday": joined["days_to_next_holiday"].fillna(30).to_numpy(dtype=float),
            f"{prefix}days_since_last_holiday": joined["days_since_last_holiday"].fillna(30).to_numpy(dtype=float),
            f"{prefix}is_payday": joined["is_payday"].fillna(0).to_numpy(dtype=float),
            f"{prefix}is_school_term": joined["is_school_term"].fillna(0).to_numpy(dtype=float),
            f"{prefix}event_scale": joined["event_scale"].fillna(0).to_numpy(dtype=float),
            f"{prefix}transit_disruption": joined["transit_disruption_flag"].fillna(0).to_numpy(dtype=float),
        }
    )
    return feats
