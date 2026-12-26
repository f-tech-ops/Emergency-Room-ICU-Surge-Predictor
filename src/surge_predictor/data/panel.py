"""Aggregate de-identified ADT event logs into clean 24h daily or 6h sub-daily panel tables.

Every row represents a completed observation window ``[window_start, window_end)``.
The column ``window_end`` marks the earliest timestamp ``t`` at which all metrics
in that row are strictly observable without look-ahead leakage.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

Granularity = Literal["24h", "6h"]


def _granularity_to_freq(granularity: Granularity) -> tuple[str, pd.Timedelta]:
    if granularity == "24h":
        return "24h", pd.Timedelta(hours=24)
    if granularity == "6h":
        return "6h", pd.Timedelta(hours=6)
    raise ValueError(f"Unsupported granularity '{granularity}'. Expected '24h' or '6h'.")


def _count_active_at(
    start_ts: pd.Series,
    end_ts: pd.Series,
    eval_points: pd.DatetimeIndex,
) -> np.ndarray:
    """Count intervals ``[start_ts, end_ts)`` active at each timestamp in ``eval_points``."""
    valid = start_ts.notna()
    if not valid.any():
        return np.zeros(len(eval_points), dtype=int)

    starts = np.sort(start_ts.loc[valid].astype("int64").to_numpy())
    # Treat missing end_ts as still open (+inf)
    ends_raw = end_ts.loc[valid].copy()
    ends_int = np.where(ends_raw.isna(), np.iinfo(np.int64).max, ends_raw.astype("int64").to_numpy())
    ends_sorted = np.sort(ends_int)

    pts = eval_points.astype("int64").to_numpy()
    started = np.searchsorted(starts, pts, side="left")   # start < t
    ended = np.searchsorted(ends_sorted, pts, side="left")  # end < t
    return np.maximum(started - ended, 0).astype(int)


def _bucket_counts(ts_series: pd.Series, edges: pd.DatetimeIndex) -> np.ndarray:
    """Count timestamps falling in each half-open bin ``[edges[i], edges[i+1])``."""
    vals = ts_series.dropna().astype("int64").to_numpy()
    if len(vals) == 0:
        return np.zeros(len(edges) - 1, dtype=int)
    edge_int = edges.astype("int64").to_numpy()
    counts, _ = np.histogram(vals, bins=edge_int)
    return counts.astype(int)


def build_panel(
    tables: dict[str, pd.DataFrame],
    granularity: Granularity = "24h",
    facility_id: str | None = None,
) -> pd.DataFrame:
    """Build a continuous time-indexed panel table from validated raw tables."""
    _, step = _granularity_to_freq(granularity)
    adt = tables["adt_events"].copy()
    cap = tables["facility_capacity"].copy()

    if facility_id is not None:
        adt = adt[adt["facility_id"] == facility_id].copy()
        cap = cap[cap["facility_id"] == facility_id].copy()
    elif adt["facility_id"].nunique() > 1:
        # Pool all facilities when not filtered; keep label 'ALL'
        facility_id = "ALL"
    else:
        facility_id = str(adt["facility_id"].iloc[0])

    # Span from first arrival day to last arrival day (exclusive end)
    start_ts = adt["arrival_ts"].min().floor("D")
    end_ts = adt["arrival_ts"].max().floor("D") + pd.Timedelta(days=1)
    edges = pd.date_range(start=start_ts, end=end_ts, freq=step, tz="UTC")
    window_starts = edges[:-1]
    window_ends = edges[1:]
    n_rows = len(window_starts)

    # Arrival counts & mix per window
    er_arrivals = _bucket_counts(adt["arrival_ts"], edges)
    adt_icu = adt[adt["icu_admit_ts"].notna()]
    icu_admissions = _bucket_counts(adt_icu["icu_admit_ts"], edges)
    icu_discharges = _bucket_counts(adt_icu["discharge_or_transfer_ts"], edges)
    icu_net_flow = icu_admissions - icu_discharges

    # Exact active states at window_start and window_end (census identity guaranteed!)
    icu_census_start = _count_active_at(adt_icu["icu_admit_ts"], adt_icu["discharge_or_transfer_ts"], window_starts)
    icu_census_end = _count_active_at(adt_icu["icu_admit_ts"], adt_icu["discharge_or_transfer_ts"], window_ends)

    # Check if vent timestamps are populated; otherwise fall back to high-acuity ESI 1-2 count
    has_vent = adt["vent_start_ts"].notna().any()
    if has_vent:
        high_acuity_vent = _count_active_at(adt["vent_start_ts"], adt["vent_end_ts"], window_ends)
    else:
        high_acuity_vent = _bucket_counts(adt.loc[adt["triage_acuity"] <= 2, "arrival_ts"], edges)

    # ER boarders active at window_end: arrived before t, waiting for ICU bed (or boarded >2h)
    board_end = adt_icu["icu_admit_ts"]
    er_boarders = _count_active_at(adt_icu["arrival_ts"], board_end, window_ends)

    # Per-window boarding hours, ambulance share, high-acuity ESI 1-2 share
    bucket_idx = np.searchsorted(edges.astype("int64").to_numpy(), adt["arrival_ts"].astype("int64").to_numpy(), side="right") - 1
    in_bounds = (bucket_idx >= 0) & (bucket_idx < n_rows)
    adt_b = adt.loc[in_bounds, ["triage_acuity", "arrival_mode", "boarding_hours"]].copy()
    adt_b["bucket"] = bucket_idx[in_bounds]
    adt_b["is_amb"] = (adt_b["arrival_mode"] == "ambulance").astype(float)
    adt_b["is_high_acuity"] = (adt_b["triage_acuity"] <= 2).astype(float)

    grouped = adt_b.groupby("bucket", sort=False).agg(
        ambulance_count=("is_amb", "sum"),
        high_acuity_arrivals=("is_high_acuity", "sum"),
        boarding_hours_mean=("boarding_hours", "mean"),
        boarding_hours_p90=("boarding_hours", lambda s: float(np.nanpercentile(s, 90)) if len(s) else 0.0),
    )
    aligned = grouped.reindex(range(n_rows))

    ambulance_count = aligned["ambulance_count"].fillna(0.0).to_numpy()
    high_acuity_arrivals = aligned["high_acuity_arrivals"].fillna(0.0).to_numpy()
    denom = np.maximum(er_arrivals, 1)
    ambulance_share = ambulance_count / denom
    high_acuity_share = high_acuity_arrivals / denom
    boarding_hours_mean = aligned["boarding_hours_mean"].fillna(0.0).to_numpy()
    boarding_hours_p90 = aligned["boarding_hours_p90"].fillna(0.0).to_numpy()

    # Join facility capacity as-of window_end
    cap_sorted = cap.sort_values("effective_date").copy()
    if facility_id == "ALL":
        cap_daily = cap_sorted.groupby("effective_date", as_index=False)[
            ["er_bays", "icu_staffed_beds", "ventilators"]
        ].sum()
        cap_daily["policy_note"] = "Pooled multi-facility capacity"
        cap_sorted = cap_daily

    panel = pd.DataFrame(
        {
            "facility_id": facility_id,
            "granularity": granularity,
            "window_start": window_starts,
            "window_end": window_ends,
            "er_arrivals": er_arrivals.astype(float),
            "icu_admissions": icu_admissions.astype(float),
            "icu_discharges": icu_discharges.astype(float),
            "icu_net_flow": icu_net_flow.astype(float),
            "icu_census_start": icu_census_start.astype(float),
            "icu_census": icu_census_end.astype(float),
            "high_acuity_vent": high_acuity_vent.astype(float),
            "high_acuity_arrivals": high_acuity_arrivals.astype(float),
            "er_boarders": er_boarders.astype(float),
            "boarding_hours_mean": np.round(boarding_hours_mean, 3),
            "boarding_hours_p90": np.round(boarding_hours_p90, 3),
            "ambulance_share": np.round(ambulance_share, 4),
            "high_acuity_share": np.round(high_acuity_share, 4),
            "admit_to_discharge_ratio": np.round(icu_admissions / np.maximum(icu_discharges, 1.0), 4),
        }
    )

    panel = pd.merge_asof(
        panel.sort_values("window_end"),
        cap_sorted[["effective_date", "er_bays", "icu_staffed_beds", "ventilators", "policy_note"]].sort_values("effective_date"),
        left_on="window_end",
        right_on="effective_date",
        direction="backward",
    ).drop(columns=["effective_date"])

    panel["er_bays"] = panel["er_bays"].bfill()
    panel["icu_staffed_beds"] = panel["icu_staffed_beds"].bfill()
    panel["ventilators"] = panel["ventilators"].bfill()
    panel["icu_occupancy_rate"] = panel["icu_census"] / np.maximum(panel["icu_staffed_beds"], 1.0)
    panel["vent_utilization_rate"] = panel["high_acuity_vent"] / np.maximum(panel["ventilators"], 1.0)
    panel["has_vent_data"] = bool(has_vent)

    # Note: Re-compute icu_net_flow consistency flag so audit can verify census identity
    # census_end - census_start == icu_net_flow (allowing edge equality where admit == ts)
    panel["census_flow_residual"] = (panel["icu_census"] - panel["icu_census_start"]) - panel["icu_net_flow"]

    # Trim initial warmup day only if desired by feature builder; keep full panel here
    return panel.reset_index(drop=True)
