"""Shared data loaders and styling helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

TIER_COLORS = {
    "Normal": "#1B9E77",
    "Watch": "#E6A100",
    "Surge": "#D9381E",
}

TARGET_LABELS = {
    "er_arrivals": "ER Arrivals",
    "icu_net_flow": "Net ICU Flow (Admits − Discharges)",
    "high_acuity_vent": "High-Acuity / Ventilation Demand",
}


def render_governance_banner() -> None:
    st.caption(
        "Clinical Decision Support Only — Forecasts provide risk-aware staffing and bed-planning guidance "
        "using de-identified data. Always confirm actions with unit charge nurses and hospital leadership."
    )


def tier_badge_html(tier: str) -> str:
    color = TIER_COLORS.get(tier, "#64748B")
    return (
        f'<span style="display:inline-block;padding:4px 12px;border-radius:999px;'
        f'background:{color};color:white;font-weight:700;font-size:0.85rem;letter-spacing:0.03em;">'
        f"{tier.upper()}</span>"
    )


def load_json_artifact(filename: str) -> Any | None:
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=60)
def load_panel(granularity: str) -> pd.DataFrame | None:
    path = DATA_DIR / "processed" / f"panel_{granularity}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data(ttl=60)
def load_oof() -> pd.DataFrame | None:
    path = ARTIFACTS_DIR / "backtest_oof_predictions.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data(ttl=60)
def load_backtest_summary() -> pd.DataFrame | None:
    path = ARTIFACTS_DIR / "backtest_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=60)
def load_ablation() -> pd.DataFrame | None:
    path = ARTIFACTS_DIR / "exogenous_ablation.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)
