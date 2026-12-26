"""Page 3: Backtest Benchmarks — ML vs baselines, promotion gate, calibration, ablation & error forensics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ui_helpers import (
    TARGET_LABELS,
    load_ablation,
    load_backtest_summary,
    load_json_artifact,
    load_oof,
    render_governance_banner,
)

st.set_page_config(page_title="Backtest Benchmarks", page_icon="🧪", layout="wide")
st.title("Backtest & Model Benchmarks")
render_governance_banner()

summary_df = load_backtest_summary()
oof_df = load_oof()
promo = load_json_artifact("promotion_gate.json") or []
ablation_df = load_ablation()

if summary_df is None or oof_df is None:
    st.error("Backtest artifacts missing. Run `surge-predictor backtest`.")
    st.stop()

st.markdown("### Baseline Promotion Gate (Purged Rolling-Origin CV)")
if promo:
    st.dataframe(pd.DataFrame(promo), use_container_width=True, hide_index=True)

st.divider()
gran = st.sidebar.radio("Granularity", ["24h", "6h"])
target = st.sidebar.selectbox("Target", ["er_arrivals", "icu_net_flow", "high_acuity_vent"], format_func=lambda k: TARGET_LABELS[k])
horizon = st.sidebar.selectbox("Horizon", [24, 48, 72], index=1, format_func=lambda h: f"+{h}h")

sub_sum = summary_df[
    (summary_df["granularity"] == gran)
    & (summary_df["target"] == target)
    & (summary_df["horizon_hours"] == horizon)
].copy()

st.markdown(f"### Model Comparison — {TARGET_LABELS[target]} (+{horizon}h, {gran})")
show_cols = [
    "model", "mae", "rmse", "smape", "asymmetric_cost",
    "pinball_p80", "pinball_p90", "coverage_p80", "coverage_p90",
    "surge_recall", "surge_precision", "surge_pr_auc",
]
avail_cols = [c for c in show_cols if c in sub_sum.columns]
st.dataframe(sub_sum[avail_cols].round(3), use_container_width=True, hide_index=True)

c1, c2 = st.columns(2)
with c1:
    fig_mae = px.bar(sub_sum, x="model", y="mae", color="model", title="MAE (lower is better)")
    fig_mae.update_layout(height=300, showlegend=False, margin={"l": 12, "r": 12, "t": 36, "b": 12})
    st.plotly_chart(fig_mae, use_container_width=True)
with c2:
    fig_pb = px.bar(sub_sum, x="model", y="pinball_p90", color="model", title="Pinball Loss P90 (lower is better)")
    fig_pb.update_layout(height=300, showlegend=False, margin={"l": 12, "r": 12, "t": 36, "b": 12})
    st.plotly_chart(fig_pb, use_container_width=True)

if ablation_df is not None and not ablation_df.empty:
    st.markdown("### Exogenous Signal Ablation (Internal Only vs Weather/AQI/Epi, 24h Panel +48h)")
    st.dataframe(ablation_df, use_container_width=True, hide_index=True)

st.markdown(f"### Seasonal Stability Breakdown — LightGBM ({TARGET_LABELS[target]}, +{horizon}h, {gran})")
oof_sub = oof_df[
    (oof_df["granularity"] == gran)
    & (oof_df["target"] == target)
    & (oof_df["horizon_hours"] == horizon)
    & (oof_df["model"] == "lightgbm")
].copy()

if not oof_sub.empty:
    season_map = {
        12: "DJF (Winter)", 1: "DJF (Winter)", 2: "DJF (Winter)",
        3: "MAM (Spring)", 4: "MAM (Spring)", 5: "MAM (Spring)",
        6: "JJA (Summer)", 7: "JJA (Summer)", 8: "JJA (Summer)",
        9: "SON (Autumn)", 10: "SON (Autumn)", 11: "SON (Autumn)",
    }
    oof_sub["season"] = pd.to_datetime(oof_sub["target_window_end"], utc=True).dt.month.map(season_map)
    oof_sub["error"] = oof_sub["y_pred"] - oof_sub["y_true"]
    oof_sub["abs_error"] = oof_sub["error"].abs()
    s_grp = oof_sub.groupby("season", as_index=False).agg(
        n_obs=("y_true", "count"),
        mae=("abs_error", "mean"),
        bias=("error", "mean"),
        coverage_p90=("y_true", lambda s: float(np.mean(s <= oof_sub.loc[s.index, "p90"]))),
    )
    st.dataframe(s_grp.round(3), use_container_width=True, hide_index=True)

    st.markdown("### Top 15 Largest Error Days (Forensic Audit)")
    oof_sub["missed_p90"] = oof_sub["y_true"] > oof_sub["p90"]
    top_err = oof_sub.sort_values("abs_error", ascending=False).head(15)[
        ["issue_ts", "target_window_end", "y_true", "y_pred", "p80", "p90", "error", "abs_error", "missed_p90", "er_boarders_at_t"]
    ]
    st.dataframe(top_err.round(2), use_container_width=True, hide_index=True)
