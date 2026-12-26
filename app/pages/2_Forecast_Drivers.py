"""Page 2: Forecast Drivers — SHAP importance, flow balance, ER boarders, and exogenous shocks."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ui_helpers import (
    TARGET_LABELS,
    load_json_artifact,
    load_panel,
    render_governance_banner,
)

st.set_page_config(page_title="Forecast Drivers", page_icon="🧠", layout="wide")
st.title("Forecast Drivers & Explainability")
render_governance_banner()

gran = st.sidebar.radio("Panel Granularity", ["24h", "6h"])
target = st.sidebar.selectbox("Target (48h SHAP)", ["er_arrivals", "icu_net_flow", "high_acuity_vent"], format_func=lambda k: TARGET_LABELS[k])
lookback_days = st.sidebar.slider("Driver Window (days)", 30, 365, 120, 15)

shap_data = load_json_artifact(f"shap_summary_{gran}.json") or {}
panel_df = load_panel(gran)

key = f"{gran}__{target}__h48"
st.markdown(f"### Global SHAP Feature Drivers — {TARGET_LABELS[target]} (+48h, {gran})")
if key in shap_data:
    imp_df = pd.DataFrame(shap_data[key]).sort_values("mean_abs_shap", ascending=True)
    fig = px.bar(
        imp_df,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="mean_abs_shap",
        color_continuous_scale="Teal",
        labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"},
    )
    fig.update_layout(height=420, margin={"l": 16, "r": 16, "t": 16, "b": 16}, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No SHAP snapshot found for this selection. Run `surge-predictor predict`.")

if panel_df is not None:
    st.divider()
    st.markdown("### Flow-Balance & Gridlock Indicators")
    tail = panel_df.tail(lookback_days * (4 if gran == "6h" else 1))
    c1, c2 = st.columns(2)
    with c1:
        fig_b = go.Figure()
        fig_b.add_trace(go.Scatter(x=tail["window_end"], y=tail["er_boarders"], name="Active ER Boarders", line={"color": "#D9381E"}))
        fig_b.update_layout(title="Active ER Boarders Waiting for Bed", height=300, margin={"l": 12, "r": 12, "t": 36, "b": 12})
        st.plotly_chart(fig_b, use_container_width=True)
    with c2:
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=tail["window_end"], y=tail["admit_to_discharge_ratio"], name="Admit/Discharge Ratio", line={"color": "#2563EB"}))
        fig_r.add_hline(y=1.0, line_dash="dash", line_color="#64748B")
        fig_r.update_layout(title="ICU Admit-to-Discharge Ratio (>1 = growing census)", height=300, margin={"l": 12, "r": 12, "t": 36, "b": 12})
        st.plotly_chart(fig_r, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(x=tail["window_end"], y=tail["boarding_hours_p90"], name="Boarding Hours P90", line={"color": "#E6A100"}))
        fig_h.add_trace(go.Scatter(x=tail["window_end"], y=tail["boarding_hours_mean"], name="Boarding Hours Mean", line={"color": "#0F766E"}))
        fig_h.update_layout(title="ER Boarding Delay Distribution (hours)", height=300, margin={"l": 12, "r": 12, "t": 36, "b": 12}, legend={"orientation": "h", "y": 1.12})
        st.plotly_chart(fig_h, use_container_width=True)
    with c4:
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=tail["window_end"], y=tail["ambulance_share"], name="Ambulance Share", line={"color": "#7C3AED"}))
        fig_m.add_trace(go.Scatter(x=tail["window_end"], y=tail["high_acuity_share"], name="ESI 1–2 Share", line={"color": "#DC2626"}))
        fig_m.update_layout(title="Arrival Acuity & Mode Mix", height=300, margin={"l": 12, "r": 12, "t": 36, "b": 12}, legend={"orientation": "h", "y": 1.12})
        st.plotly_chart(fig_m, use_container_width=True)
