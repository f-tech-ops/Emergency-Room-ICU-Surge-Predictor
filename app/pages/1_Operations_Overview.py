"""Page 1: Operations Overview — live strain cards, alert tiers, fan charts, and briefing export."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui_helpers import (
    TARGET_LABELS,
    TIER_COLORS,
    load_json_artifact,
    load_oof,
    load_panel,
    render_governance_banner,
    tier_badge_html,
)

st.set_page_config(page_title="Operations Overview", page_icon="📊", layout="wide")
st.title("Operations Overview")
render_governance_banner()

gran = st.sidebar.radio("Panel Granularity", ["24h", "6h"], format_func=lambda x: "24h Daily (Staffing)" if x == "24h" else "6h Windows (Triage)")
horizon = st.sidebar.selectbox("Forecast Horizon", [24, 48, 72], index=1, format_func=lambda h: f"+{h}h")
target = st.sidebar.selectbox("Target Metric", ["er_arrivals", "icu_net_flow", "high_acuity_vent"], format_func=lambda k: TARGET_LABELS[k])
lookback_days = st.sidebar.slider("Backtest Chart Window (days)", min_value=30, max_value=180, value=90, step=15)

latest = load_json_artifact(f"latest_forecast_{gran}.json")
oof_df = load_oof()
panel_df = load_panel(gran)

if latest is None or oof_df is None or panel_df is None:
    st.error("Artifacts missing for this granularity. Run `surge-predictor run-all`.")
    st.stop()

st.markdown(f"### Alert Tiers ({gran} panel)")
a_cols = st.columns(3)
for col, a in zip(a_cols, latest["alerts"], strict=False):
    color = TIER_COLORS[a["tier"]]
    with col:
        st.markdown(
            f"<div style='border-top:4px solid {color};padding:12px;border-radius:8px;background:rgba(100,116,139,0.07);'>"
            f"<b>+{a['horizon_hours']}h Horizon</b> &nbsp; {tier_badge_html(a['tier'])}<br>"
            f"<small>Target window ending {a['target_window_end'][:16]} UTC</small><br><br>"
            f"<b>Action:</b> {a['recommended_action']}<br><br>"
            f"<b>Projected ICU Occ:</b> P50 {a['icu_occ_p50']:.0%} · P80 {a['icu_occ_p80']:.0%} · P90 {a['icu_occ_p90']:.0%} "
            f"({a['icu_census_p50']:.0f}–{a['icu_census_p90']:.0f} / {a['icu_staffed_beds']} beds)"
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Trigger reasons"):
            for r in a["reasons"]:
                st.markdown(f"- {r}")

st.divider()
st.markdown(f"### Uncertainty Fan Chart — {TARGET_LABELS[target]} (+{horizon}h)")
sub = oof_df[
    (oof_df["granularity"] == gran)
    & (oof_df["target"] == target)
    & (oof_df["horizon_hours"] == horizon)
    & (oof_df["model"] == "lightgbm")
].sort_values("target_window_end")

if not sub.empty:
    cutoff = pd.to_datetime(sub["target_window_end"], utc=True).max() - pd.Timedelta(days=lookback_days)
    plot_df = sub[pd.to_datetime(sub["target_window_end"], utc=True) >= cutoff].copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["target_window_end"],
            y=plot_df["p90"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["target_window_end"],
            y=plot_df["p50"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(230, 161, 0, 0.22)",
            line={"width": 0},
            name="P50–P90 Risk Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["target_window_end"],
            y=plot_df["p80"],
            mode="lines",
            line={"color": "#E6A100", "width": 1.6, "dash": "dash"},
            name="P80 (Watch Trigger)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["target_window_end"],
            y=plot_df["p90"],
            mode="lines",
            line={"color": "#D9381E", "width": 1.4, "dash": "dot"},
            name="P90 (Surge Trigger)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["target_window_end"],
            y=plot_df["y_pred"],
            mode="lines",
            line={"color": "#0F766E", "width": 2.0},
            name="Point Forecast",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["target_window_end"],
            y=plot_df["y_true"],
            mode="lines+markers",
            marker={"size": 3.5},
            line={"color": "#1E293B", "width": 1.5},
            name="Actual",
        )
    )
    fig.update_layout(
        height=400,
        margin={"l": 16, "r": 16, "t": 24, "b": 16},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08},
        yaxis_title=TARGET_LABELS[target],
    )
    st.plotly_chart(fig, use_container_width=True)

# Latest forecast table + CSV shift briefing export
st.markdown("### Latest Forecast Table & Shift Briefing Export")
fc_df = pd.DataFrame(latest["forecasts"])
st.dataframe(fc_df, use_container_width=True, hide_index=True)
st.download_button(
    label="Download Shift Briefing CSV",
    data=fc_df.to_csv(index=False).encode("utf-8"),
    file_name=f"surge_briefing_{gran}.csv",
    mime="text/csv",
)

# Recent ICU census curve
st.markdown("### Recent ICU Census & Capacity Utilization")
p_tail = panel_df.tail(lookback_days * (4 if gran == "6h" else 1))
fig2 = go.Figure()
fig2.add_trace(
    go.Scatter(
        x=p_tail["window_end"],
        y=p_tail["icu_census"],
        mode="lines",
        line={"color": "#2563EB", "width": 2},
        name="ICU Census",
    )
)
fig2.add_trace(
    go.Scatter(
        x=p_tail["window_end"],
        y=p_tail["icu_staffed_beds"],
        mode="lines",
        line={"color": "#D9381E", "width": 1.5, "dash": "dash"},
        name="Staffed ICU Beds",
    )
)
fig2.add_trace(
    go.Scatter(
        x=p_tail["window_end"],
        y=p_tail["icu_staffed_beds"] * 0.85,
        mode="lines",
        line={"color": "#E6A100", "width": 1.2, "dash": "dot"},
        name="85% Watch Line",
    )
)
fig2.update_layout(height=300, margin={"l": 16, "r": 16, "t": 20, "b": 16}, hovermode="x unified", legend={"orientation": "h", "y": 1.12})
st.plotly_chart(fig2, use_container_width=True)
