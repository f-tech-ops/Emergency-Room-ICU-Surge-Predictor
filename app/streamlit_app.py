"""Main Streamlit entrypoint for Emergency Room & ICU Surge Predictor."""

from __future__ import annotations

import streamlit as st
from ui_helpers import (
    ARTIFACTS_DIR,
    TIER_COLORS,
    load_json_artifact,
    render_governance_banner,
    tier_badge_html,
)

st.set_page_config(
    page_title="ER & ICU Surge Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Emergency Room & ICU Surge Predictor")
render_governance_banner()

if not (ARTIFACTS_DIR / "latest_forecast_24h.json").exists():
    st.warning(
        "No trained artifacts found yet. Run `surge-predictor run-all` from the repository root "
        "to generate the dataset, run purged rolling CV backtests, and compute forecasts."
    )
    st.stop()

latest_24 = load_json_artifact("latest_forecast_24h.json")
promo = load_json_artifact("promotion_gate.json") or []
audit = load_json_artifact("data_audit.json") or {}

st.markdown("### Current Risk Snapshot (24h Daily Panel)")
cols = st.columns(3)
for col, alert in zip(cols, latest_24["alerts"], strict=False):
    color = TIER_COLORS.get(alert["tier"], "#64748B")
    with col:
        st.markdown(
            f"""
            <div style="border-left:5px solid {color};padding:14px 18px;border-radius:8px;background:rgba(100,116,139,0.08);">
              <div style="font-size:0.85rem;opacity:0.75;margin-bottom:4px;">+{alert['horizon_hours']}h Horizon</div>
              <div style="margin-bottom:8px;">{tier_badge_html(alert['tier'])}</div>
              <div style="font-size:1.05rem;font-weight:600;">
                ICU Occ P80: {alert['icu_occ_p80']:.0%} &nbsp;|&nbsp; P90: {alert['icu_occ_p90']:.0%}
              </div>
              <div style="font-size:0.85rem;opacity:0.85;margin-top:4px;">
                ER Boarders now: {alert['er_boarders_at_t']} &nbsp;|&nbsp; Beds: {alert['icu_staffed_beds']}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
c1, c2, c3, c4 = st.columns(4)
n_promoted = sum(1 for p in promo if p.get("promoted"))
c1.metric("Promoted Models", f"{n_promoted} / {len(promo)}")
c2.metric("De-identified Events", f"{audit.get('n_adt_events', 0):,}")
c3.metric("Privacy Gate", "PASSED" if audit.get("privacy_gate_passed") else "CHECK")
c4.metric("Step Shifts Detected", len(audit.get("detected_step_shifts", [])))

st.markdown(
    """
    #### Navigation
    Use the sidebar pages to inspect each layer of the forecasting system:
    - **1 Operations Overview** — 24h/48h/72h strain cards, Normal/Watch/Surge triggers, uncertainty fan charts (`P50/P80/P90`), shift briefing CSV export
    - **2 Forecast Drivers** — SHAP global importances, weather/AQI shock signals, and ER boarder / flow-balance trends
    - **3 Backtest Benchmarks** — Purged rolling-origin CV vs Seasonal Naive & Rolling 7-day Average, Pinball/Coverage, Surge Recall/Precision, seasonal stability, and largest error days
    - **4 Data Audit and Drift** — Missingness audit, EHR migration changepoints, PSI/KS feature drift, and rolling residual/coverage drift alerts
    """
)
