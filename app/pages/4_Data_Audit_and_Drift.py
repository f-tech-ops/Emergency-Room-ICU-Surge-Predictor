"""Page 4: Data Audit, Drift Monitoring & Privacy/Governance."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from ui_helpers import TIER_COLORS, load_json_artifact, render_governance_banner

st.set_page_config(page_title="Data Audit & Drift", page_icon="🛡️", layout="wide")
st.title("Data Audit, Drift & Governance")
render_governance_banner()

audit = load_json_artifact("data_audit.json")
gran = st.sidebar.radio("Drift Report Granularity", ["24h", "6h"])
drift_list = load_json_artifact(f"drift_report_{gran}.json") or []

if audit:
    st.markdown("### Dataset & Integrity Audit")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total ADT Events", f"{audit['n_adt_events']:,}")
    c2.metric("Census Identity Residual (24h)", f"{audit['census_identity_max_abs_residual_24h']:.2f}")
    c3.metric("Epi Reporting Lag (days)", f"{audit['epi_reporting_lag_days_min']:.1f}–{audit['epi_reporting_lag_days_max']:.1f}")
    c4.metric("Privacy / PHI Gate", "PASSED" if audit["privacy_gate_passed"] else "FAILED")

    if audit.get("missingness_top"):
        st.markdown("#### Missingness Summary (Non-zero Columns)")
        st.dataframe(pd.DataFrame(audit["missingness_top"]), use_container_width=True, hide_index=True)

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("#### Documented Changepoints / Policy Notes")
        st.dataframe(pd.DataFrame(audit.get("documented_changepoints", [])), use_container_width=True, hide_index=True)
    with c_r:
        st.markdown("#### Automatically Detected Step Shifts")
        shifts = audit.get("detected_step_shifts", [])
        if shifts:
            st.dataframe(pd.DataFrame(shifts), use_container_width=True, hide_index=True)
        else:
            st.success("No major unexpected mean shifts detected.")

st.divider()
st.markdown(f"### Residual & Feature Drift Monitor ({gran})")
if drift_list:
    summary_rows = [
        {
            "target": d["target"],
            "horizon": f"+{d['horizon_hours']}h",
            "status": d["status"],
            "retrain": d["retrain_recommended"],
            "ref_mae": d.get("reference_mae"),
            "recent_mae": d.get("recent_mae"),
            "mae_ratio": d.get("mae_ratio"),
            "bias_z": d.get("bias_z"),
            "cov_p80": d.get("recent_coverage_p80"),
            "cov_p90": d.get("recent_coverage_p90"),
        }
        for d in drift_list
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    selected = st.selectbox(
        "Inspect Feature Drift (PSI / KS)",
        options=range(len(drift_list)),
        format_func=lambda i: f"{drift_list[i]['target']} (+{drift_list[i]['horizon_hours']}h) — {drift_list[i]['status']}",
    )
    sel_d = drift_list[selected]
    st.info(f"**Recommendation:** {sel_d['recommendation']}  \n**Notes:** {'; '.join(sel_d['reasons'])}")
    top_f = sel_d.get("top_drifted_features", [])
    if top_f:
        fdf = pd.DataFrame(top_f)
        st.dataframe(fdf, use_container_width=True, hide_index=True)
        fig = px.bar(
            fdf.sort_values("psi", ascending=True),
            x="psi",
            y="feature",
            color="status",
            orientation="h",
            color_discrete_map={"Stable": TIER_COLORS["Normal"], "Watch": TIER_COLORS["Watch"], "Drift": TIER_COLORS["Surge"]},
            title="Top Features by Population Stability Index (PSI)",
        )
        fig.add_vline(x=0.10, line_dash="dash", line_color=TIER_COLORS["Watch"])
        fig.add_vline(x=0.20, line_dash="dash", line_color=TIER_COLORS["Surge"])
        fig.update_layout(height=340, margin={"l": 12, "r": 12, "t": 36, "b": 12})
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No drift report found yet. Run `surge-predictor predict`.")

st.divider()
st.markdown(
    """
    ### Privacy & Governance Checklist
    - Direct identifiers (`MRN`, `name`, `DOB`, `SSN`, `address`, `phone`, `email`) are blocked at schema ingestion.
    - Surrogate event IDs are SHA-256 hashed; external exports apply small-cell suppression (`min_cell_count = 5`).
    - All backtests enforce **dual weather vintages** (`issue_ts <= t`), **epidemiology publication lag** (`published_ts <= t`), and **purged rolling CV** (`gap >= horizon`).
    - Outputs are strictly **decision support**, never automated staffing mandates.
    """
)
