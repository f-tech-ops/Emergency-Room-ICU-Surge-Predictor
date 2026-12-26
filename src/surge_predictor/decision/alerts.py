"""Risk-aware operational alert tier engine (Normal / Watch / Surge) driven by P80/P90 forecasts.

Outputs are strictly framed as decision support — never automated staffing mandates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from surge_predictor.config import AlertsConfig

AlertTier = Literal["Normal", "Watch", "Surge"]

TIER_RANK: dict[AlertTier, int] = {"Normal": 0, "Watch": 1, "Surge": 2}
TIER_COLORS: dict[AlertTier, str] = {
    "Normal": "#1B9E77",
    "Watch": "#E6A100",
    "Surge": "#D9381E",
}
TIER_ACTIONS: dict[AlertTier, str] = {
    "Normal": "Standard shift staffing and routine bed-turnover cadence.",
    "Watch": "Pre-alert float pool, review elective admissions, and expedite step-down readiness.",
    "Surge": "Activate surge staffing plan, prioritize discharge huddles, and review diversion contingencies.",
}


@dataclass
class AlertDecision:
    tier: AlertTier
    score: int
    recommended_action: str
    reasons: list[str] = field(default_factory=list)
    disclaimer: str = "Decision support only — validate with unit charge nurses and operations leadership."


def _escalate(current: AlertTier, candidate: AlertTier) -> AlertTier:
    return candidate if TIER_RANK[candidate] > TIER_RANK[current] else current


def evaluate_alert_tier(
    cfg: AlertsConfig,
    er_p80: float | None = None,
    er_p90: float | None = None,
    er_capacity_ref: float | None = None,
    icu_occ_p80: float | None = None,
    icu_occ_p90: float | None = None,
    vent_p80: float | None = None,
    vent_p90: float | None = None,
    ventilators: float | None = None,
    er_boarders_at_t: float | None = None,
    context_flags: list[str] | None = None,
) -> AlertDecision:
    """Map upper-tail quantile predictions and active gridlock indicators into an alert tier."""
    tier: AlertTier = "Normal"
    reasons: list[str] = []

    if icu_occ_p80 is not None and icu_occ_p90 is not None:
        if icu_occ_p80 >= cfg.icu_occupancy_surge or icu_occ_p90 >= cfg.icu_p90_surge:
            tier = _escalate(tier, "Surge")
            reasons.append(f"Projected ICU occupancy P80={icu_occ_p80:.0%}, P90={icu_occ_p90:.0%} (exceeds surge limit)")
        elif icu_occ_p80 >= cfg.icu_occupancy_watch or icu_occ_p90 >= cfg.icu_p90_watch:
            tier = _escalate(tier, "Watch")
            reasons.append(f"Projected ICU occupancy P80={icu_occ_p80:.0%}, P90={icu_occ_p90:.0%} (approaching capacity)")

    if er_p80 is not None and er_p90 is not None and er_capacity_ref and er_capacity_ref > 0:
        r80 = er_p80 / er_capacity_ref
        r90 = er_p90 / er_capacity_ref
        if r80 >= cfg.er_capacity_ratio_surge or r90 >= cfg.er_p90_ratio_surge:
            tier = _escalate(tier, "Surge")
            reasons.append(f"ER arrivals P80={er_p80:.0f} ({r80:.0%} of ref), P90={er_p90:.0f} ({r90:.0%})")
        elif r80 >= cfg.er_capacity_ratio_watch or r90 >= cfg.er_p90_ratio_watch:
            tier = _escalate(tier, "Watch")
            reasons.append(f"Elevated ER arrivals P80={er_p80:.0f} ({r80:.0%} of ref), P90={er_p90:.0f}")

    if vent_p80 is not None and vent_p90 is not None and ventilators and ventilators > 0:
        v80 = vent_p80 / ventilators
        v90 = vent_p90 / ventilators
        if v80 >= cfg.vent_surge or v90 >= cfg.vent_p90_surge:
            tier = _escalate(tier, "Surge")
            reasons.append(f"Ventilation demand P80={v80:.0%}, P90={v90:.0%} of staffed vents")
        elif v80 >= cfg.vent_watch or v90 >= cfg.vent_p90_watch:
            tier = _escalate(tier, "Watch")
            reasons.append(f"Elevated ventilation demand P80={v80:.0%}, P90={v90:.0%}")

    if er_boarders_at_t is not None and er_boarders_at_t >= cfg.boarders_surge_threshold:
        tier = _escalate(tier, "Surge" if tier == "Watch" else "Watch")
        reasons.append(f"High active ER boarders ({er_boarders_at_t:.0f} waiting for inpatient/ICU bed)")

    if context_flags:
        for flag in context_flags:
            reasons.append(flag)

    if not reasons:
        reasons.append("All P80/P90 strain indicators within normal operating thresholds.")

    return AlertDecision(
        tier=tier,
        score=TIER_RANK[tier],
        recommended_action=TIER_ACTIONS[tier],
        reasons=reasons,
    )


def build_context_flags(feature_row: dict[str, float]) -> list[str]:
    """Extract concise human-readable operational flags from an exogenous feature row."""
    flags: list[str] = []
    if feature_row.get("wx_heatwave_flag", 0) >= 1 or feature_row.get("wx_fc_heatwave_flag", 0) >= 1:
        flags.append("Active/forecast multi-day heatwave")
    if feature_row.get("wx_temp_drop_24h", 0) >= 7.0:
        flags.append(f"Sharp temperature drop ({feature_row['wx_temp_drop_24h']:.1f} °C / 24h)")
    if feature_row.get("aqi_spike_flag_72h", 0) >= 1:
        flags.append(f"Lagged AQI spike (72h max {feature_row.get('aqi_max_72h', 0):.0f})")
    if feature_row.get("epi_flu_positivity", 0) >= 0.14:
        flags.append(f"Elevated flu positivity ({feature_row['epi_flu_positivity']:.1%})")
    if feature_row.get("cal_is_holiday_rebound", 0) >= 1:
        flags.append("Post-holiday rebound day")
    if feature_row.get("cal_transit_disruption", 0) >= 1:
        flags.append("Transit disruption active")
    if feature_row.get("cal_event_scale", 0) >= 0.6:
        flags.append("Major local festival/sports/concert")
    return flags
