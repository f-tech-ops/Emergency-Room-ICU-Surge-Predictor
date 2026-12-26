"""Realistic multi-year synthetic hospital, weather-vintage, AQI, calendar & epi generator.

Generates de-identified tables conforming to ``surge_predictor.schemas.RAW_SCHEMAS``:
- ``adt_events`` (event-level ER arrivals, triage acuity, ambulance flag, ICU/vent, LOS, boarding)
- ``weather_actuals`` (hourly realized weather)
- ``weather_forecasts`` (forecast vintages keyed by ``issue_ts`` and ``valid_ts`` so backtests never leak)
- ``air_quality`` (hourly PM2.5, PM10, AQI with reporting availability timestamp)
- ``calendar_events`` (daily holidays, paydays, school terms, local festivals/sports/concerts, transit)
- ``epi_weekly`` (weekly flu/RSV/COVID positivity, wastewater & search proxies with publication lag)
- ``facility_capacity`` (capacity timeline including simulated policy/EHR changepoint metadata)
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from surge_predictor.config import SyntheticConfig, load_synthetic_config
from surge_predictor.schemas import validate_raw_table


def _build_holidays(dates: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    """Generate realistic fixed + floating annual holidays across any year span."""
    holiday_names = []
    is_holiday = np.zeros(len(dates), dtype=bool)
    for i, ts in enumerate(dates):
        m, d, dow = ts.month, ts.day, ts.dayofweek
        name = ""
        if (m, d) == (1, 1):
            name = "New Year's Day"
        elif m == 1 and dow == 0 and 15 <= d <= 21:
            name = "MLK Day"
        elif m == 2 and dow == 0 and 15 <= d <= 21:
            name = "Presidents Day"
        elif m == 5 and dow == 0 and d >= 25:
            name = "Memorial Day"
        elif (m, d) == (7, 4):
            name = "Independence Day"
        elif m == 9 and dow == 0 and d <= 7:
            name = "Labor Day"
        elif m == 11 and dow == 3 and 22 <= d <= 28:
            name = "Thanksgiving"
        elif (m, d) == (11, 24) and ts.weekday() == 4:
            name = "Day After Thanksgiving"
        elif (m, d) == (12, 25):
            name = "Christmas Day"
        elif (m, d) == (12, 31):
            name = "New Year's Eve"
        if name:
            is_holiday[i] = True
        holiday_names.append(name)
    return is_holiday, holiday_names


def _generate_calendar_events(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    is_holiday, holiday_names = _build_holidays(dates)
    dow = dates.dayofweek.to_numpy()
    day = dates.day.to_numpy()
    month = dates.month.to_numpy()

    # Bi-monthly / semi-monthly paydays (1st & 15th shifted off weekends roughly)
    is_payday = np.isin(day, [1, 15]) | ((dow == 4) & np.isin(day, [14, 28, 29, 30]))
    # School term: roughly Sep-May excluding winter break & summer
    is_school_term = (
        np.isin(month, [1, 2, 3, 4, 5, 9, 10, 11, 12])
        & ~((month == 12) & (day >= 21))
        & ~((month == 1) & (day <= 4))
    )

    event_type = np.full(len(dates), "none", dtype=object)
    event_scale = np.zeros(len(dates), dtype=float)
    transit_disruption = np.zeros(len(dates), dtype=int)

    # Occasional festivals, sports finals, concerts, transit disruptions
    event_choices = ["festival", "sports", "concert"]
    event_draw = rng.random(len(dates))
    weekend_boost = np.where(dow >= 5, 0.09, 0.025)
    ev_mask = event_draw < weekend_boost
    event_indices = np.where(ev_mask)[0]
    for idx in event_indices:
        et = event_choices[int(rng.integers(0, 3))]
        event_type[idx] = et
        event_scale[idx] = float(np.round(rng.uniform(0.35, 1.0), 2))

    # Transit disruptions correlate slightly with severe weather later, add baseline events
    transit_disruption[rng.random(len(dates)) < 0.02] = 1

    return pd.DataFrame(
        {
            "date": dates,
            "day_of_week": dow,
            "is_holiday": is_holiday.astype(int),
            "holiday_name": holiday_names,
            "is_payday": is_payday.astype(int),
            "is_school_term": is_school_term.astype(int),
            "event_type": event_type,
            "event_scale": event_scale,
            "transit_disruption_flag": transit_disruption,
        }
    )


def _generate_weather_and_aqi(
    hourly_ts: pd.DatetimeIndex,
    cfg: SyntheticConfig,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_h = len(hourly_ts)
    doy = hourly_ts.dayofyear.to_numpy()
    hour = hourly_ts.hour.to_numpy()

    # Smooth seasonal temp (mild temperate climate with hot summers and cold winters)
    seasonal_temp = 15.0 - 12.0 * np.cos(2 * np.pi * (doy - 20) / 365.25)
    diurnal_temp = -4.2 * np.cos(2 * np.pi * (hour - 2) / 24.0)

    # AR(1) synoptic weather anomaly (captures multi-day heatwaves & cold snaps)
    synoptic = np.zeros(n_h)
    eps = rng.normal(0, 0.55, size=n_h)
    for t in range(1, n_h):
        synoptic[t] = 0.992 * synoptic[t - 1] + eps[t]

    # Inject 2-3 explicit summer heatwaves per year
    heatwave_bump = np.zeros(n_h)
    years = sorted(hourly_ts.year.unique())
    for y in years:
        for _ in range(int(rng.integers(2, 4))):
            start_day = int(rng.integers(160, 250))
            dur_h = int(rng.integers(72, 144))
            mask = (hourly_ts.year == y) & (doy >= start_day)
            locs = np.where(mask)[0]
            if len(locs) > 0:
                s = locs[0]
                e = min(s + dur_h, n_h)
                envelope = np.sin(np.linspace(0, np.pi, e - s))
                heatwave_bump[s:e] = np.maximum(heatwave_bump[s:e], rng.uniform(7.0, 11.5) * envelope)

    temp_c = seasonal_temp + diurnal_temp + synoptic + heatwave_bump + rng.normal(0, 0.4, n_h)
    humidity_pct = np.clip(
        60.0 + 16.0 * np.cos(2 * np.pi * (hour - 4) / 24.0) - 0.9 * heatwave_bump + rng.normal(0, 7.0, n_h),
        15.0,
        99.0,
    )
    # Apparent heat index (elevated above temp when hot & humid)
    apparent = temp_c + np.where(temp_c > 24.0, 0.08 * (temp_c - 24.0) * (humidity_pct - 35.0) / 10.0, 0.0)
    apparent = np.where(temp_c < 8.0, temp_c - 2.2, apparent)

    # Barometric pressure swings (AR(1) with occasional frontal drops)
    pressure_anom = np.zeros(n_h)
    p_eps = rng.normal(0, 0.65, size=n_h)
    for t in range(1, n_h):
        pressure_anom[t] = 0.985 * pressure_anom[t - 1] + p_eps[t]
    pressure_hpa = 1013.2 + pressure_anom

    # Precipitation bursts tied to low pressure
    rain_prob = np.clip(0.05 + np.where(pressure_anom < -3.0, 0.25, 0.0), 0.02, 0.45)
    is_rain = rng.random(n_h) < rain_prob
    precip_mm = np.where(is_rain, rng.gamma(1.6, 2.2, n_h), 0.0)

    weather_actuals = pd.DataFrame(
        {
            "observed_ts": hourly_ts,
            "temp_c": np.round(temp_c, 2),
            "apparent_heat_index": np.round(apparent, 2),
            "humidity_pct": np.round(humidity_pct, 1),
            "precip_mm": np.round(precip_mm, 2),
            "pressure_hpa": np.round(pressure_hpa, 2),
        }
    )

    # Air quality (PM2.5, PM10, AQI) with episodic wildfire/inversion spikes
    aqi_base = 38.0 + 14.0 * np.cos(2 * np.pi * (doy - 210) / 365.25) + 0.8 * heatwave_bump
    aqi_ar = np.zeros(n_h)
    a_eps = rng.normal(0, 2.2, n_h)
    for t in range(1, n_h):
        aqi_ar[t] = 0.975 * aqi_ar[t - 1] + a_eps[t]
    aqi_spike = np.zeros(n_h)
    for _ in range(int(cfg.n_days // 65)):
        s = int(rng.integers(0, max(1, n_h - 96)))
        dur = int(rng.integers(36, 96))
        env = np.sin(np.linspace(0, np.pi, dur))
        aqi_spike[s : s + dur] = np.maximum(aqi_spike[s : s + dur], rng.uniform(55.0, 145.0) * env)

    aqi = np.clip(aqi_base + aqi_ar + aqi_spike + rng.normal(0, 3.0, n_h), 8.0, 320.0)
    pm25 = np.clip(aqi * 0.36 + rng.normal(0, 2.5, n_h), 2.0, 220.0)
    pm10 = np.clip(pm25 * 1.65 + rng.normal(0, 4.0, n_h), 4.0, 320.0)

    # Inject small realistic missingness pockets for audit verification
    miss_rate_w = cfg.missingness.weather_missing_rate
    if miss_rate_w > 0:
        w_miss = rng.random(n_h) < miss_rate_w
        weather_actuals.loc[w_miss, "humidity_pct"] = np.nan
    miss_rate_a = cfg.missingness.aqi_missing_rate
    if miss_rate_a > 0:
        a_miss = rng.random(n_h) < miss_rate_a
        pm25[a_miss] = np.nan
        aqi[a_miss] = np.nan

    air_quality = pd.DataFrame(
        {
            "observed_ts": hourly_ts,
            "available_ts": hourly_ts + pd.Timedelta(hours=1),
            "pm25": np.round(pm25, 2),
            "pm10": np.round(pm10, 2),
            "aqi": np.round(aqi, 1),
        }
    )

    # Build forecast vintages issued every 6 hours for valid_ts at +6h..+78h (covers 24/48/72h)
    # Using forecast noise that grows realistically with horizon.
    actual_idx = weather_actuals.set_index("observed_ts")
    issue_times = hourly_ts[::6]
    horizons = np.array([6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78])
    fc_frames = []
    fn = cfg.forecast_noise
    for h in horizons:
        valid_times = issue_times + pd.Timedelta(hours=int(h))
        in_range = valid_times <= hourly_ts[-1]
        it = issue_times[in_range]
        vt = valid_times[in_range]
        ref = actual_idx.loc[vt]
        scale = h / 72.0
        if h <= 24:
            t_std = fn.temp_std_24h * (h / 24.0)
        elif h <= 48:
            t_std = fn.temp_std_24h + (fn.temp_std_48h - fn.temp_std_24h) * ((h - 24) / 24.0)
        else:
            t_std = fn.temp_std_48h + (fn.temp_std_72h - fn.temp_std_48h) * ((h - 48) / 24.0)

        t_fc = ref["temp_c"].to_numpy() + rng.normal(0, t_std, len(vt))
        hum_base = ref["humidity_pct"].ffill().bfill().to_numpy()
        hum_fc = np.clip(hum_base + rng.normal(0, 4.0 * scale + 1.5, len(vt)), 15.0, 99.0)
        app_fc = t_fc + np.where(t_fc > 24.0, 0.08 * (t_fc - 24.0) * (hum_fc - 35.0) / 10.0, 0.0)
        app_fc = np.where(t_fc < 8.0, t_fc - 2.2, app_fc)
        p_fc = np.clip(
            ref["precip_mm"].to_numpy() * (1.0 + rng.normal(0, fn.precip_rel_noise_72h * scale, len(vt))),
            0.0,
            None,
        )
        pres_fc = ref["pressure_hpa"].to_numpy() + rng.normal(0, fn.pressure_std_72h * scale, len(vt))

        fc_frames.append(
            pd.DataFrame(
                {
                    "issue_ts": it,
                    "valid_ts": vt,
                    "horizon_hours": int(h),
                    "temp_c": np.round(t_fc, 2),
                    "apparent_heat_index": np.round(app_fc, 2),
                    "humidity_pct": np.round(hum_fc, 1),
                    "precip_mm": np.round(p_fc, 2),
                    "pressure_hpa": np.round(pres_fc, 2),
                }
            )
        )

    weather_forecasts = pd.concat(fc_frames, ignore_index=True)
    return weather_actuals, weather_forecasts, air_quality


def _generate_epi_weekly(dates: pd.DatetimeIndex, cfg: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    week_starts = pd.date_range(dates[0], dates[-1], freq="7D", tz="UTC")
    doy = week_starts.dayofyear.to_numpy()
    # Strong winter respiratory peak around Jan/Feb (day ~25) with year-to-year wave amplitude
    year_wave = 1.0 + 0.25 * np.sin(2 * np.pi * (week_starts.year.to_numpy() - 2023) / 2.3)
    flu_curve = np.exp(-0.5 * ((np.minimum(np.abs(doy - 28), 365 - np.abs(doy - 28))) / 42.0) ** 2)
    flu_pos = np.clip((0.02 + 0.24 * flu_curve * year_wave) + rng.normal(0, 0.012, len(week_starts)), 0.005, 0.42)
    rsv_covid = np.clip(0.03 + 0.14 * np.exp(-0.5 * ((np.minimum(np.abs(doy - 350), 365 - np.abs(doy - 350))) / 55.0) ** 2) + rng.normal(0, 0.01, len(week_starts)), 0.01, 0.35)
    wastewater = np.clip(120.0 + 520.0 * (0.65 * flu_pos + 0.35 * rsv_covid) + rng.normal(0, 18.0, len(week_starts)), 20.0, 900.0)
    search_proxy = np.clip(15.0 + 210.0 * flu_pos + rng.normal(0, 5.0, len(week_starts)), 5.0, 100.0)

    delays = rng.integers(
        cfg.missingness.epi_delay_days_min,
        cfg.missingness.epi_delay_days_max + 1,
        size=len(week_starts),
    )
    published_ts = week_starts + pd.to_timedelta(delays, unit="D") + pd.Timedelta(hours=12)

    return pd.DataFrame(
        {
            "epi_week_start": week_starts,
            "published_ts": published_ts,
            "flu_positivity_rate": np.round(flu_pos, 4),
            "rsv_covid_positivity_rate": np.round(rsv_covid, 4),
            "wastewater_index": np.round(wastewater, 1),
            "search_trend_proxy": np.round(search_proxy, 1),
        }
    )


def _generate_facility_capacity(dates: pd.DatetimeIndex, cfg: SyntheticConfig) -> pd.DataFrame:
    fac = cfg.facility
    rows = [
        {
            "effective_date": dates[0],
            "facility_id": fac.facility_id,
            "er_bays": fac.er_bays,
            "icu_staffed_beds": fac.icu_staffed_beds,
            "ventilators": fac.ventilators,
            "policy_note": "Baseline operations",
        }
    ]
    if cfg.changepoint.enabled:
        cp_dt = pd.Timestamp(cfg.changepoint.date, tz="UTC")
        if dates[0] < cp_dt <= dates[-1]:
            rows.append(
                {
                    "effective_date": cp_dt,
                    "facility_id": fac.facility_id,
                    "er_bays": fac.er_bays,
                    "icu_staffed_beds": fac.icu_staffed_beds,
                    "ventilators": fac.ventilators,
                    "policy_note": cfg.changepoint.description,
                }
            )
    return pd.DataFrame(rows)


def _generate_adt_events(
    hourly_ts: pd.DatetimeIndex,
    calendar_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    aqi_df: pd.DataFrame,
    epi_df: pd.DataFrame,
    cfg: SyntheticConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    fac = cfg.facility
    n_h = len(hourly_ts)

    # Hourly diurnal profile normalized to mean=1.0
    hour = hourly_ts.hour.to_numpy()
    diurnal_raw = 0.62 + 0.58 * np.exp(-0.5 * ((hour - 14.0) / 5.5) ** 2) + 0.16 * np.exp(-0.5 * ((hour - 19.0) / 2.8) ** 2)
    diurnal = diurnal_raw / diurnal_raw.mean()

    # Day-of-week multiplier (Monday highest, mid-week steady, Sat/Sun slightly lower/different)
    dow_mult_map = np.array([1.14, 1.05, 1.00, 0.99, 1.03, 0.92, 0.87])
    dow_mult = dow_mult_map[hourly_ts.dayofweek.to_numpy()]

    # Join daily calendar, epi (with realistic propagation), weather, lagged AQI
    day_key = hourly_ts.floor("D")
    cal_idx = calendar_df.set_index("date").reindex(day_key)
    is_holiday = cal_idx["is_holiday"].to_numpy()
    is_payday = cal_idx["is_payday"].to_numpy()
    event_scale = cal_idx["event_scale"].to_numpy()
    transit = cal_idx["transit_disruption_flag"].to_numpy()

    # Rebound effect day after holiday
    holiday_rebound = np.roll(is_holiday, 24)
    holiday_rebound[:24] = 0

    epi_daily = epi_df.set_index("epi_week_start")["flu_positivity_rate"].reindex(day_key, method="ffill").bfill().to_numpy()

    heat = weather_df["apparent_heat_index"].ffill().bfill().to_numpy()
    pressure = weather_df["pressure_hpa"].ffill().bfill().to_numpy()
    temp = weather_df["temp_c"].ffill().bfill().to_numpy()
    temp_drop_24h = np.maximum(0.0, np.roll(temp, 24) - temp)
    temp_drop_24h[:24] = 0.0
    pressure_drop_24h = np.maximum(0.0, np.roll(pressure, 24) - pressure)
    pressure_drop_24h[:24] = 0.0

    aqi_clean = aqi_df["aqi"].ffill().bfill().to_numpy()
    aqi_lag48 = np.roll(aqi_clean, 48)
    aqi_lag48[:48] = aqi_clean[0]
    aqi_lag24 = np.roll(aqi_clean, 24)
    aqi_lag24[:24] = aqi_clean[0]

    # Multiplicative intensity drivers
    heat_effect = 1.0 + 0.015 * np.maximum(heat - 29.0, 0.0)
    cold_effect = 1.0 + 0.012 * np.maximum(temp_drop_24h - 7.0, 0.0)
    pres_effect = 1.0 + 0.008 * np.maximum(pressure_drop_24h - 5.0, 0.0)
    aqi_effect = 1.0 + 0.0020 * np.maximum(aqi_lag48 - 75.0, 0.0) + 0.0010 * np.maximum(aqi_lag24 - 90.0, 0.0)
    flu_effect = 1.0 + 0.85 * (epi_daily - 0.04)
    holiday_effect = np.where(is_holiday == 1, 0.88, 1.0) * np.where(holiday_rebound == 1, 1.07, 1.0)
    event_effect = 1.0 + 0.14 * event_scale + 0.04 * is_payday + 0.08 * transit

    # Structural changepoint
    cp_mult = np.ones(n_h)
    cp_icu_delta = np.zeros(n_h)
    if cfg.changepoint.enabled:
        cp_dt = pd.Timestamp(cfg.changepoint.date, tz="UTC")
        after_cp = hourly_ts >= cp_dt
        cp_mult[after_cp] = 1.0 + cfg.changepoint.er_arrival_shift_pct
        cp_icu_delta[after_cp] = cfg.changepoint.icu_admit_prob_delta

    base_per_hour = fac.base_er_arrivals_per_day / 24.0
    lam = (
        base_per_hour
        * diurnal
        * dow_mult
        * heat_effect
        * cold_effect
        * pres_effect
        * aqi_effect
        * flu_effect
        * holiday_effect
        * event_effect
        * cp_mult
    )
    lam = np.clip(lam, 0.2, None)

    counts = rng.poisson(lam)
    total_events = int(counts.sum())

    # Vectorized expansion of arrivals
    hour_idx = np.repeat(np.arange(n_h), counts)
    base_ts = hourly_ts.to_numpy(dtype="datetime64[ns]")[hour_idx]
    offsets_sec = rng.integers(0, 3600, size=total_events)
    arrival_ts = pd.to_datetime(base_ts + offsets_sec.astype("timedelta64[s]"), utc=True)

    # Triage acuity (1 = highest, 5 = lowest) shifts slightly harsher during flu/AQI/heat surges
    severity_shift = np.clip(
        0.25 * (epi_daily[hour_idx] - 0.05) + 0.0012 * np.maximum(aqi_lag48[hour_idx] - 80.0, 0.0) + 0.006 * np.maximum(heat[hour_idx] - 31.0, 0.0),
        -0.02,
        0.06,
    )
    u = rng.random(total_events)
    p1 = 0.03 + 0.2 * severity_shift
    p2 = p1 + 0.14 + 0.6 * severity_shift
    p3 = p2 + 0.42
    p4 = p3 + 0.28
    triage = np.where(u < p1, 1, np.where(u < p2, 2, np.where(u < p3, 3, np.where(u < p4, 4, 5))))

    amb_prob = np.clip(fac.ambulance_share_base + np.where(triage <= 2, 0.28, -0.06) + 0.15 * severity_shift, 0.05, 0.85)
    is_ambulance = rng.random(total_events) < amb_prob
    arrival_mode = np.where(is_ambulance, "ambulance", "walk_in")

    # Service lines
    service_pool = np.array(["General_ER", "Cardiopulmonary", "Trauma", "Neurology", "Pediatrics"])
    service_probs = np.array([0.48, 0.20, 0.14, 0.08, 0.10])
    service_line = service_pool[rng.choice(len(service_pool), size=total_events, p=service_probs)]

    # ICU admission probability depends strongly on triage acuity, ambulance, flu, AQI, heat, changepoint
    acuity_mult = np.array([0.0, 4.4, 2.3, 0.65, 0.10, 0.02])[triage]
    raw_icu_p = (
        fac.base_icu_admit_prob
        * acuity_mult
        * np.where(is_ambulance, 1.30, 0.90)
        * (1.0 + 1.2 * np.maximum(epi_daily[hour_idx] - 0.05, 0.0))
        * (1.0 + 0.002 * np.maximum(aqi_lag48[hour_idx] - 80.0, 0.0))
        * (1.0 + 0.012 * np.maximum(heat[hour_idx] - 31.0, 0.0))
        + cp_icu_delta[hour_idx] * np.where(triage <= 2, 1.0, 0.2)
    )
    icu_flag = rng.random(total_events) < np.clip(raw_icu_p, 0.002, 0.92)

    # Boarding hours increase nonlinearly when hourly arrival pressure is high
    pressure_ratio = lam[hour_idx] / np.maximum(base_per_hour, 1e-6)
    base_board = np.where(icu_flag, rng.gamma(2.2, 2.1, total_events), rng.gamma(1.3, 0.85, total_events))
    boarding_hours = np.clip(base_board * (0.75 + 0.55 * np.maximum(pressure_ratio - 0.85, 0.0)), 0.1, 48.0)

    # Timestamps for ICU admit, discharge/transfer, and mechanical ventilation
    icu_admit_ts = pd.Series(pd.NaT, index=range(total_events), dtype="datetime64[ns, UTC]")
    discharge_ts = pd.Series(pd.NaT, index=range(total_events), dtype="datetime64[ns, UTC]")
    vent_start_ts = pd.Series(pd.NaT, index=range(total_events), dtype="datetime64[ns, UTC]")
    vent_end_ts = pd.Series(pd.NaT, index=range(total_events), dtype="datetime64[ns, UTC]")

    # Non-ICU ER discharge LOS
    er_los_h = np.clip(rng.lognormal(mean=1.45, sigma=0.55, size=total_events), 0.7, 36.0)
    non_icu_idx = np.where(~icu_flag)[0]
    discharge_ts.iloc[non_icu_idx] = arrival_ts[non_icu_idx] + pd.to_timedelta(er_los_h[non_icu_idx], unit="h")

    # ICU admit after boarding delay; lognormal ICU LOS (~3.8 days median)
    icu_idx = np.where(icu_flag)[0]
    admit_vals = arrival_ts[icu_idx] + pd.to_timedelta(boarding_hours[icu_idx], unit="h")
    icu_los_h = np.clip(rng.lognormal(mean=4.45, sigma=0.68, size=len(icu_idx)), 8.0, 21.0 * 24.0)
    icu_admit_ts.iloc[icu_idx] = admit_vals
    discharge_ts.iloc[icu_idx] = admit_vals + pd.to_timedelta(icu_los_h, unit="h")

    # Ventilation demand for high-acuity ICU patients
    vent_p = np.clip(
        fac.base_vent_prob_given_icu
        * np.where(triage[icu_idx] == 1, 1.32, np.where(triage[icu_idx] == 2, 1.0, 0.55)),
        0.10,
        0.95,
    )
    vent_local = rng.random(len(icu_idx)) < vent_p
    vent_idx = icu_idx[vent_local]
    vent_delay_h = rng.uniform(0.5, 6.0, size=len(vent_idx))
    vent_dur_h = np.clip(icu_los_h[vent_local] * rng.uniform(0.45, 0.90, size=len(vent_idx)), 4.0, 18.0 * 24.0)
    vs_vals = admit_vals[vent_local] + pd.to_timedelta(vent_delay_h, unit="h")
    ve_vals = np.minimum(vs_vals + pd.to_timedelta(vent_dur_h, unit="h"), admit_vals[vent_local] + pd.to_timedelta(icu_los_h[vent_local], unit="h"))
    vent_start_ts.iloc[vent_idx] = vs_vals
    vent_end_ts.iloc[vent_idx] = ve_vals

    # Hashed surrogate IDs (never sequential plaintext MRN)
    salt = f"{fac.facility_id}-{cfg.seed}"
    event_ids = [
        hashlib.sha256(f"{salt}-{i}".encode()).hexdigest()[:16]
        for i in range(total_events)
    ]

    return pd.DataFrame(
        {
            "event_id": event_ids,
            "facility_id": fac.facility_id,
            "arrival_ts": arrival_ts,
            "triage_acuity": triage.astype(int),
            "arrival_mode": arrival_mode,
            "icu_admit_ts": icu_admit_ts,
            "vent_start_ts": vent_start_ts,
            "vent_end_ts": vent_end_ts,
            "discharge_or_transfer_ts": discharge_ts,
            "boarding_hours": np.round(boarding_hours, 2),
            "service_line": service_line,
        }
    )


def generate_synthetic_dataset(
    cfg: SyntheticConfig | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate and validate all synthetic raw tables, optionally saving Parquet files."""
    if cfg is None:
        cfg = load_synthetic_config()
    rng = np.random.default_rng(cfg.seed)

    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D", tz="UTC")
    hourly_ts = pd.date_range(cfg.start_date, periods=cfg.n_days * 24, freq="h", tz="UTC")

    calendar_events = _generate_calendar_events(dates, rng)
    weather_actuals, weather_forecasts, air_quality = _generate_weather_and_aqi(hourly_ts, cfg, rng)
    epi_weekly = _generate_epi_weekly(dates, cfg, rng)
    facility_capacity = _generate_facility_capacity(dates, cfg)
    adt_events = _generate_adt_events(
        hourly_ts, calendar_events, weather_actuals, air_quality, epi_weekly, cfg, rng
    )

    tables = {
        "adt_events": adt_events,
        "weather_actuals": weather_actuals,
        "weather_forecasts": weather_forecasts,
        "air_quality": air_quality,
        "calendar_events": calendar_events,
        "epi_weekly": epi_weekly,
        "facility_capacity": facility_capacity,
    }

    for name, df in tables.items():
        tables[name] = validate_raw_table(name, df)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(out_path / f"{name}.parquet", index=False)

    return tables
