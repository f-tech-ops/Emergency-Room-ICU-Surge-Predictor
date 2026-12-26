# Emergency Room & ICU Surge Predictor

A machine learning forecasting and decision-support system for short-horizon hospital strain (**24h, 48h, and 72h** horizons across **24h daily** and **6h sub-daily** windows), designed to help administrators pre-allocate nursing shifts, ICU/step-down beds, and ventilators ahead of bottlenecks.

> **Decision Support Notice:** Outputs are strictly framed as planning guidance using de-identified data — never automated staffing mandates.

---

## Features & Architecture

- **Targets:**
  - `er_arrivals` — non-negative count modeled with LightGBM Poisson/Tweedie + Quantile (`P50/P80/P90`)
  - `icu_net_flow` — signed flow (`admissions − discharges/transfers`) modeled with Huber + Quantile regression, then reconstructed into non-negative `icu_census` and `icu_occupancy_rate`
  - `high_acuity_vent` — active ventilated/high-acuity patient demand (gracefully skipped if vent logs are absent)
- **Strict Zero-Leakage Design:**
  - **Dual weather vintage contract:** backtests use `weather_forecasts` issued at `issue_ts <= t`, never realized future weather.
  - **Epidemiology publication lag:** weekly sentinel/wastewater proxies are filtered strictly by `published_ts <= t`.
  - **Purged rolling-origin CV:** `train_label_max_end <= val_issue_start` (purge gap `>= horizon_hours`).
  - **Automated perturbation tests:** `tests/test_no_leakage.py` verifies future corruption leaves features at `t` bit-for-bit identical.
- **Baselines & Promotion Gate:** Seasonal Naive (`t - 7d`) and Rolling 7-day Average (with residual quantile bands). Optional `SARIMAX` benchmark (`--include-sarimax`) and convex ensemble.
- **Risk-Aware Metrics:** MAE, RMSE, sMAPE, configurable asymmetric under-prediction cost (`3:1`), Pinball loss & empirical coverage at `P50/P80/P90`, and top-decile Surge Recall / Precision / PR-AUC (thresholds fit strictly on training folds).
- **Decision Layer & Monitoring:**
  - Deterministic **Normal / Watch / Surge** alert tiers driven by `P80/P90` projections + active ER boarders + exogenous flags.
  - Feature drift (**PSI** & two-sample **KS-test**) + rolling residual bias & coverage drift alerts.
  - **4-page Streamlit dashboard** with Plotly uncertainty fan charts, SHAP drivers, backtest forensics, and drift/audit views.
- **Privacy Gate:** Rejects direct PHI column names (`mrn`, `name`, `dob`, `ssn`, etc.) at ingestion, hashes surrogate event IDs, and provides small-cell suppression (`min_cell_count = 5`).

---

## Quickstart

```bash
# 1. Install into a virtual environment
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run the full end-to-end pipeline (synthetic 3y tertiary hospital)
.venv/bin/surge-predictor run-all

# Optional: include SARIMAX benchmark + ensemble
.venv/bin/surge-predictor backtest --include-sarimax

# Optional: generate small-hospital noisy-count preset
.venv/bin/surge-predictor generate --synthetic-config configs/small_hospital.yaml

# 3. Launch the Streamlit decision-support dashboard
.venv/bin/streamlit run app/streamlit_app.py

# 4. Run unit & leakage tests
.venv/bin/pytest
```

---

## Swapping in Real De-identified Hospital Data

Place your Parquet or CSV exports in `data/raw/` matching the schemas in `src/surge_predictor/schemas.py`:

| File | Required Columns |
| :--- | :--- |
| `adt_events.parquet` | `event_id`, `facility_id`, `arrival_ts`, `triage_acuity`, `arrival_mode`, `icu_admit_ts`, `vent_start_ts`, `vent_end_ts`, `discharge_or_transfer_ts`, `boarding_hours`, `service_line` |
| `weather_actuals.parquet` | `observed_ts`, `temp_c`, `apparent_heat_index`, `humidity_pct`, `precip_mm`, `pressure_hpa` |
| `weather_forecasts.parquet` | `issue_ts`, `valid_ts`, `horizon_hours`, `temp_c`, `apparent_heat_index`, `humidity_pct`, `precip_mm`, `pressure_hpa` |
| `air_quality.parquet` | `observed_ts`, `available_ts`, `pm25`, `pm10`, `aqi` |
| `calendar_events.parquet` | `date`, `day_of_week`, `is_holiday`, `holiday_name`, `is_payday`, `is_school_term`, `event_type`, `event_scale`, `transit_disruption_flag` |
| `epi_weekly.parquet` | `epi_week_start`, `published_ts`, `flu_positivity_rate`, `rsv_covid_positivity_rate`, `wastewater_index`, `search_trend_proxy` |
| `facility_capacity.parquet` | `effective_date`, `facility_id`, `er_bays`, `icu_staffed_beds`, `ventilators`, `policy_note` |

Then run:
```bash
.venv/bin/surge-predictor audit
.venv/bin/surge-predictor backtest
.venv/bin/surge-predictor predict --granularity 24h
.venv/bin/surge-predictor predict --granularity 6h
```

---

## Repository Structure

```text
configs/          # default.yaml, synthetic.yaml, small_hospital.yaml
src/surge_predictor/
  data/           # synthetic.py, ingest.py, panel.py (24h & 6h), audit.py
  features/       # calendar, temporal/flow-balance, exogenous (vintage weather/AQI/epi)
  models/         # baselines, LightGBM (point + quantile), optional SARIMAX, postprocess, registry
  evaluation/     # purged rolling CV, metrics, backtest runner, SHAP/ablation/forensics
  decision/       # alert tier engine (Normal/Watch/Surge), PSI/KS & residual drift monitor
  cli.py          # Typer CLI entrypoint
app/              # 4-page Streamlit dashboard
tests/            # schema/panel, zero-leakage, CV purge, models/metrics, alerts/drift
```
