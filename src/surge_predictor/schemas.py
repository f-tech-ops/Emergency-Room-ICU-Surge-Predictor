"""Schema contracts and privacy/de-identification validators for raw and panel tables."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class SchemaValidationError(ValueError):
    """Raised when an input dataset violates required columns, types, or privacy rules."""


@dataclass(frozen=True)
class TableSchema:
    name: str
    required_columns: tuple[str, ...]
    timestamp_columns: tuple[str, ...] = ()
    non_negative_columns: tuple[str, ...] = ()


RAW_SCHEMAS: dict[str, TableSchema] = {
    "adt_events": TableSchema(
        name="adt_events",
        required_columns=(
            "event_id",
            "facility_id",
            "arrival_ts",
            "triage_acuity",
            "arrival_mode",
            "icu_admit_ts",
            "vent_start_ts",
            "vent_end_ts",
            "discharge_or_transfer_ts",
            "boarding_hours",
            "service_line",
        ),
        timestamp_columns=("arrival_ts", "icu_admit_ts", "vent_start_ts", "vent_end_ts", "discharge_or_transfer_ts"),
        non_negative_columns=("boarding_hours",),
    ),
    "weather_actuals": TableSchema(
        name="weather_actuals",
        required_columns=(
            "observed_ts",
            "temp_c",
            "apparent_heat_index",
            "humidity_pct",
            "precip_mm",
            "pressure_hpa",
        ),
        timestamp_columns=("observed_ts",),
        non_negative_columns=("precip_mm",),
    ),
    "weather_forecasts": TableSchema(
        name="weather_forecasts",
        required_columns=(
            "issue_ts",
            "valid_ts",
            "horizon_hours",
            "temp_c",
            "apparent_heat_index",
            "humidity_pct",
            "precip_mm",
            "pressure_hpa",
        ),
        timestamp_columns=("issue_ts", "valid_ts"),
        non_negative_columns=("precip_mm", "horizon_hours"),
    ),
    "air_quality": TableSchema(
        name="air_quality",
        required_columns=("observed_ts", "available_ts", "pm25", "pm10", "aqi"),
        timestamp_columns=("observed_ts", "available_ts"),
        non_negative_columns=("pm25", "pm10", "aqi"),
    ),
    "calendar_events": TableSchema(
        name="calendar_events",
        required_columns=(
            "date",
            "day_of_week",
            "is_holiday",
            "holiday_name",
            "is_payday",
            "is_school_term",
            "event_type",
            "event_scale",
            "transit_disruption_flag",
        ),
        timestamp_columns=("date",),
        non_negative_columns=("event_scale",),
    ),
    "epi_weekly": TableSchema(
        name="epi_weekly",
        required_columns=(
            "epi_week_start",
            "published_ts",
            "flu_positivity_rate",
            "rsv_covid_positivity_rate",
            "wastewater_index",
            "search_trend_proxy",
        ),
        timestamp_columns=("epi_week_start", "published_ts"),
        non_negative_columns=("flu_positivity_rate", "rsv_covid_positivity_rate"),
    ),
    "facility_capacity": TableSchema(
        name="facility_capacity",
        required_columns=(
            "effective_date",
            "facility_id",
            "er_bays",
            "icu_staffed_beds",
            "ventilators",
            "policy_note",
        ),
        timestamp_columns=("effective_date",),
        non_negative_columns=("er_bays", "icu_staffed_beds", "ventilators"),
    ),
}

DEFAULT_BLOCKED_PHI = (
    "mrn",
    "patient_name",
    "first_name",
    "last_name",
    "name",
    "dob",
    "date_of_birth",
    "ssn",
    "social_security",
    "address",
    "street",
    "zip",
    "postal_code",
    "phone",
    "email",
    "medical_record_number",
)


def check_no_phi_columns(df: pd.DataFrame, blocked_columns: list[str] | tuple[str, ...] = DEFAULT_BLOCKED_PHI) -> None:
    """Reject tables containing column names commonly associated with direct PHI."""
    blocked_set = {c.lower() for c in blocked_columns}
    offending = [col for col in df.columns if col.lower() in blocked_set]
    if offending:
        raise SchemaValidationError(
            f"Privacy gate failed: potential PHI column(s) detected: {offending}. "
            "De-identify and drop direct identifiers before ingestion."
        )


def normalize_utc_timestamp(series: pd.Series) -> pd.Series:
    """Convert timestamp series to timezone-aware UTC datetime64[ns, UTC]."""
    return pd.to_datetime(series, utc=True, errors="coerce")


def validate_raw_table(
    name: str,
    df: pd.DataFrame,
    blocked_phi_columns: list[str] | tuple[str, ...] = DEFAULT_BLOCKED_PHI,
) -> pd.DataFrame:
    """Validate required columns, privacy rules, timestamp normalization, and numeric sanity."""
    if name not in RAW_SCHEMAS:
        raise SchemaValidationError(f"Unknown raw table schema: {name}")
    schema = RAW_SCHEMAS[name]
    check_no_phi_columns(df, blocked_phi_columns)

    missing = [col for col in schema.required_columns if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Table '{name}' missing required columns: {missing}")

    out = df.copy()
    for ts_col in schema.timestamp_columns:
        out[ts_col] = normalize_utc_timestamp(out[ts_col])

    for col in schema.non_negative_columns:
        non_null = out[col].dropna()
        if not non_null.empty and (non_null < 0).any():
            raise SchemaValidationError(f"Table '{name}' column '{col}' contains negative values.")

    if name == "adt_events":
        valid_acuity = out["triage_acuity"].dropna().isin([1, 2, 3, 4, 5])
        if not valid_acuity.all():
            raise SchemaValidationError("adt_events.triage_acuity must be integers in {1, 2, 3, 4, 5}.")
        valid_mode = out["arrival_mode"].dropna().isin(["ambulance", "walk_in"])
        if not valid_mode.all():
            raise SchemaValidationError("adt_events.arrival_mode must be 'ambulance' or 'walk_in'.")

    return out


def suppress_small_cells(df: pd.DataFrame, count_columns: list[str], min_cell_count: int = 5) -> pd.DataFrame:
    """Suppress count cells in (0, min_cell_count) before external aggregation/sharing."""
    out = df.copy()
    for col in count_columns:
        if col in out.columns:
            mask = (out[col] > 0) & (out[col] < min_cell_count)
            out.loc[mask, col] = pd.NA
    return out
