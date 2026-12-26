"""Data ingestion utilities supporting Parquet and CSV real de-identified EHR/external exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from surge_predictor.schemas import DEFAULT_BLOCKED_PHI, RAW_SCHEMAS, validate_raw_table


def _load_table_file(base_dir: Path, name: str) -> pd.DataFrame:
    parquet_path = base_dir / f"{name}.parquet"
    csv_path = base_dir / f"{name}.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Could not find table '{name}' in {base_dir} (expected {name}.parquet or {name}.csv)."
    )


def load_raw_tables(
    raw_dir: str | Path,
    blocked_phi_columns: list[str] | tuple[str, ...] = DEFAULT_BLOCKED_PHI,
) -> dict[str, pd.DataFrame]:
    """Load and validate all required raw tables from Parquet or CSV files."""
    base = Path(raw_dir)
    tables: dict[str, pd.DataFrame] = {}
    for name in RAW_SCHEMAS:
        df = _load_table_file(base, name)
        tables[name] = validate_raw_table(name, df, blocked_phi_columns=blocked_phi_columns)
    return tables


def save_raw_tables(tables: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    """Persist validated raw tables as Parquet."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(base / f"{name}.parquet", index=False)
