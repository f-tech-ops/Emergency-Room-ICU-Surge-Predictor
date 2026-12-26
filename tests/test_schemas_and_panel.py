"""Tests for raw table schemas, PHI gate, small-cell suppression, and 24h/6h panels."""

from __future__ import annotations

import pandas as pd
import pytest

from surge_predictor.config import load_synthetic_config
from surge_predictor.data.panel import build_panel
from surge_predictor.data.synthetic import generate_synthetic_dataset
from surge_predictor.schemas import (
    SchemaValidationError,
    check_no_phi_columns,
    suppress_small_cells,
)


@pytest.fixture(scope="module")
def sample_tables():
    cfg = load_synthetic_config("configs/synthetic.yaml")
    cfg.n_days = 120
    return generate_synthetic_dataset(cfg)


def test_phi_columns_rejected(sample_tables):
    bad = sample_tables["adt_events"].copy()
    bad["MRN"] = "12345"
    with pytest.raises(SchemaValidationError, match="PHI"):
        check_no_phi_columns(bad)


def test_small_cell_suppression():
    df = pd.DataFrame({"count": [0, 1, 4, 5, 12]})
    out = suppress_small_cells(df, ["count"], min_cell_count=5)
    assert out["count"].iloc[0] == 0
    assert pd.isna(out["count"].iloc[1])
    assert pd.isna(out["count"].iloc[2])
    assert out["count"].iloc[3] == 5
    assert out["count"].iloc[4] == 12


@pytest.mark.parametrize("granularity,expected_step_h", [("24h", 24), ("6h", 6)])
def test_panel_structure_and_census_identity(sample_tables, granularity, expected_step_h):
    panel = build_panel(sample_tables, granularity=granularity)
    assert len(panel) > 0
    # Verify uniform step size
    diffs_h = panel["window_end"].diff().dropna().dt.total_seconds() / 3600.0
    assert (diffs_h == expected_step_h).all()
    # Verify exact census flow balance (icu_census - icu_census_start == icu_net_flow)
    assert (panel["census_flow_residual"].abs() == 0).all()
    assert (panel["er_arrivals"] >= 0).all()
    assert (panel["icu_census"] >= 0).all()
    assert (panel["high_acuity_vent"] >= 0).all()


def test_small_hospital_preset_runs():
    cfg = load_synthetic_config("configs/small_hospital.yaml")
    cfg.n_days = 60
    tables = generate_synthetic_dataset(cfg)
    panel = build_panel(tables, granularity="24h")
    assert panel["facility_id"].iloc[0] == "HOSP_SMALL"
    assert 20 < panel["er_arrivals"].mean() < 120
