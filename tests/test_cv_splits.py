"""Tests guaranteeing strict purge gaps >= horizon across expanding and rolling CV splits."""

from __future__ import annotations

import pandas as pd
import pytest

from surge_predictor.evaluation.cv import build_rolling_cv_folds


@pytest.mark.parametrize("mode", ["expanding", "rolling"])
@pytest.mark.parametrize("horizon_hours", [24, 48, 72])
def test_cv_folds_enforce_purge_gap(mode, horizon_hours):
    issue_ts = pd.date_range("2023-01-15", periods=900, freq="D", tz="UTC")
    target_end = issue_ts + pd.Timedelta(hours=horizon_hours)

    folds = build_rolling_cv_folds(
        issue_ts=pd.Series(issue_ts),
        target_window_end=pd.Series(target_end),
        horizon_hours=horizon_hours,
        n_splits=5,
        mode=mode,
        val_window_days=60,
        min_train_days=400,
        rolling_train_days=500,
    )
    assert len(folds) >= 4
    for f in folds:
        assert f.purge_gap_hours >= horizon_hours
        assert f.train_label_max_end <= f.val_issue_start
        assert len(set(f.train_idx).intersection(set(f.val_idx))) == 0
