"""Rolling-origin backtesting engine, baseline promotion gate, and final model refit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from surge_predictor.config import AppConfig
from surge_predictor.evaluation.cv import build_rolling_cv_folds
from surge_predictor.evaluation.metrics import evaluate_predictions
from surge_predictor.features.builder import build_supervised_dataset
from surge_predictor.models.baselines import make_rolling_7d_mean, make_seasonal_naive
from surge_predictor.models.lgbm_model import LightGBMForecaster
from surge_predictor.models.registry import save_json, save_model_bundle
from surge_predictor.models.sarimax_model import SARIMAXForecaster, blend_forecasts


@dataclass
class BacktestResult:
    summary_df: pd.DataFrame
    fold_metrics_df: pd.DataFrame
    oof_df: pd.DataFrame
    promotion_table: list[dict[str, Any]]


def run_backtest_for_task(
    panel: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    cfg: AppConfig,
    granularity: str,
    target_name: str,
    horizon_hours: int,
    include_exogenous: bool = True,
    include_sarimax: bool | None = None,
    save_artifacts: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    """Run purged rolling CV for one ``(granularity, target, horizon)`` tuple."""
    t_cfg = cfg.targets[target_name]
    use_sarimax = cfg.modeling.include_sarimax if include_sarimax is None else include_sarimax

    ds = build_supervised_dataset(
        panel=panel,
        tables=tables,
        target_name=target_name,
        horizon_hours=horizon_hours,
        granularity=granularity,
        include_exogenous=include_exogenous,
        drop_na_target=True,
    )

    folds = build_rolling_cv_folds(
        issue_ts=ds.meta["issue_ts"],
        target_window_end=ds.meta["target_window_end"],
        horizon_hours=horizon_hours,
        n_splits=cfg.cv.n_splits,
        mode=cfg.cv.mode,
        val_window_days=cfg.cv.val_window_days,
        min_train_days=cfg.cv.min_train_days,
        rolling_train_days=cfg.cv.rolling_train_days,
    )

    under_w = cfg.asymmetric_cost.under_prediction_weight
    over_w = cfg.asymmetric_cost.over_prediction_weight
    model_names = ["seasonal_naive", "rolling_7d_mean", "lightgbm"]
    if use_sarimax:
        model_names.extend(["sarimax", "ensemble_lgbm_sarimax"])

    fold_rows: list[dict[str, Any]] = []
    oof_records: list[pd.DataFrame] = []

    for f in folds:
        X_tr, y_tr = ds.X.iloc[f.train_idx], ds.y.iloc[f.train_idx].to_numpy(dtype=float)
        X_va, y_va = ds.X.iloc[f.val_idx], ds.y.iloc[f.val_idx].to_numpy(dtype=float)
        meta_tr, meta_va = ds.meta.iloc[f.train_idx], ds.meta.iloc[f.val_idx]

        # Surge threshold computed strictly from training fold history (never val/test!)
        surge_thresh = float(np.nanquantile(y_tr, cfg.cv.surge_quantile))

        sn = make_seasonal_naive(cfg.quantiles, t_cfg.clip_min).fit(y_tr, meta_tr)
        r7 = make_rolling_7d_mean(cfg.quantiles, t_cfg.clip_min).fit(y_tr, meta_tr)
        lgbm = LightGBMForecaster(
            point_objective=t_cfg.point_objective,
            tweedie_variance_power=t_cfg.tweedie_variance_power,
            quantiles=cfg.quantiles,
            clip_min=t_cfg.clip_min,
            lgbm_params=cfg.modeling.lgbm_params,
            early_stopping_rounds=cfg.modeling.early_stopping_rounds,
            recency_half_life_days=cfg.modeling.recency_half_life_days,
            surge_sample_weight_boost=cfg.modeling.surge_sample_weight_boost,
        ).fit(X_tr, y_tr, meta_tr["issue_ts"])

        preds_map = {
            "seasonal_naive": sn.predict(meta_va),
            "rolling_7d_mean": r7.predict(meta_va),
            "lightgbm": lgbm.predict(X_va),
        }

        if use_sarimax:
            sx = SARIMAXForecaster(
                granularity=granularity,
                horizon_hours=horizon_hours,
                quantiles=cfg.quantiles,
                clip_min=t_cfg.clip_min,
            ).fit(X_tr, y_tr)
            sx_pred = sx.predict(X_va)
            preds_map["sarimax"] = sx_pred
            preds_map["ensemble_lgbm_sarimax"] = blend_forecasts(
                preds_map["lightgbm"], sx_pred, w_primary=0.80, clip_min=t_cfg.clip_min
            )

        for mname, out in preds_map.items():
            metrics = evaluate_predictions(
                y_true=y_va,
                y_point=out.point,
                quantiles=out.quantiles,
                surge_threshold=surge_thresh,
                under_weight=under_w,
                over_weight=over_w,
            )
            row = {
                "granularity": granularity,
                "target": target_name,
                "horizon_hours": horizon_hours,
                "model": mname,
                "fold": f.fold,
                "purge_gap_hours": f.purge_gap_hours,
                "val_start": f.val_issue_start.isoformat(),
                "val_end": f.val_issue_end.isoformat(),
                "include_exogenous": include_exogenous,
                **metrics,
            }
            fold_rows.append(row)

            rec = meta_va[
                [
                    "facility_id",
                    "issue_ts",
                    "target_window_end",
                    "horizon_hours",
                    "granularity",
                    "icu_census_at_t",
                    "icu_staffed_beds",
                    "er_bays",
                    "ventilators",
                    "er_boarders_at_t",
                    "actual_icu_census_target",
                ]
            ].copy()
            rec["target"] = target_name
            rec["model"] = mname
            rec["fold"] = f.fold
            rec["y_true"] = y_va
            rec["y_pred"] = out.point
            rec["surge_threshold"] = surge_thresh
            rec["include_exogenous"] = include_exogenous
            for q in sorted(cfg.quantiles):
                q_label = f"p{int(round(q * 100))}"
                rec[q_label] = out.quantiles[q]
            oof_records.append(rec)

    oof_df = pd.concat(oof_records, ignore_index=True)

    # Aggregate OOF metrics across all rolling folds per model
    summary_rows: list[dict[str, Any]] = []
    for mname in model_names:
        sub = oof_df[oof_df["model"] == mname]
        q_dict = {q: sub[f"p{int(round(q * 100))}"].to_numpy(dtype=float) for q in sorted(cfg.quantiles)}
        # Use row-level training-fold surge thresholds for fair pooled recall/precision
        m_fold = [r for r in fold_rows if r["model"] == mname]
        overall = evaluate_predictions(
            y_true=sub["y_true"].to_numpy(dtype=float),
            y_point=sub["y_pred"].to_numpy(dtype=float),
            quantiles=q_dict,
            surge_threshold=None,
            under_weight=under_w,
            over_weight=over_w,
        )
        # Average fold-level surge metrics (each computed against its own causal training P90)
        for key in ("surge_recall", "surge_precision", "surge_f1", "surge_fpr", "surge_pr_auc"):
            vals = [r[key] for r in m_fold if np.isfinite(r.get(key, np.nan))]
            overall[key] = float(np.mean(vals)) if vals else float("nan")

        summary_rows.append(
            {
                "granularity": granularity,
                "target": target_name,
                "horizon_hours": horizon_hours,
                "model": mname,
                "n_folds": len(folds),
                "include_exogenous": include_exogenous,
                **overall,
            }
        )

    # Promotion gate check: LightGBM vs both baselines
    by_model = {r["model"]: r for r in summary_rows}
    lgb_r = by_model["lightgbm"]
    sn_r = by_model["seasonal_naive"]
    r7_r = by_model["rolling_7d_mean"]
    beats_mae = (lgb_r["mae"] < sn_r["mae"]) and (lgb_r["mae"] < r7_r["mae"])
    beats_p80 = (lgb_r["pinball_p80"] < sn_r["pinball_p80"]) and (lgb_r["pinball_p80"] < r7_r["pinball_p80"])
    beats_p90 = (lgb_r["pinball_p90"] < sn_r["pinball_p90"]) and (lgb_r["pinball_p90"] < r7_r["pinball_p90"])
    mae_lift_vs_sn = 100.0 * (sn_r["mae"] - lgb_r["mae"]) / max(sn_r["mae"], 1e-6)
    mae_lift_vs_r7 = 100.0 * (r7_r["mae"] - lgb_r["mae"]) / max(r7_r["mae"], 1e-6)

    promo = {
        "granularity": granularity,
        "target": target_name,
        "horizon_hours": horizon_hours,
        "promoted": bool(beats_mae and (beats_p80 or beats_p90)),
        "beats_baselines_mae": bool(beats_mae),
        "beats_baselines_p80": bool(beats_p80),
        "beats_baselines_p90": bool(beats_p90),
        "mae_lift_vs_seasonal_naive_pct": round(mae_lift_vs_sn, 2),
        "mae_lift_vs_rolling_7d_pct": round(mae_lift_vs_r7, 2),
        "lgbm_mae": round(lgb_r["mae"], 3),
        "sn_mae": round(sn_r["mae"], 3),
        "r7_mae": round(r7_r["mae"], 3),
    }

    # Refit final production LightGBM bundle on all available historical rows
    if save_artifacts and include_exogenous:
        final_model = LightGBMForecaster(
            point_objective=t_cfg.point_objective,
            tweedie_variance_power=t_cfg.tweedie_variance_power,
            quantiles=cfg.quantiles,
            clip_min=t_cfg.clip_min,
            lgbm_params=cfg.modeling.lgbm_params,
            early_stopping_rounds=cfg.modeling.early_stopping_rounds,
            recency_half_life_days=cfg.modeling.recency_half_life_days,
            surge_sample_weight_boost=cfg.modeling.surge_sample_weight_boost,
        ).fit(ds.X, ds.y.to_numpy(dtype=float), ds.meta["issue_ts"])

        ref_rows = min(len(ds.X), max(180, cfg.drift.reference_days * (4 if granularity == "6h" else 1)))
        ref_X = ds.X.iloc[-ref_rows:].copy()
        bundle = {
            "model": final_model,
            "feature_columns": ds.feature_columns,
            "granularity": granularity,
            "target_name": target_name,
            "horizon_hours": horizon_hours,
            "reference_features": ref_X,
            "reference_mae": lgb_r["mae"],
            "training_surge_threshold": float(np.nanquantile(ds.y.to_numpy(dtype=float), cfg.cv.surge_quantile)),
            "promoted": promo["promoted"],
        }
        save_model_bundle(cfg.project.artifacts_dir, granularity, target_name, horizon_hours, bundle)

    return summary_rows, fold_rows, oof_df, promo


def run_full_backtest(
    panels: dict[str, pd.DataFrame],
    tables: dict[str, pd.DataFrame],
    cfg: AppConfig,
    granularities: list[str] | None = None,
    targets: list[str] | None = None,
    horizons_hours: list[int] | None = None,
    include_sarimax: bool | None = None,
    save_artifacts: bool = True,
) -> BacktestResult:
    """Execute rolling CV backtest across all requested granularities, targets, and horizons."""
    grans = granularities or list(cfg.granularities)
    tgts = targets or cfg.enabled_targets
    hors = horizons_hours or list(cfg.horizons_hours)

    all_summary: list[dict[str, Any]] = []
    all_folds: list[dict[str, Any]] = []
    all_oof: list[pd.DataFrame] = []
    all_promos: list[dict[str, Any]] = []

    for g in grans:
        panel = panels[g]
        for t_name in tgts:
            if t_name == "high_acuity_vent" and not bool(panel["has_vent_data"].iloc[0]):
                continue
            for h in hors:
                s_rows, f_rows, oof_df, promo = run_backtest_for_task(
                    panel=panel,
                    tables=tables,
                    cfg=cfg,
                    granularity=g,
                    target_name=t_name,
                    horizon_hours=h,
                    include_exogenous=True,
                    include_sarimax=include_sarimax,
                    save_artifacts=save_artifacts,
                )
                all_summary.extend(s_rows)
                all_folds.extend(f_rows)
                all_oof.append(oof_df)
                all_promos.append(promo)

    summary_df = pd.DataFrame(all_summary)
    fold_metrics_df = pd.DataFrame(all_folds)
    oof_full = pd.concat(all_oof, ignore_index=True)

    if save_artifacts:
        art = Path(cfg.project.artifacts_dir)
        art.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(art / "backtest_summary.csv", index=False)
        fold_metrics_df.to_csv(art / "backtest_fold_metrics.csv", index=False)
        oof_full.to_parquet(art / "backtest_oof_predictions.parquet", index=False)
        save_json(art / "promotion_gate.json", all_promos)

    return BacktestResult(
        summary_df=summary_df,
        fold_metrics_df=fold_metrics_df,
        oof_df=oof_full,
        promotion_table=all_promos,
    )
