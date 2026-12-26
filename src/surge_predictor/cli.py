"""Command-line entrypoint for data generation, auditing, backtesting, ablation, and forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from surge_predictor.config import load_config, load_synthetic_config
from surge_predictor.data.audit import run_data_audit
from surge_predictor.data.ingest import load_raw_tables
from surge_predictor.data.panel import build_panel
from surge_predictor.data.synthetic import generate_synthetic_dataset
from surge_predictor.decision.alerts import build_context_flags, evaluate_alert_tier
from surge_predictor.decision.drift import compute_feature_drift, compute_residual_drift
from surge_predictor.evaluation.backtest import run_full_backtest
from surge_predictor.evaluation.explain import compute_shap_summary, run_exogenous_ablation
from surge_predictor.features.builder import build_supervised_dataset
from surge_predictor.models.postprocess import reconstruct_icu_census
from surge_predictor.models.registry import load_model_bundle, save_json

app = typer.Typer(help="Emergency Room & ICU Surge Predictor CLI")
console = Console()


def _raw_dir(cfg_data_dir: Path) -> Path:
    return cfg_data_dir / "raw"


def _proc_dir(cfg_data_dir: Path) -> Path:
    return cfg_data_dir / "processed"


def _build_and_save_panels(tables: dict[str, pd.DataFrame], data_dir: Path) -> dict[str, pd.DataFrame]:
    proc = _proc_dir(data_dir)
    proc.mkdir(parents=True, exist_ok=True)
    p24 = build_panel(tables, granularity="24h")
    p6 = build_panel(tables, granularity="6h")
    p24.to_parquet(proc / "panel_24h.parquet", index=False)
    p6.to_parquet(proc / "panel_6h.parquet", index=False)
    return {"24h": p24, "6h": p6}


@app.command()
def generate(
    config_path: Annotated[str, typer.Option("--config")] = "configs/default.yaml",
    synthetic_config: Annotated[str, typer.Option("--synthetic-config")] = "configs/synthetic.yaml",
) -> None:
    """Generate synthetic raw hospital/external tables and build 24h & 6h panels."""
    cfg = load_config(config_path)
    syn_cfg = load_synthetic_config(synthetic_config)
    raw_dir = _raw_dir(cfg.project.data_dir)
    console.print(f"[bold]Generating synthetic dataset[/bold] ({syn_cfg.preset_name}, {syn_cfg.n_days} days)...")
    tables = generate_synthetic_dataset(syn_cfg, output_dir=raw_dir)
    panels = _build_and_save_panels(tables, cfg.project.data_dir)
    audit = run_data_audit(tables, panels["24h"], panels["6h"])
    save_json(cfg.project.artifacts_dir / "data_audit.json", audit)
    console.print(
        f"[green]Done![/green] Events: {audit['n_adt_events']:,} | "
        f"24h rows: {audit['n_rows_24h']} | 6h rows: {audit['n_rows_6h']} | "
        f"Census max residual: {audit['census_identity_max_abs_residual_24h']}"
    )


@app.command()
def audit(
    config_path: Annotated[str, typer.Option("--config")] = "configs/default.yaml",
) -> None:
    """Validate raw data, rebuild 24h/6h panels, and write data audit report."""
    cfg = load_config(config_path)
    tables = load_raw_tables(_raw_dir(cfg.project.data_dir), cfg.privacy.blocked_phi_columns)
    panels = _build_and_save_panels(tables, cfg.project.data_dir)
    report = run_data_audit(tables, panels["24h"], panels["6h"])
    out_path = save_json(cfg.project.artifacts_dir / "data_audit.json", report)
    console.print(f"[green]Audit saved to[/green] {out_path}")
    console.print(f"Privacy gate passed: {report['privacy_gate_passed']} | Detected step shifts: {len(report['detected_step_shifts'])}")


@app.command()
def backtest(
    config_path: Annotated[str, typer.Option("--config")] = "configs/default.yaml",
    include_sarimax: Annotated[bool, typer.Option("--include-sarimax")] = False,
) -> None:
    """Run purged rolling-origin backtest across 24h/6h panels, targets, and 24/48/72h horizons."""
    cfg = load_config(config_path)
    tables = load_raw_tables(_raw_dir(cfg.project.data_dir), cfg.privacy.blocked_phi_columns)
    proc = _proc_dir(cfg.project.data_dir)
    panels = {
        "24h": pd.read_parquet(proc / "panel_24h.parquet"),
        "6h": pd.read_parquet(proc / "panel_6h.parquet"),
    }
    console.print("[bold]Running purged rolling-origin backtest...[/bold]")
    res = run_full_backtest(
        panels=panels,
        tables=tables,
        cfg=cfg,
        include_sarimax=include_sarimax,
        save_artifacts=True,
    )

    tbl = Table(title="Promotion Gate Summary (LightGBM vs Baselines)")
    tbl.add_column("Gran")
    tbl.add_column("Target")
    tbl.add_column("Horizon")
    tbl.add_column("LGBM MAE", justify="right")
    tbl.add_column("SN MAE", justify="right")
    tbl.add_column("R7 MAE", justify="right")
    tbl.add_column("Lift vs SN", justify="right")
    tbl.add_column("Promoted")
    for p in res.promotion_table:
        tbl.add_row(
            p["granularity"],
            p["target"],
            f"{p['horizon_hours']}h",
            f"{p['lgbm_mae']:.2f}",
            f"{p['sn_mae']:.2f}",
            f"{p['r7_mae']:.2f}",
            f"{p['mae_lift_vs_seasonal_naive_pct']:+.1f}%",
            "[green]YES[/green]" if p["promoted"] else "[yellow]NO[/yellow]",
        )
    console.print(tbl)


@app.command()
def ablate(
    config_path: Annotated[str, typer.Option("--config")] = "configs/default.yaml",
    horizon_hours: Annotated[int, typer.Option("--horizon")] = 48,
) -> None:
    """Compare internal-only vs full exogenous (weather/AQI/epi) LightGBM performance."""
    cfg = load_config(config_path)
    tables = load_raw_tables(_raw_dir(cfg.project.data_dir), cfg.privacy.blocked_phi_columns)
    panel_24h = pd.read_parquet(_proc_dir(cfg.project.data_dir) / "panel_24h.parquet")
    df = run_exogenous_ablation(panel_24h, tables, cfg, horizon_hours=horizon_hours)
    out = cfg.project.artifacts_dir / "exogenous_ablation.csv"
    df.to_csv(out, index=False)
    console.print(f"[green]Exogenous ablation saved to[/green] {out}")
    console.print(df.to_string(index=False))


@app.command()
def predict(
    config_path: Annotated[str, typer.Option("--config")] = "configs/default.yaml",
    granularity: Annotated[str, typer.Option("--granularity")] = "24h",
) -> None:
    """Generate latest 24h/48h/72h forecasts, alert tiers, SHAP drivers, and drift snapshot."""
    cfg = load_config(config_path)
    tables = load_raw_tables(_raw_dir(cfg.project.data_dir), cfg.privacy.blocked_phi_columns)
    panel = pd.read_parquet(_proc_dir(cfg.project.data_dir) / f"panel_{granularity}.parquet")
    art = cfg.project.artifacts_dir
    oof_df = pd.read_parquet(art / "backtest_oof_predictions.parquet")

    # Gather predictions at the latest forecast-issue timestamp
    forecast_rows = []
    icu_p50_map: dict[int, np.ndarray] = {}
    icu_p80_map: dict[int, np.ndarray] = {}
    icu_p90_map: dict[int, np.ndarray] = {}
    drift_reports = []
    shap_top_map: dict[str, list[dict]] = {}
    latest_meta_by_h: dict[int, dict] = {}
    latest_flags_by_h: dict[int, list[str]] = {}

    for t_name in cfg.enabled_targets:
        for h in cfg.horizons_hours:
            try:
                bundle = load_model_bundle(art, granularity, t_name, h)
            except FileNotFoundError:
                continue
            ds = build_supervised_dataset(
                panel=panel,
                tables=tables,
                target_name=t_name,
                horizon_hours=h,
                granularity=granularity,
                drop_na_target=False,
            )
            X_latest = ds.X.iloc[[-1]]
            meta_latest = ds.meta.iloc[-1].to_dict()
            latest_meta_by_h[h] = meta_latest
            latest_flags_by_h[h] = build_context_flags(X_latest.iloc[0].to_dict())

            pred = bundle["model"].predict(X_latest)
            row = {
                "granularity": granularity,
                "target": t_name,
                "horizon_hours": h,
                "issue_ts": pd.Timestamp(meta_latest["issue_ts"]).isoformat(),
                "target_window_end": pd.Timestamp(meta_latest["target_window_end"]).isoformat(),
                "point": round(float(pred.point[0]), 2),
                "p50": round(float(pred.quantiles[0.5][0]), 2),
                "p80": round(float(pred.quantiles[0.8][0]), 2),
                "p90": round(float(pred.quantiles[0.9][0]), 2),
            }
            forecast_rows.append(row)
            if t_name == "icu_net_flow":
                icu_p50_map[h] = pred.quantiles[0.5]
                icu_p80_map[h] = pred.quantiles[0.8]
                icu_p90_map[h] = pred.quantiles[0.9]

            # Drift diagnostics
            recent_n = min(len(ds.X), max(30, cfg.drift.recent_days * (4 if granularity == "6h" else 1)))
            f_drift = compute_feature_drift(bundle["reference_features"], ds.X.iloc[-recent_n:], cfg.drift)
            r_drift = compute_residual_drift(oof_df, granularity, t_name, h, bundle["reference_mae"], cfg.drift)
            r_drift["top_drifted_features"] = f_drift.head(8).to_dict(orient="records")
            drift_reports.append(r_drift)

            # Save SHAP snapshot for 48h horizon (staffing sweet spot)
            if h == 48:
                imp_df, _, _ = compute_shap_summary(bundle["model"], ds.X, top_k=12, max_rows=200)
                shap_top_map[f"{granularity}__{t_name}__h48"] = imp_df.to_dict(orient="records")

    # Compute alert tier per horizon combining all targets
    alert_summary = []
    for h in cfg.horizons_hours:
        meta_h = latest_meta_by_h.get(h, {})
        if not meta_h:
            continue
        er_row = next((r for r in forecast_rows if r["target"] == "er_arrivals" and r["horizon_hours"] == h), None)
        vt_row = next((r for r in forecast_rows if r["target"] == "high_acuity_vent" and r["horizon_hours"] == h), None)
        census_at_t = np.array([float(meta_h["icu_census_at_t"])])
        beds = np.array([float(meta_h["icu_staffed_beds"])])
        _, occ_p80 = reconstruct_icu_census(census_at_t, icu_p80_map, beds, h, granularity=granularity)
        c_p90, occ_p90 = reconstruct_icu_census(census_at_t, icu_p90_map, beds, h, granularity=granularity)
        c_p50, occ_p50 = reconstruct_icu_census(census_at_t, icu_p50_map, beds, h, granularity=granularity)

        # Normalize ER daily vs 6h capacity reference
        er_cap = float(meta_h["er_bays"]) * (4.4 if granularity == "24h" else 1.25)
        decision = evaluate_alert_tier(
            cfg.alerts,
            er_p80=er_row["p80"] if er_row else None,
            er_p90=er_row["p90"] if er_row else None,
            er_capacity_ref=er_cap,
            icu_occ_p80=float(occ_p80[0]),
            icu_occ_p90=float(occ_p90[0]),
            vent_p80=vt_row["p80"] if vt_row else None,
            vent_p90=vt_row["p90"] if vt_row else None,
            ventilators=float(meta_h["ventilators"]),
            er_boarders_at_t=float(meta_h["er_boarders_at_t"]),
            context_flags=latest_flags_by_h.get(h, []),
        )
        alert_summary.append(
            {
                "horizon_hours": h,
                "issue_ts": pd.Timestamp(meta_h["issue_ts"]).isoformat(),
                "target_window_end": pd.Timestamp(meta_h["target_window_end"]).isoformat(),
                "tier": decision.tier,
                "recommended_action": decision.recommended_action,
                "reasons": decision.reasons,
                "disclaimer": decision.disclaimer,
                "icu_census_p50": round(float(c_p50[0]), 1),
                "icu_occ_p50": round(float(occ_p50[0]), 3),
                "icu_occ_p80": round(float(occ_p80[0]), 3),
                "icu_occ_p90": round(float(occ_p90[0]), 3),
                "icu_census_p90": round(float(c_p90[0]), 1),
                "icu_staffed_beds": int(meta_h["icu_staffed_beds"]),
                "er_boarders_at_t": int(meta_h["er_boarders_at_t"]),
            }
        )

    save_json(art / f"latest_forecast_{granularity}.json", {"forecasts": forecast_rows, "alerts": alert_summary})
    save_json(art / f"drift_report_{granularity}.json", drift_reports)
    if shap_top_map:
        save_json(art / f"shap_summary_{granularity}.json", shap_top_map)
    console.print(f"[green]Latest {granularity} forecast, alerts & drift report saved to[/green] {art}")


@app.command("run-all")
def run_all(
    config_path: Annotated[str, typer.Option("--config")] = "configs/default.yaml",
    synthetic_config: Annotated[str, typer.Option("--synthetic-config")] = "configs/synthetic.yaml",
    include_sarimax: Annotated[bool, typer.Option("--include-sarimax")] = False,
) -> None:
    """Run the full end-to-end pipeline: generate -> audit -> backtest -> ablate -> predict (24h & 6h)."""
    generate(config_path=config_path, synthetic_config=synthetic_config)
    backtest(config_path=config_path, include_sarimax=include_sarimax)
    ablate(config_path=config_path, horizon_hours=48)
    predict(config_path=config_path, granularity="24h")
    predict(config_path=config_path, granularity="6h")
    console.print("[bold green]Full pipeline complete![/bold green]")


if __name__ == "__main__":
    app()
