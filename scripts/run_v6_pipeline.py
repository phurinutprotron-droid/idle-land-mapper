"""End-to-End Reproducible Pipeline for Idle Land Mapper 6.0.

Loads real harvested Eastern Bangkok multi-satellite data (2023–2026), runs Modules A–D,
executes all 18 scientific validation experiments, and saves reproducible artifacts to:
- data/eastern_bangkok_v6_scored.csv
- models/v6_experiment_results.json
- models/v6_prioritization_benchmark.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.experiments import run_all_18_experiments


def main() -> None:
    feat_path = ROOT / "data" / "eastern_bangkok_v6_features.csv"
    ts_path = ROOT / "data" / "eastern_bangkok_v6_timeseries.csv"
    legacy_path = ROOT / "data" / "real_thailand_80_features.csv"

    if not feat_path.exists():
        raise FileNotFoundError(f"Missing real dataset: {feat_path}. Run scripts/harvest_eastern_bangkok_real.py first.")

    raw_df = pd.read_csv(feat_path)
    ts_df = pd.read_csv(ts_path)
    legacy_df = pd.read_csv(legacy_path) if legacy_path.exists() else None

    print(f"Running Idle Land Mapper 6.0 Modules A–D & 18 Scientific Experiments on {len(raw_df)} real Eastern Bangkok sites...")
    scored_df, prio_bench, report = run_all_18_experiments(raw_df, ts_df, legacy_80_df=legacy_df, random_state=42)

    scored_out = ROOT / "data" / "eastern_bangkok_v6_scored.csv"
    report_out = ROOT / "models" / "v6_experiment_results.json"
    prio_out = ROOT / "models" / "v6_prioritization_benchmark.csv"

    scored_df.to_csv(scored_out, index=False, encoding="utf-8-sig")
    prio_bench.to_csv(prio_out, index=False, encoding="utf-8-sig")
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== IDLE LAND MAPPER 6.0 — 18 EXPERIMENTS SUMMARY ===")
    print(f"Sites: {report['dataset_summary']['total_real_sites']} | Time-series obs: {report['dataset_summary']['total_timeseries_obs']}")
    ens = report["exp01_real_world_validation"]
    print(f"[Exp 1/7] Spatial CV Soft-Voting Macro-F1 = {ens['macro_f1']} (95% CI: {ens['macro_f1_ci95']}) | BalAcc = {ens['balanced_accuracy']} | PR-AUC = {ens['pr_auc_macro']} | ECE = {ens['ece']}")
    th = report["exp16_environmental_prediction_validation"]
    print(f"[Exp 16]  Thermal LST Spatial CV: MAE = {th['mae_c']}°C | RMSE = {th['rmse_c']}°C | R² = {th['r2']} | PI90 Coverage = {th['empirical_pi90_coverage']} | Moran's I = {th['spatial_residual_morans_i']}")
    gv = report["geei_validation"]
    print(f"[Mod B]   GEEI Sensitivity Spearman rho = {gv['weight_sensitivity_200_runs']['mean_spearman_rho']} | Non-circular Veg-GEEI vs LST rho = {gv['external_validity_non_circular_veg_geei']['vs_mean_lst_spearman_rho']} (p={gv['external_validity_non_circular_veg_geei']['vs_mean_lst_p_value']})")
    ps = report["exp17_prioritization_benchmark"]["summary"]
    print(f"[Exp 17]  Prioritization Top-20% Efficiency Gain: +{ps.get('efficiency_gain_vs_random_pct')}% vs Random | +{ps.get('efficiency_gain_vs_highest_lst_pct')}% vs Highest-LST")
    print(f"Saved -> {scored_out}")
    print(f"Saved -> {report_out}")


if __name__ == "__main__":
    main()
