"""Run Module E (Physical Plantability, Cooling Spillover, Carbon Co-Benefit & Submodular Optimizer)
across all verified real-satellite grids:
1. Eastern Bangkok 500m x 500m (2,150 cells, K=25 + 5-point Pareto Frontier)
2. Chiang Mai 500m x 500m (728 cells, K=15)
3. Khon Kaen 500m x 500m (756 cells, K=15)
4. All-Thailand 5km x 5km (21,201 cells, 77 provinces, K=50)

Saves:
- models/v6_planting_optimizer_results.json
- data/eastern_bangkok_500m_planting_plan.csv
- data/thailand_national_planting_plan.csv
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.planting_optimizer import optimize_planting_network


def main() -> None:
    results = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "grids": {}, "pareto_bkk_500m": []}

    # 1. Eastern Bangkok 500m (K=25, Balanced lambda_C=0.35 + Pareto Frontier)
    print("[1/4] Optimizing Eastern Bangkok 500m x 500m (2,150 real cells, K=25)...", flush=True)
    bkk_df = pd.read_csv(ROOT / "data" / "eastern_bangkok_500m_predictions.csv")
    bkk_enr, bkk_sel, bkk_sum = optimize_planting_network(bkk_df, k_sites=25, carbon_weight=0.35, scale="500m", run_benchmarks=True)
    bkk_enr.to_csv(ROOT / "data" / "eastern_bangkok_500m_planting_plan.csv", index=False, encoding="utf-8-sig")
    results["grids"]["eastern_bangkok_500m"] = bkk_sum

    # Pareto Frontier sweep on Eastern Bangkok 500m (lambda_C from 0.0 to 1.0)
    for lam in [0.0, 0.20, 0.35, 0.55, 0.80, 1.0]:
        _, _, p_sum = optimize_planting_network(bkk_df, k_sites=25, carbon_weight=lam, scale="500m", run_benchmarks=False)
        op = p_sum["optimal_portfolio"]
        results["pareto_bkk_500m"].append(
            {
                "lambda_carbon": lam,
                "network_cooling_impact_uhi_weighted": op["network_cooling_impact_uhi_weighted"],
                "network_person_degc": op["network_person_degc"],
                "total_cooled_residents": op["total_cooled_residents"],
                "total_carbon_tco2_yr": op["total_carbon_tco2_yr"],
                "total_plantable_area_ha": p_sum["total_plantable_area_ha"],
                "total_est_trees": p_sum["total_est_trees"],
            }
        )

    # 2. Chiang Mai 500m (K=15)
    print("[2/4] Optimizing Chiang Mai 500m x 500m (728 real cells, K=15)...", flush=True)
    cm_df = pd.read_csv(ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_predictions.csv")
    _, _, cm_sum = optimize_planting_network(cm_df, k_sites=15, carbon_weight=0.35, scale="500m", run_benchmarks=True)
    results["grids"]["chiang_mai_500m"] = cm_sum

    # 3. Khon Kaen 500m (K=15)
    print("[3/4] Optimizing Khon Kaen 500m x 500m (756 real cells, K=15)...", flush=True)
    kk_df = pd.read_csv(ROOT / "data" / "city_500m_cache" / "khon_kaen_500m_predictions.csv")
    _, _, kk_sum = optimize_planting_network(kk_df, k_sites=15, carbon_weight=0.35, scale="500m", run_benchmarks=True)
    results["grids"]["khon_kaen_500m"] = kk_sum

    # 4. All-Thailand 77 Provinces 5km (21,201 cells, K=50 national hubs)
    print("[4/4] Optimizing All-Thailand 77 Provinces (21,201 real cells, K=50 hubs)...", flush=True)
    nat_df = pd.read_csv(ROOT / "data" / "thailand_v6_national_predictions.csv")
    nat_enr, nat_sel, nat_sum = optimize_planting_network(nat_df, k_sites=50, carbon_weight=0.35, scale="5km", run_benchmarks=True)
    nat_enr.to_csv(ROOT / "data" / "thailand_national_planting_plan.csv", index=False, encoding="utf-8-sig")
    results["grids"]["thailand_national_5km"] = nat_sum

    out_json = ROOT / "models" / "v6_planting_optimizer_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== MODULE E SPATIAL PLANTING OPTIMIZER COMPLETE ===", flush=True)
    for name, s in results["grids"].items():
        op = s["optimal_portfolio"]
        g = s.get("gains_pct", {})
        print(
            f"  {name}: K={s['k_sites']} ({s['total_plantable_area_ha']:.1f} ha, {s['total_est_trees']:,} trees) | "
            f"Cooled Pop={op['total_cooled_residents']:,} | Carbon={op['total_carbon_tco2_yr']:,.1f} tCO2e/yr | "
            f"Cooling Gain vs Random={g.get('cooling_vs_random_pct', 0):+.1f}%, "
            f"vs Highest-LST={g.get('cooling_vs_highest_lst_pct', 0):+.1f}%, "
            f"vs Naive-TopK={g.get('cooling_vs_naive_topk_pct', 0):+.1f}% | "
            f"Carbon vs Random={g.get('carbon_vs_random_pct', 0):+.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
