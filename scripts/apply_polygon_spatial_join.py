"""Recompute FULL All-Thailand National Modeling, UHI, Population Density, Investment Priority,
Tiers, and Module F Forest Encroachment using Official geoBoundaries Thailand ADM1 77-Province
Polygon Spatial Join (no MODIS re-download required — uses existing real satellite observations).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict_thailand_national import run_national_modeling_and_scoring
from src.forest_encroachment import compute_forest_encroachment_scores
from src.thailand_provinces import assign_province_and_region


def main() -> None:
    p_nat = ROOT / "data" / "thailand_v6_national_predictions.csv"
    p_sum = ROOT / "data" / "thailand_v6_national_summary.json"
    old_sum = json.loads(p_sum.read_text(encoding="utf-8"))
    harvest_meta = old_sum.get("harvest_metadata", {})

    df_in = pd.read_csv(p_nat)
    scored_df, summary = run_national_modeling_and_scoring(df_in, harvest_meta)
    summary["province_assignment_method"] = (
        "Official geoBoundaries Thailand ADM1 77-Province Polygon Spatial Join (Public Domain)"
    )
    scored_df.to_csv(p_nat, index=False, encoding="utf-8-sig")
    p_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bkk_p = scored_df.loc[scored_df["province_th"] == "กรุงเทพมหานคร", "investment_priority_score"].mean()
    nb_p = scored_df.loc[scored_df["province_th"] == "นนทบุรี", "investment_priority_score"].mean()
    t1_cnt = int((scored_df["priority_tier"] == "Tier 1: Critical Priority").sum())
    print(
        f"FULL National Recompute Done: 21,201 cells | 77 provinces | Tier 1={t1_cnt} | "
        f"BKK Priority={bkk_p:.2f}, Nonthaburi={nb_p:.2f} | "
        f"Spatial CV MAE={summary['spatial_cv_thermal_metrics']['mae_c']:.3f}°C, "
        f"R²={summary['spatial_cv_thermal_metrics']['r2']:.4f} | "
        f"Top20% vs Random=+{summary['prioritization_benchmark']['v6_gain_vs_random_pct']:.1f}%"
    )

    # Re-run Module F Forest Encroachment cleanly with ADM1 Polygon provinces/regions
    p_for = ROOT / "data" / "thailand_forest_encroachment_national.csv"
    fdf = pd.read_csv(p_for)
    fpth, fpen, frth, _ = assign_province_and_region(fdf["lat"].to_numpy(), fdf["lon"].to_numpy())
    fdf["province_th"] = fpth
    fdf["province_en"] = fpen
    fdf["region_th"] = frth
    fdf_scored, fsum = compute_forest_encroachment_scores(fdf)
    fsum["province_assignment_method"] = (
        "Official geoBoundaries Thailand ADM1 77-Province Polygon Spatial Join (Public Domain)"
    )
    fdf_scored.to_csv(p_for, index=False, encoding="utf-8-sig")
    (ROOT / "data" / "thailand_forest_encroachment_summary.json").write_text(
        json.dumps(fsum, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Module F Done: Critical={fsum['critical_alert_cells']}, High={fsum['high_watch_cells']} | "
        f"Top5={[p['province_th'] for p in fsum['top_15_provinces'][:5]]}"
    )


if __name__ == "__main__":
    main()
