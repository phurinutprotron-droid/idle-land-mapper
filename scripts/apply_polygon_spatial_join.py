"""Apply official geoBoundaries Thailand ADM1 77-Province Polygon Spatial Join
to national prediction and Module F forest encroachment datasets, then recompute
provincial/regional summaries cleanly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forest_encroachment import compute_forest_encroachment_scores
from src.thailand_provinces import assign_province_and_region


def main() -> None:
    # 1. All-Thailand 5x5 km National Predictions (21,201 cells)
    p_nat = ROOT / "data" / "thailand_v6_national_predictions.csv"
    df = pd.read_csv(p_nat)
    old_prov = df["province_th"].copy()
    pth, pen, rth, _ = assign_province_and_region(df["lat"].to_numpy(), df["lon"].to_numpy())
    changed = int((old_prov.to_numpy() != pth).sum())
    df["province_th"] = pth
    df["province_en"] = pen
    df["region_th"] = rth
    df.to_csv(p_nat, index=False, encoding="utf-8-sig")
    print(
        f"National 21,201 cells Polygon Spatial Join: {changed:,} border cells corrected "
        f"({100.0 * changed / len(df):.1f}%), unique provinces={df['province_th'].nunique()}/77"
    )

    p_sum = ROOT / "data" / "thailand_v6_national_summary.json"
    s = json.loads(p_sum.read_text(encoding="utf-8"))
    reg_m = {}
    for reg, grp in df.groupby("region_th"):
        reg_m[reg] = {
            "n_cells": int(len(grp)),
            "mae_c": round(float(mean_absolute_error(grp["lst_mean_c"], grp["predicted_lst_c"])), 3),
            "r2": round(float(r2_score(grp["lst_mean_c"], grp["predicted_lst_c"])), 4),
            "mean_dry_lst_c": round(float(grp["lst_dry_day_c"].mean()), 2),
            "tier1_cells": int((grp["priority_tier"] == "Tier 1: Critical Priority").sum()),
        }
    s["region_metrics"] = reg_m
    s["province_assignment_method"] = (
        "Official geoBoundaries Thailand ADM1 77-Province Polygon Spatial Join (Public Domain)"
    )
    p_sum.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. All-Thailand Module F Forest Encroachment (21,201 cells)
    p_for = ROOT / "data" / "thailand_forest_encroachment_national.csv"
    fdf = pd.read_csv(p_for)
    old_fp = fdf["province_th"].copy()
    fpth, fpen, frth, _ = assign_province_and_region(fdf["lat"].to_numpy(), fdf["lon"].to_numpy())
    fchanged = int((old_fp.to_numpy() != fpth).sum())
    fdf["province_th"] = fpth
    fdf["province_en"] = fpen
    fdf["region_th"] = frth
    fdf_scored, fsum = compute_forest_encroachment_scores(fdf)
    fdf_scored.to_csv(p_for, index=False, encoding="utf-8-sig")
    fsum["province_assignment_method"] = (
        "Official geoBoundaries Thailand ADM1 77-Province Polygon Spatial Join (Public Domain)"
    )
    (ROOT / "data" / "thailand_forest_encroachment_summary.json").write_text(
        json.dumps(fsum, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    top5 = [p["province_th"] for p in fsum["top_15_provinces"][:5]]
    print(
        f"Forest Encroachment Polygon Spatial Join: {fchanged:,} cells corrected | "
        f"Critical={fsum['critical_alert_cells']}, High={fsum['high_watch_cells']} | Top5={top5}"
    )


if __name__ == "__main__":
    main()
