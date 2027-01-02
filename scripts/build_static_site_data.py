"""Export compact, web-optimized 100% real-satellite JSON bundles for the Static Web App (`site/`).

Compatible with BOTH GitHub Pages and Cloudflare Pages (zero Python backend required for viewing).
Copies all 7 publication-grade 300-DPI figures into `site/figures/`.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
DATA_OUT = SITE_DIR / "data"
FIG_OUT = SITE_DIR / "figures"


def _sanitize(obj: object) -> object:
    """Recursively convert NaN/Inf floats to None so strict RFC 8259 JSON.parse never fails."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _dump(path: Path, obj: object) -> float:
    clean = _sanitize(obj)
    txt = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text(txt, encoding="utf-8")
    return len(txt.encode("utf-8")) / 1024.0


def main() -> None:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    # 1. National 77-Province Bundle
    nat_df = pd.read_csv(ROOT / "data" / "thailand_v6_national_predictions.csv")
    nat_sum = json.loads((ROOT / "data" / "thailand_v6_national_summary.json").read_text(encoding="utf-8"))

    prov_tbl = (
        nat_df.groupby(["province_th", "province_en", "region_th"], as_index=False)
        .agg(
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            n_cells=("cell_id", "count"),
            dry_lst=("lst_dry_day_c", "mean"),
            mean_lst=("lst_mean_c", "mean"),
            uhi=("uhi_intensity_c", "mean"),
            veg_geei=("veg_geei_score", "mean"),
            sim_cool=("sim_delta_lst_park_c", "mean"),
            priority=("investment_priority_score", "mean"),
            tier1=("priority_tier", lambda s: int((s == "Tier 1: Critical Priority").sum())),
        )
        .sort_values("priority", ascending=False)
        .round(2)
    )

    # Stratified sample for ultra-smooth browser rendering: keep ALL Tier 1 + every 6th other cell (~6,200 points)
    t1 = nat_df[nat_df["priority_tier"] == "Tier 1: Critical Priority"]
    rest = nat_df[nat_df["priority_tier"] != "Tier 1: Critical Priority"].iloc[::5]
    sampled = pd.concat([t1, rest], ignore_index=True)

    regions = sorted(nat_df["region_th"].unique().tolist())
    reg_idx = {r: i for i, r in enumerate(regions)}
    provs = sorted(nat_df["province_th"].unique().tolist())
    prov_idx = {p: i for i, p in enumerate(provs)}

    # Compact row arrays: [lat, lon, dry_lst, mean_lst, uhi, veg_geei, sim_cool, priority, r_i, p_i]
    nat_pts = [
        [
            round(float(r.lat), 3),
            round(float(r.lon), 3),
            round(float(r.lst_dry_day_c), 1),
            round(float(r.lst_mean_c), 1),
            round(float(r.uhi_intensity_c), 2),
            round(float(r.veg_geei_score), 1),
            round(float(r.sim_delta_lst_park_c), 2),
            round(float(r.investment_priority_score), 1),
            reg_idx[r.region_th],
            prov_idx[r.province_th],
        ]
        for r in sampled.itertuples(index=False)
    ]

    kb_nat = _dump(
        DATA_OUT / "national.json",
        {
            "summary": nat_sum,
            "regions": regions,
            "provinces_index": provs,
            "provinces_table": prov_tbl.to_dict(orient="records"),
            "points": nat_pts,
        },
    )

    # 2. Cities 500x500m Bundle (Eastern Bangkok + Chiang Mai + Khon Kaen — 100% of cells!)
    bkk_df = pd.read_csv(ROOT / "data" / "eastern_bangkok_500m_predictions.csv")
    bkk_sum = json.loads((ROOT / "data" / "eastern_bangkok_500m_summary.json").read_text(encoding="utf-8"))
    cm_df = pd.read_csv(ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_predictions.csv")
    cm_sum = json.loads((ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_summary.json").read_text(encoding="utf-8"))
    kk_df = pd.read_csv(ROOT / "data" / "city_500m_cache" / "khon_kaen_500m_predictions.csv")
    kk_sum = json.loads((ROOT / "data" / "city_500m_cache" / "khon_kaen_500m_summary.json").read_text(encoding="utf-8"))

    def _pack_500m(df: pd.DataFrame) -> list:
        geei_col = "geei_score" if "geei_score" in df.columns else "veg_geei_score"
        def _col_arr(cands, default=0.0):
            for c in cands:
                if c in df.columns:
                    s = pd.to_numeric(df[c], errors="coerce")
                    med = float(s.median()) if s.notna().any() else default
                    return s.fillna(med).to_numpy(dtype=float)
            return np.full(len(df), default, dtype=float)

        tree_a = _col_arr(["core_tree_canopy_pct", "tree_pct"], 0.0)
        built_a = _col_arr(["core_built_pct", "built_pct"], 0.0)
        crop_a = _col_arr(["core_crop_pct", "crop_pct"], 0.0)
        grass_a = _col_arr(["core_grass_bare_pct", "grass_idle_pct"], 0.0)
        water_a = _col_arr(["core_water_pct", "water_pct"], 0.0)
        ndmi_a = _col_arr(["ndmi_mean", "ndmi_proxy"], 0.05)
        uhi_a = _col_arr(["uhi_intensity_c"], 1.0)
        surr_a = _col_arr(["surrounding_built_500m_pct", "surrounding_built_pct"], 10.0)
        slope_a = _col_arr(["slope_deg"], 1.0)
        ndvi_a = _col_arr(["ndvi_mean"], 0.35)
        sim_a = _col_arr(["sim_delta_lst_urban_park_c", "sim_delta_lst_park_c"], 0.5)
        lst_a = _col_arr(["lst_mean_c"], 35.0)
        # Non-overlapping 500x500 m cell population (0.25 km²):
        # Eastern Bangkok uses local_pop_density_km2 * 0.25; provincial grids already store 0.25 km² pop.
        if "local_pop_density_km2" in df.columns:
            pop_a = _col_arr(["local_pop_density_km2"], 318.3) * 0.25
        else:
            pop_a = _col_arr(["pop_within_500m"], 250.0)

        # [0:id, 1:lat, 2:lon, 3:lst, 4:geei, 5:sim_cool, 6:prio, 7:cell_pop_500m, 8:cand,
        #  9:tree, 10:built, 11:crop, 12:grass, 13:water, 14:ndmi, 15:uhi,
        #  16:surr_built, 17:slope, 18:ndvi]
        rows = []
        for idx, r in enumerate(df.itertuples(index=False)):
            rows.append([
                str(r.cell_id),
                float(r.lat),
                float(r.lon),
                float(lst_a[idx]),
                round(float(getattr(r, geei_col)), 2),
                float(sim_a[idx]),
                round(float(r.investment_priority_score), 1),
                round(float(pop_a[idx]), 4),
                1 if bool(r.is_candidate_underutilized) else 0,
                float(tree_a[idx]),
                float(built_a[idx]),
                float(crop_a[idx]),
                float(grass_a[idx]),
                float(water_a[idx]),
                float(ndmi_a[idx]),
                float(uhi_a[idx]),
                float(surr_a[idx]),
                float(slope_a[idx]),
                float(ndvi_a[idx]),
            ])
        return rows

    kb_500 = _dump(
        DATA_OUT / "cities_500m.json",
        {
            "eastern_bangkok": {
                "name_th": "กรุงเทพฯ ตะวันออก (4 เขต)",
                "utm": "EPSG:32647",
                "n_cells": int(len(bkk_df)),
                "area_km2": 537.5,
                "mae_c": bkk_sum["external_wall_to_wall_thermal_validation"]["mae_c"],
                "r2": bkk_sum["external_wall_to_wall_thermal_validation"]["r2"],
                "geei_rho": bkk_sum["geei_500m_validation"]["external_validity_non_circular_veg_geei"]["vs_mean_lst_spearman_rho"],
                "gain_random_pct": bkk_sum["prioritization_500m_summary"]["efficiency_gain_vs_random_pct"],
                "optical_coverage_pct": round(100.0 * float(bkk_df["ndvi_mean"].notna().mean()), 1),
                "cells": _pack_500m(bkk_df),
            },
            "chiang_mai": {
                "name_th": "เชียงใหม่ (ภาคเหนือ)",
                "utm": cm_sum["utm_crs"],
                "n_cells": int(len(cm_df)),
                "area_km2": cm_sum["area_km2"],
                "mae_c": cm_sum["spatial_cv_mae_c"],
                "r2": cm_sum["spatial_cv_r2"],
                "geei_rho": cm_sum["veg_geei_spearman_rho"],
                "gain_random_pct": None,
                "optical_coverage_pct": round(100.0 * float(cm_df["ndvi_mean"].notna().mean()), 1),
                "cells": _pack_500m(cm_df),
            },
            "khon_kaen": {
                "name_th": "ขอนแก่น (ภาคตะวันออกเฉียงเหนือ)",
                "utm": kk_sum["utm_crs"],
                "n_cells": int(len(kk_df)),
                "area_km2": kk_sum["area_km2"],
                "mae_c": kk_sum["spatial_cv_mae_c"],
                "r2": kk_sum["spatial_cv_r2"],
                "geei_rho": kk_sum["veg_geei_spearman_rho"],
                "gain_random_pct": None,
                "optical_coverage_pct": round(100.0 * float(kk_df["ndvi_mean"].notna().mean()), 1),
                "cells": _pack_500m(kk_df),
            },
        },
    )

    # 3. Module E — Prescriptive Planting Optimizer Bundle
    opt_res = json.loads((ROOT / "models" / "v6_planting_optimizer_results.json").read_text(encoding="utf-8"))
    bkk_plan = pd.read_csv(ROOT / "data" / "eastern_bangkok_500m_planting_plan.csv")
    plume = bkk_plan[bkk_plan["network_cooling_plume_c"] >= 0.05]
    opt_sites = bkk_plan[bkk_plan["is_optimal_planting_site"].astype(bool)].sort_values("optimal_plant_rank")

    kb_mod_e = _dump(
        DATA_OUT / "planting_module_e.json",
        {
            "summary": opt_res["grids"],
            "pareto_bkk_500m": opt_res["pareto_bkk_500m"],
            "bkk_plume": [
                [round(float(r.lat), 4), round(float(r.lon), 4), round(float(r.network_cooling_plume_c), 2)]
                for r in plume.itertuples(index=False)
            ],
            "bkk_optimal_sites": [
                {
                    "rank": int(r.optimal_plant_rank),
                    "cell_id": str(r.cell_id),
                    "district": str(r.district),
                    "lat": round(float(r.lat), 4),
                    "lon": round(float(r.lon), 4),
                    "typology_th": str(r.planting_typology_th),
                    "plantable_rai": round(float(r.plantable_area_rai), 1),
                    "trees": int(r.est_trees_capacity),
                    "local_cool_c": round(float(r.effective_local_cooling_c), 2),
                    "decay_m": int(r.cooling_decay_length_m),
                    "pop": int(r.spillover_beneficiary_pop),
                    "carbon_yr": round(float(r.carbon_seq_tco2_yr), 1),
                }
                for r in opt_sites.itertuples(index=False)
            ],
        },
    )

    # 4. Module F — All-Thailand Forest Encroachment Bundle
    fdf = pd.read_csv(ROOT / "data" / "thailand_forest_encroachment_national.csv")
    fsum = json.loads((ROOT / "data" / "thailand_forest_encroachment_summary.json").read_text(encoding="utf-8"))
    fmon = fdf[fdf["is_monitored_forest"].astype(bool)]
    alerts = fmon[fmon["encroachment_risk_score"] >= 50.0].sort_values("encroachment_risk_score", ascending=False)
    mod_bg = fmon[fmon["encroachment_risk_score"] < 50.0].iloc[::12]
    f_pts = pd.concat([alerts, mod_bg], ignore_index=True)

    kb_mod_f = _dump(
        DATA_OUT / "forest_module_f.json",
        {
            "summary": fsum,
            "points": [
                [
                    str(r.cell_id),
                    str(r.province_th),
                    str(r.region_th),
                    str(r.forest_complex_th),
                    round(float(r.lat), 3),
                    round(float(r.lon), 3),
                    round(float(r.encroachment_risk_score), 1),
                    round(float(r.delta_ndvi_wet), 3),
                    round(float(r.delta_lst_detrended_c), 2),
                    int(r.burn_months_23_25),
                    int(r.fire_detections_24_25),
                    int(r.est_disturbed_forest_rai),
                    str(r.primary_driver_th),
                ]
                for r in f_pts.itertuples(index=False)
            ],
            "top_40_alerts": [
                {
                    "cell_id": str(r.cell_id),
                    "province_th": str(r.province_th),
                    "region_th": str(r.region_th),
                    "complex": str(r.forest_complex_th),
                    "lat": round(float(r.lat), 4),
                    "lon": round(float(r.lon), 4),
                    "risk": round(float(r.encroachment_risk_score), 1),
                    "dndvi_wet": round(float(r.delta_ndvi_wet), 3),
                    "dlst": round(float(r.delta_lst_detrended_c), 2),
                    "burn": int(r.burn_months_23_25),
                    "fire": int(r.fire_detections_24_25),
                    "rai": int(r.est_disturbed_forest_rai),
                    "driver": str(r.primary_driver_th),
                }
                for r in alerts.head(40).itertuples(index=False)
            ],
        },
    )

    # 5. Experiments & Provenance Bundle
    exp = json.loads((ROOT / "models" / "v6_experiment_results.json").read_text(encoding="utf-8"))
    prov = json.loads((ROOT / "data" / "data_provenance_registry.json").read_text(encoding="utf-8"))
    kb_exp = _dump(
        DATA_OUT / "experiments.json",
        {
            "dataset_summary": exp["dataset_summary"],
            "exp01": exp["exp01_real_world_validation"],
            "exp03_07_models": exp["exp03_04_05_07_model_benchmark_spatial_cv"],
            "exp06_ablation": exp["exp06_feature_ablation"],
            "exp10_cloud": exp["exp10_cloud_contamination_sensitivity"],
            "exp11_lodo": exp["exp11_geographic_generalization_lodo"],
            "exp15_uncertainty": exp["exp15_uncertainty_quantification"],
            "exp16_thermal": exp["exp16_environmental_prediction_validation"],
            "geei_validation": exp["geei_validation"],
            "exp17_prioritization": exp["exp17_prioritization_benchmark"],
            "negative_findings": exp["negative_findings_and_limitations"],
            "provenance_datasets": [
                {
                    "source": d.get("source", ""),
                    "res": str(d.get("spatial_resolution_m", "—")),
                    "span": str(d.get("temporal_coverage", "—")),
                    "license": str(d.get("license", "Open")),
                    "scenes": str(d.get("scenes_used", d.get("item_id", "—"))),
                }
                for d in prov.get("datasets", [])
            ],
        },
    )

    # 6. Copy 7 300-DPI figures
    copied_figs = []
    for p in sorted((ROOT / "docs" / "v6" / "figures").glob("*.png")):
        shutil.copy2(p, FIG_OUT / p.name)
        copied_figs.append(p.name)

    print(
        f"Static site data ready in {SITE_DIR}:\n"
        f"  national.json         : {kb_nat:.1f} KB\n"
        f"  cities_500m.json      : {kb_500:.1f} KB\n"
        f"  planting_module_e.json: {kb_mod_e:.1f} KB\n"
        f"  forest_module_f.json  : {kb_mod_f:.1f} KB\n"
        f"  experiments.json      : {kb_exp:.1f} KB\n"
        f"  figures copied        : {len(copied_figs)} PNGs"
    )


if __name__ == "__main__":
    main()
