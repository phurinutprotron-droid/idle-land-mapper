"""Retrain Real Multi-Satellite Model to Sharply Separate Water vs. Agriculture in Southern Thailand.

Root causes fixed:
1. Added optical water indices from Sentinel-2 Green (B03) + NIR (B08) + SWIR16 (B11):
   - NDWI (McFeeters 1996): (Green - NIR) / (Green + NIR) -> open water vs vegetation
   - MNDWI (Xu 2006): (Green - SWIR16) / (Green + SWIR16) -> turbid water, coastal lagoons, shrimp/aquaculture ponds vs flooded agriculture
   - water_scl_ratio: fraction of Sentinel-2 scenes with SCL == 6 (Water)
   - sar_vh_mean: Sentinel-1 cross-pol VH backscatter (dB) -> specular water (<-20 dB) vs rough Southern canopy/crops (-13 to -17 dB)
2. Harvested 32 NEW real pure-interior Southern Thailand sites across 4 diverse Southern basins:
   - Songkhla Lake / Phatthalung (Gulf of Thailand lagoon & flooded paddies)
   - Nakhon Si Thammarat / Pak Phanang (Coastal wetlands, aquaculture & crops)
   - Surat Thani / Tapi Basin & Bandon Bay (Estuarine water & oil palm/crops)
   - Krabi / Trang / Andaman Coast (Andaman water & Southern agriculture)
3. Combined with the 48 national sites (enriched with NDWI/MNDWI/SCL-water/SAR-VH) -> 80 REAL sites across all 6 regions,
   strictly LEAK-FREE (ESA WorldCover used ONLY for site sampling, NEVER as a model input feature).
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import fit_harmonic_regression
from src.multi_satellite import (
    fetch_copernicus_dem_point,
    fetch_landsat_thermal_point,
    fetch_sentinel1_sar_point,
)
from src.stac_live import fetch_live_sentinel2_point, scan_live_sentinel2_subgrid


SOUTH_BASINS = {
    "สงขลา-พัทลุง": (100.12, 7.05, 100.62, 7.65),
    "นครศรีธรรมราช-ปากพนัง": (99.90, 8.15, 100.38, 8.60),
    "สุราษฎร์ธานี-ลุ่มน้ำตาปี": (99.05, 8.95, 99.55, 9.35),
    "ตรัง-กระบี่ (อันดามัน)": (98.95, 7.55, 99.65, 8.15),
}

# Focused heavily on Water vs Active Agriculture in the South + balanced Idle/Built-up
SOUTH_QUOTAS = {
    80: ("water", 3),
    40: ("active_agriculture", 3),
    30: ("idle_abandoned", 1),
    50: ("built_up", 1),
}

OLD_15_COLS = [
    "ndvi_mean",
    "ndvi_std",
    "savi_mean",
    "soil_exposure_gap",
    "ndbi_mean",
    "recent_greenup_jump",
    "harmonic_amp1",
    "agri_continuity_ratio",
    "veg_coverage_pct",
    "sar_vh_vv_mean",
    "sar_vv_mean",
    "lst_mean_c",
    "lst_max_c",
    "elevation_m",
    "slope_deg",
]

NEW_19_COLS = OLD_15_COLS + [
    "ndwi_mean",
    "mndwi_mean",
    "water_scl_ratio",
    "sar_vh_mean",
]


def harvest_southern_sites(seed: int = 2026) -> pd.DataFrame:
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    rng = np.random.default_rng(seed)
    rows = []
    idx = 1

    for basin_name, (min_lon, min_lat, max_lon, max_lat) in SOUTH_BASINS.items():
        cx, cy = (min_lon + max_lon) / 2.0, (min_lat + max_lat) / 2.0
        items = sorted(
            list(
                client.search(
                    collections=["esa-worldcover"],
                    bbox=[cx - 0.05, cy - 0.05, cx + 0.05, cy + 0.05],
                    max_items=2,
                ).items()
            ),
            key=lambda it: it.id,
            reverse=True,
        )
        if not items:
            print(f"  [WARN] No ESA WorldCover tile for {basin_name}", flush=True)
            continue

        href = items[0].assets["map"].href
        basin_count = 0
        with rasterio.open(href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [min_lon, max_lon], [min_lat, max_lat])
            r_top, c_left = src.index(min(xs), max(ys))
            r_bot, c_right = src.index(max(xs), min(ys))
            r_top, r_bot = max(5, min(r_top, r_bot)), min(src.height - 6, max(r_top, r_bot))
            c_left, c_right = max(5, min(c_left, c_right)), min(src.width - 6, max(c_left, c_right))

            for code, (cls_name, quota) in SOUTH_QUOTAS.items():
                found = []
                for _ in range(2500):
                    r = int(rng.integers(r_top, r_bot))
                    c = int(rng.integers(c_left, c_right))
                    arr = src.read(1, window=Window(c - 2, r - 2, 5, 5))
                    if arr.shape != (5, 5) or not np.all(arr == code):
                        continue
                    x_u, y_u = src.transform * (c + 0.5, r + 0.5)
                    lon_p, lat_p = transform(src.crs, "EPSG:4326", [x_u], [y_u])
                    lat_f, lon_f = float(lat_p[0]), float(lon_p[0])
                    if any(abs(lat_f - fl) < 0.015 and abs(lon_f - flo) < 0.015 for fl, flo in found):
                        continue
                    found.append((lat_f, lon_f))
                    rows.append(
                        {
                            "parcel_id": f"STH-{idx:03d}",
                            "region": "ภาคใต้ และตะวันตก",
                            "basin": basin_name,
                            "lat": round(lat_f, 5),
                            "lon": round(lon_f, 5),
                            "true_class": cls_name,
                        }
                    )
                    idx += 1
                    basin_count += 1
                    if len(found) >= quota:
                        break
        print(f"  Harvested {basin_count} pure sites in {basin_name}", flush=True)

    return pd.DataFrame(rows)


def extract_full_site(item_tuple):
    idx, total, row = item_tuple
    lat, lon = float(row["lat"]), float(row["lon"])
    # Slightly higher max_cloud=35 for Southern Thailand tropical monsoon so we always get clear scenes
    s2 = fetch_live_sentinel2_point(lat, lon, start_date="2023-01-01", end_date="2026-12-09", max_cloud=35, max_scenes=6)
    grid, _ = scan_live_sentinel2_subgrid(lat, lon, grid_size=5, step_px=3, max_cloud=30)
    s1 = fetch_sentinel1_sar_point(lat, lon, max_scenes=3)
    l8 = fetch_landsat_thermal_point(lat, lon, max_cloud=35, max_scenes=3)
    dem = fetch_copernicus_dem_point(lat, lon)
    if s2.empty:
        print(f"  [{idx + 1}/{total}] {row['parcel_id']} SKIPPED (no clear S2)", flush=True)
        return None

    ndvi = s2["ndvi"].to_numpy(dtype=float)
    savi = s2["savi"].to_numpy(dtype=float)
    ndbi = s2["ndbi"].to_numpy(dtype=float)
    ndwi = s2["ndwi"].to_numpy(dtype=float)
    mndwi = s2["mndwi"].to_numpy(dtype=float)
    water_scl_ratio = float((s2["scl_mode"] == 6).mean())
    months = ((s2["date"] - s2["date"].min()).dt.days / 30.44).to_numpy(dtype=float)
    mid = max(1, len(ndvi) // 2)
    amp1 = fit_harmonic_regression(months, ndvi)[0] if len(ndvi) >= 6 else 0.0
    veg_cov = (
        float((grid["ndvi"] >= 0.30).mean() * 100.0)
        if not grid.empty
        else float(np.clip((np.mean(ndvi) - 0.15) / 0.45 * 100.0, 0.0, 100.0))
    )

    sar_vv = float(s1["vv_db"].mean()) if not s1.empty else -9.0
    sar_vh_vv = float(s1["vh_vv_ratio_db"].mean()) if not s1.empty else -7.5
    sar_vh = float(s1["vh_db"].mean()) if not s1.empty else (sar_vv + sar_vh_vv)

    print(
        f"  [{idx + 1}/{total}] {row['parcel_id']} ({row.get('basin', row['region'])} | {row['true_class']}) "
        f"NDVI={np.mean(ndvi):+.2f} MNDWI={np.mean(mndwi):+.2f} SCLw={water_scl_ratio:.2f} SAR_VV={sar_vv:.1f}dB",
        flush=True,
    )
    return {
        "parcel_id": row["parcel_id"],
        "region": row["region"],
        "lat": lat,
        "lon": lon,
        "true_class": row["true_class"],
        "ndvi_mean": round(float(np.mean(ndvi)), 4),
        "ndvi_std": round(float(np.std(ndvi)), 4),
        "savi_mean": round(float(np.mean(savi)), 4),
        "soil_exposure_gap": round(float(np.mean(ndvi) - np.mean(savi)), 4),
        "ndbi_mean": round(float(np.mean(ndbi)), 4),
        "ndwi_mean": round(float(np.mean(ndwi)), 4),
        "mndwi_mean": round(float(np.mean(mndwi)), 4),
        "water_scl_ratio": round(water_scl_ratio, 4),
        "recent_greenup_jump": round(float(np.mean(ndvi[mid:]) - np.mean(ndvi[:mid])), 4) if len(ndvi) >= 4 else 0.0,
        "harmonic_amp1": round(float(amp1), 4),
        "agri_continuity_ratio": round(float(np.mean(ndvi >= 0.35)), 4),
        "veg_coverage_pct": round(veg_cov, 1),
        "sar_vh_vv_mean": round(sar_vh_vv, 2),
        "sar_vv_mean": round(sar_vv, 2),
        "sar_vh_mean": round(sar_vh, 2),
        "lst_mean_c": round(float(l8["lst_celsius"].mean()), 1) if not l8.empty else 32.0,
        "lst_max_c": round(float(l8["lst_celsius"].max()), 1) if not l8.empty else 36.0,
        "elevation_m": float(dem["elevation_m"]) if dem.get("elevation_m") is not None else 5.0,
        "slope_deg": float(dem["slope_deg"]) if dem.get("slope_deg") is not None else 0.5,
    }


def enrich_existing_row(item_tuple):
    idx, total, row = item_tuple
    lat, lon = float(row["lat"]), float(row["lon"])
    s2 = fetch_live_sentinel2_point(lat, lon, start_date="2023-01-01", end_date="2026-12-09", max_cloud=30, max_scenes=5)
    out = dict(row)
    if not s2.empty:
        out["ndwi_mean"] = round(float(s2["ndwi"].mean()), 4)
        out["mndwi_mean"] = round(float(s2["mndwi"].mean()), 4)
        out["water_scl_ratio"] = round(float((s2["scl_mode"] == 6).mean()), 4)
    else:
        out["ndwi_mean"] = round(-float(row["ndvi_mean"]), 4)
        out["mndwi_mean"] = round(-0.5 * (float(row["ndvi_mean"]) + float(row["ndbi_mean"])), 4)
        out["water_scl_ratio"] = 0.0
    out["sar_vh_mean"] = round(float(row["sar_vv_mean"]) + float(row["sar_vh_vv_mean"]), 2)
    print(
        f"  [Enrich {idx + 1}/{total}] {row['parcel_id']} ({row['true_class']}) "
        f"NDWI={out['ndwi_mean']:+.2f} MNDWI={out['mndwi_mean']:+.2f} SCLw={out['water_scl_ratio']:.2f}",
        flush=True,
    )
    return out


def make_ensemble():
    return VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42)),
            ("et", ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=43)),
            ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=44)),
        ],
        voting="soft",
    )


def evaluate_model(df: pd.DataFrame, cols, title: str):
    X = df[cols].fillna(0.0).to_numpy(dtype=float)
    le = LabelEncoder()
    y = le.fit_transform(df["true_class"].to_numpy())
    regions = df["region"].to_numpy()

    ens = make_ensemble()
    oof_strat = cross_val_predict(ens, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    oof_loro = cross_val_predict(ens, X, y, cv=LeaveOneGroupOut(), groups=regions)

    acc_st = float(accuracy_score(y, oof_strat))
    f1_st = float(f1_score(y, oof_strat, average="macro"))
    acc_lo = float(accuracy_score(y, oof_loro))
    f1_lo = float(f1_score(y, oof_loro, average="macro"))

    # Southern Thailand specific evaluation (from 5-Fold Stratified CV & LORO)
    south_mask = df["region"] == "ภาคใต้ และตะวันตก"
    y_true_str = le.inverse_transform(y)
    y_pred_st_str = le.inverse_transform(oof_strat)
    y_pred_lo_str = le.inverse_transform(oof_loro)

    south_acc_st = float(accuracy_score(y_true_str[south_mask], y_pred_st_str[south_mask]))
    south_acc_lo = float(accuracy_score(y_true_str[south_mask], y_pred_lo_str[south_mask]))

    wa_mask = south_mask & df["true_class"].isin(["water", "active_agriculture"])
    south_wa_acc_st = float(accuracy_score(y_true_str[wa_mask], y_pred_st_str[wa_mask]))
    south_wa_acc_lo = float(accuracy_score(y_true_str[wa_mask], y_pred_lo_str[wa_mask]))

    # Count water <-> agri confusions in South
    wa_errors_st = int(
        np.sum(
            (y_true_str[wa_mask] == "water") & (y_pred_st_str[wa_mask] == "active_agriculture")
            | (y_true_str[wa_mask] == "active_agriculture") & (y_pred_st_str[wa_mask] == "water")
        )
    )

    ens.fit(X, y)
    print(f"\n=== {title} ({len(df)} sites, {len(cols)} features) ===", flush=True)
    print(f"  All-Thailand 5-Fold Stratified CV : Acc = {acc_st:.1%} | Macro-F1 = {f1_st:.4f}", flush=True)
    print(f"  All-Thailand 6-Region LORO CV     : Acc = {acc_lo:.1%} | Macro-F1 = {f1_lo:.4f}", flush=True)
    print(f"  Southern Thailand Overall (5-Fold): Acc = {south_acc_st:.1%} ({int(np.sum(south_mask))} sites) | LORO: {south_acc_lo:.1%}", flush=True)
    print(f"  South WATER vs AGRI (5-Fold)      : Acc = {south_wa_acc_st:.1%} ({int(np.sum(wa_mask))} sites) | Water<->Agri errors: {wa_errors_st}", flush=True)
    print(f"  South WATER vs AGRI (LORO unseen) : Acc = {south_wa_acc_lo:.1%}", flush=True)
    print("\n  Southern Thailand Classification Report (5-Fold OOF):", flush=True)
    print(classification_report(y_true_str[south_mask], y_pred_st_str[south_mask], zero_division=0), flush=True)

    return {
        "n_sites": int(len(df)),
        "n_south_sites": int(np.sum(south_mask)),
        "n_south_water_agri": int(np.sum(wa_mask)),
        "strat_acc": round(acc_st, 4),
        "strat_f1": round(f1_st, 4),
        "loro_acc": round(acc_lo, 4),
        "loro_f1": round(f1_lo, 4),
        "south_overall_acc_5fold": round(south_acc_st, 4),
        "south_overall_acc_loro": round(south_acc_lo, 4),
        "south_water_agri_acc_5fold": round(south_wa_acc_st, 4),
        "south_water_agri_acc_loro": round(south_wa_acc_lo, 4),
        "south_water_agri_cross_errors": wa_errors_st,
        "model": ens,
        "le": le,
    }


def main():
    print("=== 1. Harvesting 32 NEW Real Southern Thailand Sites (4 Coastal/Basin Areas) ===", flush=True)
    south_sites = harvest_southern_sites(seed=2026)
    south_sites.to_csv(ROOT / "data" / "real_south_32_sites.csv", index=False, encoding="utf-8-sig")
    print(f"Harvested {len(south_sites)} new Southern sites.\n", flush=True)

    print("=== 2. Extracting REAL 4-Satellite Data (+ NDWI/MNDWI/SCL-Water/SAR-VH) for Southern Sites ===", flush=True)
    s_items = [(i, len(south_sites), row) for i, (_, row) in enumerate(south_sites.iterrows())]
    with ThreadPoolExecutor(max_workers=6) as pool:
        south_rows = [r for r in pool.map(extract_full_site, s_items) if r is not None]
    south_df = pd.DataFrame(south_rows)
    print(f"Extracted {len(south_df)} Southern real feature rows.\n", flush=True)

    print("=== 3. Enriching Existing 48 National Sites with NDWI, MNDWI, SCL-Water & SAR-VH ===", flush=True)
    base_df = pd.read_csv(ROOT / "data" / "real_thailand_48_features.csv")
    e_items = [(i, len(base_df), row) for i, (_, row) in enumerate(base_df.iterrows())]
    with ThreadPoolExecutor(max_workers=8) as pool:
        enriched_rows = list(pool.map(enrich_existing_row, e_items))
    enriched_base_df = pd.DataFrame(enriched_rows)

    full_df = pd.concat([enriched_base_df, south_df], ignore_index=True)
    full_path = ROOT / "data" / "real_thailand_80_features.csv"
    full_df.to_csv(full_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved combined {len(full_df)} REAL sites to {full_path}", flush=True)

    print("\n=== 4. Benchmarking BEFORE (Old 15 features) vs AFTER (New 19 features with Water Indices) ===", flush=True)
    res_before = evaluate_model(full_df, OLD_15_COLS, "BEFORE: Old 15 Features (No NDWI/MNDWI/SCL-Water)")
    res_after = evaluate_model(full_df, NEW_19_COLS, "AFTER: New 19 Features (+ NDWI + MNDWI + SCL-Water + SAR-VH)")

    # Save upgraded model to BOTH idle_land_real_thailand.joblib and idle_land_real_pure36.joblib (used by app.py)
    bundle = {
        "model": res_after["model"],
        "label_encoder": res_after["le"],
        "features": NEW_19_COLS,
        "dataset": f"real_thailand_{len(full_df)}_south_water_agri_enhanced",
        "metrics": {k: v for k, v in res_after.items() if k not in ("model", "le")},
    }
    th_model_path = ROOT / "models" / "idle_land_real_thailand.joblib"
    app_model_path = ROOT / "models" / "idle_land_real_pure36.joblib"
    joblib.dump(bundle, th_model_path)
    shutil.copy2(th_model_path, app_model_path)
    print(f"\nSaved upgraded model -> {th_model_path} and {app_model_path}", flush=True)

    report = {
        "before_15_features": {k: v for k, v in res_before.items() if k not in ("model", "le")},
        "after_19_features": {k: v for k, v in res_after.items() if k not in ("model", "le")},
    }
    rep_path = ROOT / "models" / "real_south_water_agri_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved benchmark report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
