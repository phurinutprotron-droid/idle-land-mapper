"""Leak-Free Real-Data Benchmark on 36 Pure Interior Central Thailand Sites.

Labels: ESA WorldCover 10m pure 5x5 interior sites (9 active_agriculture, 9 idle_abandoned, 9 built_up, 9 water).
Features: Strictly INDEPENDENT physical satellites (Sentinel-2 + Sentinel-1 SAR + Landsat 8/9 Thermal + Copernicus DEM).
ESA WorldCover features and constant metadata are EXCLUDED to guarantee 0% data leakage.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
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


S2_COLS = [
    "ndvi_mean",
    "ndvi_std",
    "savi_mean",
    "soil_exposure_gap",
    "ndbi_mean",
    "recent_greenup_jump",
    "harmonic_amp1",
    "agri_continuity_ratio",
    "veg_coverage_pct",
]

FOUR_SAT_COLS = S2_COLS + [
    "sar_vh_vv_mean",
    "sar_vv_mean",
    "lst_mean_c",
    "lst_max_c",
    "elevation_m",
    "slope_deg",
]


def extract_one(item_tuple):
    idx, row = item_tuple
    lat, lon = float(row["lat"]), float(row["lon"])
    s2 = fetch_live_sentinel2_point(lat, lon, start_date="2023-01-01", end_date="2026-12-09", max_cloud=25, max_scenes=5)
    grid, _ = scan_live_sentinel2_subgrid(lat, lon, grid_size=5, step_px=3)
    s1 = fetch_sentinel1_sar_point(lat, lon, max_scenes=3)
    l8 = fetch_landsat_thermal_point(lat, lon, max_scenes=3)
    dem = fetch_copernicus_dem_point(lat, lon)
    if s2.empty:
        return None

    ndvi = s2["ndvi"].to_numpy(dtype=float)
    savi = s2["savi"].to_numpy(dtype=float)
    ndbi = s2["ndbi"].to_numpy(dtype=float)
    months = ((s2["date"] - s2["date"].min()).dt.days / 30.44).to_numpy(dtype=float)
    mid = max(1, len(ndvi) // 2)
    amp1 = fit_harmonic_regression(months, ndvi)[0] if len(ndvi) >= 6 else 0.0
    veg_cov = float((grid["ndvi"] >= 0.30).mean() * 100.0) if not grid.empty else float(np.clip((np.mean(ndvi) - 0.15) / 0.45 * 100.0, 0, 100))

    # Spatial quadrant block for leak-free Spatial CV
    q_lat = "N" if lat >= 13.90 else "S"
    q_lon = "E" if lon >= 100.55 else "W"

    print(f"  Done [{idx + 1}/36] {row['parcel_id']} ({row['true_class']}) | NDVI={np.mean(ndvi):.2f}, LST={l8['lst_celsius'].mean() if not l8.empty else 0:.1f}C", flush=True)
    return {
        "parcel_id": row["parcel_id"],
        "lat": lat,
        "lon": lon,
        "spatial_quadrant": f"{q_lat}{q_lon}",
        "true_class": row["true_class"],
        "ndvi_mean": round(float(np.mean(ndvi)), 4),
        "ndvi_std": round(float(np.std(ndvi)), 4),
        "savi_mean": round(float(np.mean(savi)), 4),
        "soil_exposure_gap": round(float(np.mean(ndvi) - np.mean(savi)), 4),
        "ndbi_mean": round(float(np.mean(ndbi)), 4),
        "recent_greenup_jump": round(float(np.mean(ndvi[mid:]) - np.mean(ndvi[:mid])), 4) if len(ndvi) >= 4 else 0.0,
        "harmonic_amp1": round(float(amp1), 4),
        "agri_continuity_ratio": round(float(np.mean(ndvi >= 0.35)), 4),
        "veg_coverage_pct": round(veg_cov, 1),
        "sar_vh_vv_mean": round(float(s1["vh_vv_ratio_db"].mean()), 2) if not s1.empty else -7.5,
        "sar_vv_mean": round(float(s1["vv_db"].mean()), 2) if not s1.empty else -9.0,
        "lst_mean_c": round(float(l8["lst_celsius"].mean()), 1) if not l8.empty else 36.0,
        "lst_max_c": round(float(l8["lst_celsius"].max()), 1) if not l8.empty else 40.0,
        "elevation_m": float(dem["elevation_m"]) if dem.get("elevation_m") is not None else 10.0,
        "slope_deg": float(dem["slope_deg"]) if dem.get("slope_deg") is not None else 1.5,
    }


def eval_cv(df: pd.DataFrame, cols, name: str):
    X = df[cols].fillna(0.0).to_numpy(dtype=float)
    le = LabelEncoder()
    y = le.fit_transform(df["true_class"].to_numpy())
    groups = df["spatial_quadrant"].to_numpy()

    ens = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
            ("et", ExtraTreesClassifier(n_estimators=250, class_weight="balanced", random_state=43)),
        ],
        voting="soft",
    )
    oof_strat = cross_val_predict(ens, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    oof_spat = cross_val_predict(ens, X, y, cv=GroupKFold(n_splits=min(4, len(np.unique(groups)))), groups=groups)

    acc_st, f1_st = float(accuracy_score(y, oof_strat)), float(f1_score(y, oof_strat, average="macro"))
    acc_sp, f1_sp = float(accuracy_score(y, oof_spat)), float(f1_score(y, oof_spat, average="macro"))
    ens.fit(X, y)

    print(f"\n=== {name} ({len(cols)} features) ===")
    print(f"  5-Fold Stratified CV : Accuracy = {acc_st:.1%} | Macro-F1 = {f1_st:.4f}")
    print(f"  4-Quadrant Spatial CV: Accuracy = {acc_sp:.1%} | Macro-F1 = {f1_sp:.4f}")
    print(classification_report(le.inverse_transform(y), le.inverse_transform(oof_spat), zero_division=0))
    return {"strat_acc": round(acc_st, 4), "strat_f1": round(f1_st, 4), "spatial_acc": round(acc_sp, 4), "spatial_f1": round(f1_sp, 4), "model": ens, "le": le}


def main():
    sites = pd.read_csv(ROOT / "data" / "real_pure_36_sites.csv")
    cache = ROOT / "data" / "real_pure_36_features.csv"

    print(f"Extracting REAL 4-satellite features (S2 + S1 SAR + Landsat Thermal + DEM) for {len(sites)} pure sites...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for r in pool.map(extract_one, list(sites.iterrows())) if r is not None]
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} real 4-satellite rows to {cache}")

    r_s2 = eval_cv(df, S2_COLS, "Model A: Sentinel-2 Optical Only")
    r_4s = eval_cv(df, FOUR_SAT_COLS, "Model B: 4 Independent Satellites (S2 + S1 SAR + Landsat Thermal + DEM)")

    joblib.dump({"model": r_4s["model"], "label_encoder": r_4s["le"], "features": FOUR_SAT_COLS}, ROOT / "models" / "idle_land_real_pure36.joblib")
    rep = {
        "n_sites": len(df),
        "s2_only": {k: v for k, v in r_s2.items() if k not in ("model", "le")},
        "four_satellites": {k: v for k, v in r_4s.items() if k not in ("model", "le")},
    }
    (ROOT / "models" / "real_pure36_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved leak-free real model & report to D:\\Projects\\idle-land-mapper\\models")


if __name__ == "__main__":
    main()
