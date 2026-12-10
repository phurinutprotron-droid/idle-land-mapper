"""All-Thailand (6 Regions) Leak-Free Real Multi-Satellite Benchmark (48 pure interior sites).

1. Samples 48 pure 50m x 50m interior sites (2 per class x 4 classes x 6 regions) from ESA WorldCover 10m.
2. Extracts REAL data from 4 independent satellites (Sentinel-2 + Sentinel-1 SAR + Landsat 8/9 Thermal + Copernicus DEM).
   (ESA WorldCover is strictly EXCLUDED from input features to prevent any data leakage.)
3. Evaluates BOTH 5-Fold Stratified CV AND Strict Leave-One-Region-Out (6-Region Spatial CV)
   comparing Sentinel-2 Only vs. 4 Independent Satellites across all 6 regions of Thailand!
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


REGIONS_BBOX = {
    "กรุงเทพฯ และปริมณฑล": (100.35, 13.60, 100.80, 14.08),
    "ภาคกลาง": (100.05, 14.20, 100.75, 14.85),
    "ภาคตะวันออก (EEC)": (100.90, 12.70, 101.45, 13.40),
    "ภาคเหนือ": (98.85, 18.55, 99.25, 19.00),
    "ภาคตะวันออกเฉียงเหนือ": (102.60, 16.20, 103.10, 16.65),
    "ภาคใต้ และตะวันตก": (100.25, 6.90, 100.68, 7.35),  # Songkhla / Hat Yai basin
}

TARGET_CLASSES = {
    40: "active_agriculture",
    30: "idle_abandoned",
    50: "built_up",
    80: "water",
}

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


def harvest_national_pure_sites(per_class_per_region: int = 2, seed: int = 101) -> pd.DataFrame:
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    rng = np.random.default_rng(seed)
    rows = []
    idx = 1

    for region_name, (min_lon, min_lat, max_lon, max_lat) in REGIONS_BBOX.items():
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
            print(f"  [WARN] No ESA tile for {region_name}")
            continue

        href = items[0].assets["map"].href
        reg_count = 0
        with rasterio.open(href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [min_lon, max_lon], [min_lat, max_lat])
            r_top, c_left = src.index(min(xs), max(ys))
            r_bot, c_right = src.index(max(xs), min(ys))
            r_top, r_bot = max(5, min(r_top, r_bot)), min(src.height - 6, max(r_top, r_bot))
            c_left, c_right = max(5, min(c_left, c_right)), min(src.width - 6, max(c_left, c_right))

            for code, cls_name in TARGET_CLASSES.items():
                found = []
                for _ in range(1200):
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
                            "parcel_id": f"TH-{idx:03d}",
                            "region": region_name,
                            "lat": round(lat_f, 5),
                            "lon": round(lon_f, 5),
                            "true_class": cls_name,
                        }
                    )
                    idx += 1
                    reg_count += 1
                    if len(found) >= per_class_per_region:
                        break
        print(f"  Harvested {reg_count} pure sites in {region_name}", flush=True)

    return pd.DataFrame(rows)


def extract_one(item_tuple):
    idx, total, row = item_tuple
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

    print(
        f"  [{idx + 1}/{total}] {row['parcel_id']} ({row['region']} | {row['true_class']}) "
        f"NDVI={np.mean(ndvi):.2f} SAR={s1['vh_vv_ratio_db'].mean() if not s1.empty else -7.5:.1f}dB "
        f"LST={l8['lst_celsius'].mean() if not l8.empty else 36.0:.1f}C DEM={dem.get('elevation_m')}m",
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


def eval_national(df: pd.DataFrame, cols, name: str):
    X = df[cols].fillna(0.0).to_numpy(dtype=float)
    le = LabelEncoder()
    y = le.fit_transform(df["true_class"].to_numpy())
    regions = df["region"].to_numpy()

    ens = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
            ("et", ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=43)),
        ],
        voting="soft",
    )
    oof_strat = cross_val_predict(ens, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    oof_loro = cross_val_predict(ens, X, y, cv=LeaveOneGroupOut(), groups=regions)

    acc_st, f1_st = float(accuracy_score(y, oof_strat)), float(f1_score(y, oof_strat, average="macro"))
    acc_lo, f1_lo = float(accuracy_score(y, oof_loro)), float(f1_score(y, oof_loro, average="macro"))
    ens.fit(X, y)

    print(f"\n=== {name} ({len(cols)} features) ===")
    print(f"  5-Fold Stratified CV        : Accuracy = {acc_st:.1%} | Macro-F1 = {f1_st:.4f}")
    print(f"  Leave-One-Region-Out (6 Reg): Accuracy = {acc_lo:.1%} | Macro-F1 = {f1_lo:.4f}")
    print(classification_report(le.inverse_transform(y), le.inverse_transform(oof_loro), zero_division=0))

    # Per-region Leave-One-Region-Out accuracy
    tmp = df.copy()
    tmp["pred_loro"] = le.inverse_transform(oof_loro)
    tmp["correct"] = tmp["pred_loro"] == tmp["true_class"]
    reg_acc = tmp.groupby("region")["correct"].agg(["count", "sum", "mean"])
    reg_acc["acc_pct"] = (reg_acc["mean"] * 100.0).round(1)
    print("  Per-Region Leave-One-Region-Out Accuracy:")
    print(reg_acc[["count", "sum", "acc_pct"]].to_string())

    return {
        "strat_acc": round(acc_st, 4),
        "strat_f1": round(f1_st, 4),
        "loro_acc": round(acc_lo, 4),
        "loro_f1": round(f1_lo, 4),
        "per_region": reg_acc["acc_pct"].to_dict(),
        "model": ens,
        "le": le,
    }


def main():
    print("=== 1. Harvesting 48 Pure Interior Sites Across ALL 6 Regions of Thailand ===", flush=True)
    sites = harvest_national_pure_sites(per_class_per_region=2, seed=101)
    sites.to_csv(ROOT / "data" / "real_thailand_48_sites.csv", index=False, encoding="utf-8-sig")
    print(f"Total harvested: {len(sites)} pure sites across {sites['region'].nunique()} regions\n", flush=True)

    print("=== 2. Extracting REAL 4 Independent Satellites (S2 + S1 SAR + Landsat Thermal + DEM) ===", flush=True)
    items = [(i, len(sites), row) for i, (_, row) in enumerate(sites.iterrows())]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [r for r in pool.map(extract_one, items) if r is not None]
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "real_thailand_48_features.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} real All-Thailand 4-satellite rows to data/real_thailand_48_features.csv", flush=True)

    print("\n=== 3. Running Leak-Free National Evaluation (5-Fold CV & Leave-One-Region-Out CV) ===")
    r_s2 = eval_national(df, S2_COLS, "Model A: Sentinel-2 Optical Only")
    r_4s = eval_national(df, FOUR_SAT_COLS, "Model B: 4 Independent Satellites (S2 + S1 SAR + Landsat Thermal + DEM)")

    # Save as both national model and update the live model used by app.py!
    bundle = {"model": r_4s["model"], "label_encoder": r_4s["le"], "features": FOUR_SAT_COLS}
    joblib.dump(bundle, ROOT / "models" / "idle_land_real_thailand.joblib")
    joblib.dump(bundle, ROOT / "models" / "idle_land_real_pure36.joblib")

    rep = {
        "n_sites": len(df),
        "n_regions": int(df["region"].nunique()),
        "s2_only": {k: v for k, v in r_s2.items() if k not in ("model", "le")},
        "four_satellites": {k: v for k, v in r_4s.items() if k not in ("model", "le")},
    }
    (ROOT / "models" / "real_thailand_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved All-Thailand real 4-satellite model & report to D:\\Projects\\idle-land-mapper\\models")


if __name__ == "__main__":
    main()
