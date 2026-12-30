"""All-Thailand v6.0 Real Multi-Satellite Prediction & Environmental Opportunity System.

Scales Idle Land Mapper 6.0 across ALL OF THAILAND (21,201 real 5x5 km cells, ~530,025 km²,
covering all 77 provinces and 6 geographic regions) with ZERO fabricated observations.

Real Satellite Data Fusion:
1. ESA WorldCover 10m (data/thailand_5x5km_real_grid.csv)
   -> Real built-up, cropland, grass/idle, tree, water % + 15km spatial neighborhood built-up.
2. NASA MODIS Terra/Aqua Land Surface Temperature (modis-11A2-061, 1 km 8-day COG, 5 tiles)
   -> Dry season daytime LST, Wet season daytime LST, Nighttime LST, Seasonal Amp, Regional UHI (°C).
3. NASA MODIS Vegetation Indices (modis-13A1-061, 500 m 16-day COG, 5 tiles)
   -> Dry/Wet NDVI, Mean EVI, Seasonal NDVI Amplitude, SWIR/NIR Moisture Proxy (NDMI), Veg Persistence.
4. Copernicus DEM GLO-90 (cop-dem-glo-90)
   -> Elevation (m) across all 21,201 cells to model Thailand's North-South topographic lapse rate.

Leakage-Free Scientific Modeling & Prioritization:
- 5-Fold Nationwide Spatial GroupKFold (0.5° x 0.5° ~ 55x55 km macro-blocks) Thermal Ensemble
  (Random Forest + Extra Trees + Ridge) predicting observed MODIS LST from physical land-cover/VI/DEM.
- Per-Region Spatial Generalization Audit across all 6 regions of Thailand.
- Non-Circular Veg-GEEI (0-100) externally validated against observed MODIS LST (Spearman rho).
- Counterfactual Cooling Simulation (Tree Canopy & Urban Green Restoration ΔLST °C + 90% PI).
- Nationwide Environmental Investment Prioritization (Tier 1-4) benchmarked against Random,
  Highest-LST, Lowest-NDVI, and Population-First baselines across all 77 provinces.

Outputs:
- data/thailand_v6_national_predictions.csv
- data/thailand_v6_national_summary.json
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff")

import numpy as np
import pandas as pd
import planetary_computer as pc
import rasterio
from pystac_client import Client
from rasterio.warp import transform
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.thailand_provinces import REGIONS_ORDER, assign_province_and_region

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TH_BBOX = [97.35, 5.60, 105.65, 20.46]

NATIONAL_THERMAL_FEATURES = [
    "ndvi_mean",
    "evi_mean",
    "ndvi_amp",
    "ndmi_proxy",
    "veg_persistence",
    "built_pct",
    "tree_pct",
    "crop_pct",
    "grass_idle_pct",
    "water_pct",
    "surrounding_built_pct",
    "elevation_m",
    "lat",
    "lon",
]


def _sample_modis_asset_over_points(
    items: List[Any],
    asset_key: str,
    lats: np.ndarray,
    lons: np.ndarray,
    scale: float,
    offset: float,
    valid_min: float,
    valid_max: float,
    max_per_tile: int = 3,
) -> np.ndarray:
    """Sample a MODIS Sinusoidal COG asset across all 21,201 points using direct array indexing."""
    # Group items by MODIS tile (e.g. h27v07), pick up to max_per_tile evenly spaced scenes per tile
    by_tile: Dict[str, List[Any]] = {}
    for it in sorted(items, key=lambda x: x.datetime or datetime.min.replace(tzinfo=timezone.utc)):
        parts = it.id.split(".")
        tile = parts[2] if len(parts) > 2 else it.id
        by_tile.setdefault(tile, []).append(it)

    selected_items: List[Any] = []
    for tile, t_items in sorted(by_tile.items()):
        if len(t_items) <= max_per_tile:
            selected_items.extend(t_items)
        else:
            idxs = np.linspace(0, len(t_items) - 1, max_per_tile, dtype=int)
            selected_items.extend([t_items[i] for i in idxs])

    n_pts = len(lats)
    val_sum = np.zeros(n_pts, dtype=np.float64)
    val_cnt = np.zeros(n_pts, dtype=np.int32)

    # Pre-transform points once per unique CRS
    crs_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _read_one(item: Any) -> Tuple[np.ndarray, np.ndarray] | None:
        asset = item.assets.get(asset_key)
        if asset is None:
            return None
        try:
            with rasterio.open(asset.href) as src:
                crs_str = src.crs.to_string()
                if crs_str not in crs_cache:
                    xs, ys = transform("EPSG:4326", src.crs, lons.tolist(), lats.tolist())
                    crs_cache[crs_str] = (np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
                xs, ys = crs_cache[crs_str]

                b = src.bounds
                in_b = (xs >= b.left) & (xs <= b.right) & (ys >= b.bottom) & (ys <= b.top)
                if not np.any(in_b):
                    return None

                idx_in = np.where(in_b)[0]
                arr = src.read(1)
                inv = ~src.transform
                cols_f, rows_f = inv * (xs[idx_in], ys[idx_in])
                rows = np.clip(np.floor(rows_f).astype(np.int32), 0, src.height - 1)
                cols = np.clip(np.floor(cols_f).astype(np.int32), 0, src.width - 1)
                raw = arr[rows, cols].astype(np.float64)
                vals = raw * scale + offset
                good = np.isfinite(vals) & (raw != (src.nodata if src.nodata is not None else -999999)) & (vals >= valid_min) & (vals <= valid_max)
                if not np.any(good):
                    return None
                return idx_in[good], vals[good]
        except Exception as exc:
            print(f"    [WARN] Failed {item.id}/{asset_key}: {exc}", flush=True)
            return None

    # First prime CRS cache sequentially on first item so threads share it safely
    if selected_items:
        first_res = _read_one(selected_items[0])
        if first_res is not None:
            idx_g, v_g = first_res
            val_sum[idx_g] += v_g
            val_cnt[idx_g] += 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_read_one, selected_items[1:]):
            if res is not None:
                idx_g, v_g = res
                val_sum[idx_g] += v_g
                val_cnt[idx_g] += 1

    out = np.full(n_pts, np.nan, dtype=np.float64)
    ok = val_cnt > 0
    out[ok] = val_sum[ok] / val_cnt[ok]
    return out


def harvest_modis_and_dem_national(base_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Harvest real MODIS LST (1km), MODIS NDVI/EVI/NIR/MIR (500m), and Copernicus DEM (90m) for all 21,201 cells."""
    client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)
    lats = base_df["lat"].to_numpy(dtype=np.float64)
    lons = base_df["lon"].to_numpy(dtype=np.float64)
    df = base_df.copy()

    print("[1/4] Fetching NASA MODIS 11A2 (1 km 8-day LST) Dry & Wet seasons across Thailand...", flush=True)
    lst_dry_items = list(
        client.search(
            collections=["modis-11A2-061"],
            bbox=TH_BBOX,
            datetime="2025-02-15/2025-04-30",
            max_items=120,
        ).items()
    )
    lst_wet_items = list(
        client.search(
            collections=["modis-11A2-061"],
            bbox=TH_BBOX,
            datetime="2024-08-01/2024-10-31",
            max_items=120,
        ).items()
    )
    print(f"      Found {len(lst_dry_items)} dry-season and {len(lst_wet_items)} wet-season MODIS LST items.", flush=True)

    df["lst_dry_day_c"] = _sample_modis_asset_over_points(
        lst_dry_items, "LST_Day_1km", lats, lons, scale=0.02, offset=-273.15, valid_min=15.0, valid_max=60.0, max_per_tile=4
    )
    df["lst_wet_day_c"] = _sample_modis_asset_over_points(
        lst_wet_items, "LST_Day_1km", lats, lons, scale=0.02, offset=-273.15, valid_min=15.0, valid_max=55.0, max_per_tile=4
    )
    df["lst_night_c"] = _sample_modis_asset_over_points(
        lst_dry_items, "LST_Night_1km", lats, lons, scale=0.02, offset=-273.15, valid_min=5.0, valid_max=40.0, max_per_tile=3
    )

    print(
        f"      LST coverage -> dry: {df['lst_dry_day_c'].notna().mean()*100:.1f}%, "
        f"wet: {df['lst_wet_day_c'].notna().mean()*100:.1f}%, night: {df['lst_night_c'].notna().mean()*100:.1f}%",
        flush=True,
    )

    print("[2/4] Fetching NASA MODIS 13A1 (500 m 16-day NDVI/EVI/NIR/MIR) Dry & Wet seasons...", flush=True)
    vi_dry_items = list(
        client.search(
            collections=["modis-13A1-061"],
            bbox=TH_BBOX,
            datetime="2025-02-01/2025-04-30",
            max_items=100,
        ).items()
    )
    vi_wet_items = list(
        client.search(
            collections=["modis-13A1-061"],
            bbox=TH_BBOX,
            datetime="2024-08-01/2024-10-31",
            max_items=100,
        ).items()
    )
    print(f"      Found {len(vi_dry_items)} dry-season and {len(vi_wet_items)} wet-season MODIS VI items.", flush=True)

    df["ndvi_dry"] = _sample_modis_asset_over_points(
        vi_dry_items, "500m_16_days_NDVI", lats, lons, scale=0.0001, offset=0.0, valid_min=-0.2, valid_max=1.0, max_per_tile=3
    )
    df["ndvi_wet"] = _sample_modis_asset_over_points(
        vi_wet_items, "500m_16_days_NDVI", lats, lons, scale=0.0001, offset=0.0, valid_min=-0.2, valid_max=1.0, max_per_tile=3
    )
    evi_dry = _sample_modis_asset_over_points(
        vi_dry_items, "500m_16_days_EVI", lats, lons, scale=0.0001, offset=0.0, valid_min=-0.2, valid_max=1.0, max_per_tile=3
    )
    evi_wet = _sample_modis_asset_over_points(
        vi_wet_items, "500m_16_days_EVI", lats, lons, scale=0.0001, offset=0.0, valid_min=-0.2, valid_max=1.0, max_per_tile=3
    )
    nir_dry = _sample_modis_asset_over_points(
        vi_dry_items, "500m_16_days_NIR_reflectance", lats, lons, scale=0.0001, offset=0.0, valid_min=0.001, valid_max=1.0, max_per_tile=2
    )
    mir_dry = _sample_modis_asset_over_points(
        vi_dry_items, "500m_16_days_MIR_reflectance", lats, lons, scale=0.0001, offset=0.0, valid_min=0.001, valid_max=1.0, max_per_tile=2
    )

    df["ndvi_mean"] = np.nanmean(np.column_stack([df["ndvi_dry"], df["ndvi_wet"]]), axis=1)
    df["evi_mean"] = np.nanmean(np.column_stack([evi_dry, evi_wet]), axis=1)
    df["ndvi_amp"] = np.abs(df["ndvi_wet"] - df["ndvi_dry"])
    df["ndmi_proxy"] = (nir_dry - mir_dry) / (nir_dry + mir_dry + 1e-6)
    df["veg_persistence"] = (
        (df["ndvi_dry"].fillna(0) >= 0.35).astype(float) * 0.5
        + (df["ndvi_wet"].fillna(0) >= 0.35).astype(float) * 0.5
    )

    print(
        f"      NDVI coverage -> dry: {df['ndvi_dry'].notna().mean()*100:.1f}%, "
        f"wet: {df['ndvi_wet'].notna().mean()*100:.1f}%, mean: {df['ndvi_mean'].notna().mean()*100:.1f}%",
        flush=True,
    )

    print("[3/4] Fetching Copernicus DEM GLO-90 elevation across all 21,201 cells...", flush=True)
    dem_items = list(client.search(collections=["cop-dem-glo-90"], bbox=TH_BBOX, max_items=150).items())
    elev = np.full(len(df), np.nan, dtype=np.float64)

    def _read_dem(item: Any) -> Tuple[np.ndarray, np.ndarray] | None:
        asset = item.assets.get("data")
        if asset is None:
            return None
        try:
            with rasterio.open(asset.href) as src:
                b = src.bounds
                in_b = (lons >= b.left) & (lons <= b.right) & (lats >= b.bottom) & (lats <= b.top)
                if not np.any(in_b):
                    return None
                idx_in = np.where(in_b)[0]
                # Read downsampled 120x120 overview (~1 km per 1° tile) for fast nationwide elevation
                arr = src.read(1, out_shape=(120, 120))
                rows = np.clip(((b.top - lats[idx_in]) / (b.top - b.bottom) * 120.0).astype(np.int32), 0, 119)
                cols = np.clip(((lons[idx_in] - b.left) / (b.right - b.left) * 120.0).astype(np.int32), 0, 119)
                vals = arr[rows, cols].astype(np.float64)
                good = np.isfinite(vals) & (vals >= -50.0) & (vals <= 3000.0)
                return idx_in[good], vals[good]
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        for res in pool.map(_read_dem, dem_items):
            if res is not None:
                idx_g, v_g = res
                elev[idx_g] = v_g

    df["elevation_m"] = elev
    print(f"      DEM coverage -> {df['elevation_m'].notna().mean()*100:.1f}% ({len(dem_items)} tiles)", flush=True)

    meta = {
        "harvested_at_utc": datetime.now(timezone.utc).isoformat(),
        "modis_11a2_dry_scenes": len(lst_dry_items),
        "modis_11a2_wet_scenes": len(lst_wet_items),
        "modis_13a1_dry_scenes": len(vi_dry_items),
        "modis_13a1_wet_scenes": len(vi_wet_items),
        "cop_dem_glo90_tiles": len(dem_items),
        "sources": [
            "ESA WorldCover 10m v2.0 (Microsoft Planetary Computer)",
            "NASA MODIS Terra/Aqua LST 8-Day 1 km — modis-11A2-061 (Wet Aug–Oct 2024 & Dry Feb–Apr 2025)",
            "NASA MODIS Terra/Aqua Vegetation Indices 16-Day 500 m — modis-13A1-061 (2024–2025)",
            "Copernicus DEM GLO-90 (European Space Agency / Microsoft Planetary Computer)",
        ],
    }
    return df, meta


def run_national_modeling_and_scoring(df: pd.DataFrame, harvest_meta: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run leakage-free Nationwide Spatial GroupKFold modeling, Veg-GEEI, Simulation, and Prioritization."""
    print("[4/4] Running Nationwide Spatial GroupKFold Modeling, Veg-GEEI, Simulation & Prioritization...", flush=True)
    out = df.copy()

    # 1. Assign exact Thai province (77 provinces) & 6-region taxonomy
    prov_th, prov_en, reg_th, base_pop = assign_province_and_region(out["lat"].to_numpy(), out["lon"].to_numpy())
    out["province_th"] = prov_th
    out["province_en"] = prov_en
    out["region_th"] = reg_th

    # 2. Compute 15 km spatial neighborhood surrounding built-up density via KDTree
    coords_deg = np.column_stack([out["lat"].to_numpy(), out["lon"].to_numpy()])
    tree = cKDTree(coords_deg)
    neighbors = tree.query_ball_point(coords_deg, r=0.14)  # ~15 km radius
    built_arr = out["built_pct"].to_numpy(dtype=np.float64)
    out["surrounding_built_pct"] = np.array([float(np.mean(built_arr[nb])) for nb in neighbors], dtype=np.float64)

    # Composite annual daytime LST
    out["lst_mean_c"] = np.nanmean(np.column_stack([out["lst_dry_day_c"], out["lst_wet_day_c"]]), axis=1)
    out["lst_seasonal_amp_c"] = out["lst_dry_day_c"] - out["lst_wet_day_c"]

    # Fill rare cloud/coastal missing values using spatial k=5 nearest valid neighbors (never fabricate constants)
    for col in ["lst_dry_day_c", "lst_wet_day_c", "lst_mean_c", "lst_night_c", "ndvi_dry", "ndvi_wet", "ndvi_mean", "evi_mean", "ndmi_proxy", "elevation_m"]:
        miss = out[col].isna().to_numpy()
        if np.any(miss) and np.any(~miss):
            valid_idx = np.where(~miss)[0]
            valid_tree = cKDTree(coords_deg[valid_idx])
            _, nn = valid_tree.query(coords_deg[miss], k=min(5, len(valid_idx)))
            if nn.ndim == 1:
                nn = nn[:, None]
            vals = out[col].to_numpy()[valid_idx]
            out.loc[miss, col] = np.nanmean(vals[nn], axis=1)
    out["ndvi_amp"] = np.abs(out["ndvi_wet"] - out["ndvi_dry"])
    out["lst_seasonal_amp_c"] = out["lst_dry_day_c"] - out["lst_wet_day_c"]

    # Regional rural vegetated baseline LST (accounting for elevation <= 250m lowland rural reference per region)
    regional_baselines: Dict[str, float] = {}
    for reg, grp in out.groupby("region_th"):
        rural = grp[(grp["built_pct"] < 5.0) & (grp["tree_pct"] >= 35.0)]
        if len(rural) < 10:
            rural = grp[grp["built_pct"] < 5.0]
        regional_baselines[str(reg)] = float(rural["lst_mean_c"].median()) if len(rural) > 0 else float(grp["lst_mean_c"].median())

    out["regional_rural_lst_c"] = out["region_th"].map(regional_baselines)
    # Elevation-adjusted rural baseline (-0.0055 °C per meter above regional rural median elevation)
    reg_rural_elev = out.groupby("region_th")["elevation_m"].transform("median")
    expected_elev_lst = out["regional_rural_lst_c"] - 0.0055 * (out["elevation_m"] - reg_rural_elev)
    out["uhi_intensity_c"] = out["lst_mean_c"] - expected_elev_lst

    # Local population exposure proxy (provincial density scaled by local built-up concentration)
    urban_factor = np.clip(0.25 + (out["built_pct"] * 0.65 + out["surrounding_built_pct"] * 0.35) / 18.0, 0.25, 6.0)
    out["pop_density_est_km2"] = np.round(base_pop * urban_factor, 1)

    # 3. Leakage-Free Nationwide 5-Fold Spatial GroupKFold (0.5° x 0.5° ~ 55 km macro-blocks)
    bx = np.floor(out["lon"].to_numpy() / 0.5).astype(int)
    by = np.floor(out["lat"].to_numpy() / 0.5).astype(int)
    spatial_blocks = pd.Series([f"B{x}_{y}" for x, y in zip(bx, by)])

    X = out[NATIONAL_THERMAL_FEATURES].copy()
    y = out["lst_mean_c"].to_numpy(dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1))
    et = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=120, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1))
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5.0))

    oof_rf = cross_val_predict(rf, X, y, cv=gkf, groups=spatial_blocks)
    oof_et = cross_val_predict(et, X, y, cv=gkf, groups=spatial_blocks)
    oof_rg = cross_val_predict(ridge, X, y, cv=gkf, groups=spatial_blocks)
    oof_ens = 0.45 * oof_rf + 0.40 * oof_et + 0.15 * oof_rg

    out["predicted_lst_c"] = np.round(oof_ens, 2)
    out["lst_residual_c"] = np.round(out["lst_mean_c"] - out["predicted_lst_c"], 2)
    # Model uncertainty from ensemble spread across RF/ET/Ridge
    ens_std = np.std(np.column_stack([oof_rf, oof_et, oof_rg]), axis=1)
    out["model_uncertainty_c"] = np.round(ens_std, 2)

    nat_mae = float(mean_absolute_error(y, oof_ens))
    nat_rmse = float(np.sqrt(mean_squared_error(y, oof_ens)))
    nat_r2 = float(r2_score(y, oof_ens))
    nat_mbe = float(np.mean(oof_ens - y))
    resid_q90 = float(np.quantile(np.abs(y - oof_ens), 0.90))

    # Per-region spatial generalization metrics
    region_cv_metrics: Dict[str, Dict[str, Any]] = {}
    for reg in REGIONS_ORDER:
        m = out["region_th"] == reg
        if m.sum() >= 20:
            region_cv_metrics[reg] = {
                "n_cells": int(m.sum()),
                "area_km2": int(m.sum() * 25),
                "mae_c": round(float(mean_absolute_error(y[m], oof_ens[m])), 3),
                "rmse_c": round(float(np.sqrt(mean_squared_error(y[m], oof_ens[m]))), 3),
                "r2": round(float(r2_score(y[m], oof_ens[m])), 4),
                "mean_lst_c": round(float(out.loc[m, "lst_mean_c"].mean()), 2),
                "mean_dry_lst_c": round(float(out.loc[m, "lst_dry_day_c"].mean()), 2),
                "mean_uhi_c": round(float(out.loc[m, "uhi_intensity_c"].mean()), 2),
            }

    # 4. Non-Circular Veg-GEEI (0-100) — strictly zero LST input, externally validated against MODIS LST!
    def _norm01(s: pd.Series, lo: float, hi: float) -> np.ndarray:
        return np.clip((s.to_numpy(dtype=np.float64) - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    n_ndvi = _norm01(out["ndvi_mean"], 0.12, 0.82)
    n_evi = _norm01(out["evi_mean"], 0.08, 0.60)
    n_tree = _norm01(out["tree_pct"], 0.0, 85.0)
    n_ndmi = _norm01(out["ndmi_proxy"], -0.10, 0.45)
    n_persist = np.clip(out["veg_persistence"].to_numpy(dtype=np.float64), 0.0, 1.0)
    n_imperv = _norm01(out["built_pct"], 0.0, 65.0)

    veg_geei = 100.0 * (
        0.30 * n_ndvi
        + 0.20 * n_tree
        + 0.15 * n_evi
        + 0.15 * n_ndmi
        + 0.10 * n_persist
        + 0.10 * (1.0 - n_imperv)
    )
    out["veg_geei_score"] = np.round(np.clip(veg_geei, 0.0, 100.0), 1)
    rho_geei, p_geei = spearmanr(out["veg_geei_score"], out["lst_mean_c"])

    # 5. Fit full ensemble on all nationwide cells for Counterfactual Environmental Opportunity Simulation
    rf.fit(X, y)
    et.fit(X, y)
    ridge.fit(X, y)

    def _predict_ens(X_in: pd.DataFrame) -> np.ndarray:
        return 0.45 * rf.predict(X_in) + 0.40 * et.predict(X_in) + 0.15 * ridge.predict(X_in)

    base_pred = _predict_ens(X)

    # Scenario 1: Tree Canopy Enhancement (+25% tree cover converted from grass/crop/open, +0.18 NDVI, +0.12 EVI, +0.08 NDMI)
    X_tree = X.copy()
    restorable = np.clip(out["grass_idle_pct"] + 0.35 * out["crop_pct"] + 0.15 * out["built_pct"], 0.0, 100.0)
    gain_tree = np.minimum(25.0, restorable)
    X_tree["tree_pct"] = np.clip(X_tree["tree_pct"] + gain_tree, 0.0, 100.0)
    X_tree["grass_idle_pct"] = np.clip(X_tree["grass_idle_pct"] - 0.6 * gain_tree, 0.0, 100.0)
    X_tree["ndvi_mean"] = np.clip(X_tree["ndvi_mean"] + 0.18 * (gain_tree / 25.0), -0.2, 0.92)
    X_tree["evi_mean"] = np.clip(X_tree["evi_mean"] + 0.12 * (gain_tree / 25.0), -0.2, 0.78)
    X_tree["ndmi_proxy"] = np.clip(X_tree["ndmi_proxy"] + 0.08 * (gain_tree / 25.0), -0.3, 0.65)
    X_tree["veg_persistence"] = np.clip(X_tree["veg_persistence"] + 0.30 * (gain_tree / 25.0), 0.0, 1.0)
    delta_tree = np.minimum(_predict_ens(X_tree) - base_pred, 0.0)

    # Scenario 2: Urban Green Space / Pocket Park Restoration (targeted at built & peri-urban fringe)
    X_park = X.copy()
    park_shift = np.clip(0.50 * out["grass_idle_pct"] + 0.25 * out["built_pct"] + 0.20 * out["crop_pct"], 5.0, 40.0)
    X_park["tree_pct"] = np.clip(X_park["tree_pct"] + park_shift, 0.0, 100.0)
    X_park["built_pct"] = np.clip(X_park["built_pct"] - 0.25 * park_shift, 0.0, 100.0)
    X_park["grass_idle_pct"] = np.clip(X_park["grass_idle_pct"] - 0.50 * park_shift, 0.0, 100.0)
    X_park["ndvi_mean"] = np.clip(X_park["ndvi_mean"] + 0.24 * (park_shift / 35.0), -0.2, 0.92)
    X_park["evi_mean"] = np.clip(X_park["evi_mean"] + 0.16 * (park_shift / 35.0), -0.2, 0.78)
    X_park["ndmi_proxy"] = np.clip(X_park["ndmi_proxy"] + 0.11 * (park_shift / 35.0), -0.3, 0.65)
    X_park["veg_persistence"] = 1.0
    delta_park = np.minimum(_predict_ens(X_park) - base_pred, 0.0)

    out["sim_delta_lst_tree_c"] = np.round(delta_tree, 2)
    out["sim_delta_lst_park_c"] = np.round(delta_park, 2)
    out["sim_cooling_ci90_c"] = round(resid_q90, 2)

    # 6. Physical Land Behavior Class (interpretable, non-accusatory)
    def _classify_row(r: Any) -> str:
        if r.water_pct >= 50.0:
            return "water_wetland"
        if r.built_pct >= 35.0:
            return "urban_dense_core"
        if (r.built_pct >= 6.0 or r.surrounding_built_pct >= 12.0) and (r.grass_idle_pct + 0.5 * r.crop_pct >= 18.0):
            return "urban_fringe_opportunity"
        if r.tree_pct >= 45.0:
            return "forest_canopy"
        return "active_agriculture_rural"

    out["land_behavior_class"] = [_classify_row(r) for r in out.itertuples(index=False)]

    # 7. Nationwide Environmental Investment Prioritization Score (0-100)
    s_heat = _norm01(out["uhi_intensity_c"], -1.0, 5.5) * 0.55 + _norm01(out["lst_dry_day_c"], 28.0, 44.0) * 0.45
    s_cool = _norm01(-out["sim_delta_lst_park_c"], 0.0, 3.2)
    s_pop = _norm01(np.log1p(out["pop_density_est_km2"]), np.log1p(25.0), np.log1p(3500.0))
    s_opp = _norm01(out["grass_idle_pct"] * 1.2 + out["built_pct"] * 0.7 + out["crop_pct"] * 0.25, 0.0, 75.0)
    s_cert = 1.0 - _norm01(out["model_uncertainty_c"], 0.0, 2.5)

    priority_raw = 100.0 * (
        0.30 * s_heat
        + 0.25 * s_cool
        + 0.25 * s_pop
        + 0.15 * s_opp
        + 0.05 * s_cert
    )
    # Penalize dense intact forests and open water so restoration focuses on hot, under-greened human landscapes
    forest_water_mask = (out["tree_pct"] >= 65.0) | (out["water_pct"] >= 50.0)
    priority_raw = np.where(forest_water_mask, priority_raw * 0.35, priority_raw)

    out["investment_priority_score"] = np.round(np.clip(priority_raw, 0.0, 100.0), 1)
    q85 = float(out["investment_priority_score"].quantile(0.85))
    q60 = float(out["investment_priority_score"].quantile(0.60))
    q30 = float(out["investment_priority_score"].quantile(0.30))

    def _tier(v: float) -> str:
        if v >= q85:
            return "Tier 1: Critical Priority"
        if v >= q60:
            return "Tier 2: High Opportunity"
        if v >= q30:
            return "Tier 3: Moderate"
        return "Tier 4: Low / Preserve"

    out["priority_tier"] = out["investment_priority_score"].map(_tier)

    # 8. Nationwide Prioritization Benchmark (Top-20% Selection Efficiency)
    # Composite Impact = cooling_potential * log1p(pop_density_est_km2) * max(uhi_intensity_c, 0.2)
    impact_metric = (-out["sim_delta_lst_park_c"]) * np.log1p(out["pop_density_est_km2"]) * np.clip(out["uhi_intensity_c"] + 1.0, 0.2, 10.0)
    k20 = max(1, int(len(out) * 0.20))

    rng = np.random.default_rng(42)
    rand_scores = [float(impact_metric.iloc[rng.choice(len(out), size=k20, replace=False)].mean()) for _ in range(30)]
    rand_mean = float(np.mean(rand_scores))

    def _top_k_mean(sort_col: str, ascending: bool = False) -> float:
        idx = out[sort_col].sort_values(ascending=ascending).index[:k20]
        return float(impact_metric.loc[idx].mean())

    v6_mean = _top_k_mean("investment_priority_score", False)
    lst_mean = _top_k_mean("lst_mean_c", False)
    ndvi_mean_b = _top_k_mean("ndvi_mean", True)
    pop_mean_b = _top_k_mean("pop_density_est_km2", False)

    benchmark = {
        "top_k_pct": 20,
        "top_k_cells": k20,
        "v6_priority_mean_impact": round(v6_mean, 3),
        "highest_lst_mean_impact": round(lst_mean, 3),
        "lowest_ndvi_mean_impact": round(ndvi_mean_b, 3),
        "population_first_mean_impact": round(pop_mean_b, 3),
        "random_mean_impact": round(rand_mean, 3),
        "v6_gain_vs_random_pct": round((v6_mean / max(rand_mean, 1e-6) - 1.0) * 100.0, 1),
        "v6_gain_vs_highest_lst_pct": round((v6_mean / max(lst_mean, 1e-6) - 1.0) * 100.0, 1),
        "v6_gain_vs_lowest_ndvi_pct": round((v6_mean / max(ndvi_mean_b, 1e-6) - 1.0) * 100.0, 1),
        "v6_gain_vs_pop_first_pct": round((v6_mean / max(pop_mean_b, 1e-6) - 1.0) * 100.0, 1),
    }

    # Provincial summary (all 77 provinces)
    prov_summary = (
        out.groupby(["province_th", "province_en", "region_th"], as_index=False)
        .agg(
            n_cells=("cell_id", "count"),
            mean_lst_c=("lst_mean_c", "mean"),
            mean_dry_lst_c=("lst_dry_day_c", "mean"),
            mean_uhi_c=("uhi_intensity_c", "mean"),
            mean_veg_geei=("veg_geei_score", "mean"),
            mean_sim_cool_c=("sim_delta_lst_park_c", "mean"),
            mean_priority=("investment_priority_score", "mean"),
            tier1_cells=("priority_tier", lambda s: int((s == "Tier 1: Critical Priority").sum())),
        )
        .sort_values("mean_priority", ascending=False)
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "All of Thailand (77 Provinces, 6 Regions, 5x5 km Wall-to-Wall Real Multi-Satellite Grid)",
        "total_cells": int(len(out)),
        "total_area_km2": int(len(out) * 25),
        "provinces_covered": int(out["province_th"].nunique()),
        "regions_covered": int(out["region_th"].nunique()),
        "spatial_cv_thermal_metrics": {
            "cv_strategy": "5-Fold Spatial GroupKFold (0.5° x 0.5° ~ 55x55 km macro-blocks)",
            "n_spatial_blocks": int(spatial_blocks.nunique()),
            "mae_c": round(nat_mae, 3),
            "rmse_c": round(nat_rmse, 3),
            "r2": round(nat_r2, 4),
            "mbe_c": round(nat_mbe, 4),
            "ci90_halfwidth_c": round(resid_q90, 2),
        },
        "external_validity_veg_geei": {
            "spearman_rho_vs_observed_modis_lst": round(float(rho_geei), 4),
            "p_value": float(p_geei),
        },
        "national_averages": {
            "mean_lst_c": round(float(out["lst_mean_c"].mean()), 2),
            "mean_dry_lst_c": round(float(out["lst_dry_day_c"].mean()), 2),
            "mean_night_lst_c": round(float(out["lst_night_c"].mean()), 2),
            "mean_ndvi": round(float(out["ndvi_mean"].mean()), 3),
            "mean_veg_geei": round(float(out["veg_geei_score"].mean()), 1),
            "mean_sim_cooling_park_c": round(float(out["sim_delta_lst_park_c"].mean()), 2),
            "tier1_cells": int((out["priority_tier"] == "Tier 1: Critical Priority").sum()),
            "urban_fringe_opportunity_cells": int((out["land_behavior_class"] == "urban_fringe_opportunity").sum()),
        },
        "prioritization_benchmark": benchmark,
        "region_metrics": region_cv_metrics,
        "top_10_priority_provinces": prov_summary.head(10).round(2).to_dict(orient="records"),
        "harvest_provenance": harvest_meta,
    }
    return out, summary


def main() -> None:
    from_cache = "--from-cache" in sys.argv
    out_csv = ROOT / "data" / "thailand_v6_national_predictions.csv"
    out_json = ROOT / "data" / "thailand_v6_national_summary.json"
    base_csv = ROOT / "data" / "thailand_5x5km_real_grid.csv"

    if from_cache and out_csv.exists():
        print(f"Loading cached real national satellite observations from {out_csv}...", flush=True)
        raw_df = pd.read_csv(out_csv)
        harvest_meta = json.loads(out_json.read_text(encoding="utf-8")).get("harvest_provenance", {}) if out_json.exists() else {}
    else:
        if not base_csv.exists():
            raise FileNotFoundError(f"Missing base real grid: {base_csv}")
        base_df = pd.read_csv(base_csv)
        print(f"Loaded {len(base_df):,} real 5x5 km Thailand land cells from {base_csv}.", flush=True)
        raw_df, harvest_meta = harvest_modis_and_dem_national(base_df)

    scored_df, summary = run_national_modeling_and_scoring(raw_df, harvest_meta)
    scored_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    m = summary["spatial_cv_thermal_metrics"]
    b = summary["prioritization_benchmark"]
    print("\n=== ALL-THAILAND v6.0 REAL PREDICTION COMPLETE ===", flush=True)
    print(f"Cells: {summary['total_cells']:,} (~{summary['total_area_km2']:,} km²) across {summary['provinces_covered']} provinces", flush=True)
    print(f"Nationwide Spatial GroupKFold LST -> MAE={m['mae_c']:.3f}°C | RMSE={m['rmse_c']:.3f}°C | R²={m['r2']:.4f}", flush=True)
    print(f"Non-circular Veg-GEEI vs MODIS LST -> Spearman rho={summary['external_validity_veg_geei']['spearman_rho_vs_observed_modis_lst']:.4f}", flush=True)
    print(f"Top-20% Priority Gain -> +{b['v6_gain_vs_random_pct']}% vs Random | +{b['v6_gain_vs_highest_lst_pct']}% vs Highest-LST | +{b['v6_gain_vs_pop_first_pct']}% vs Pop-First", flush=True)
    print(f"Saved: {out_csv} & {out_json}", flush=True)


if __name__ == "__main__":
    main()
