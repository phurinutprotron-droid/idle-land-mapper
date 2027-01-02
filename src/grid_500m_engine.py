"""Generalized On-Demand 500m x 500m Real Multi-Satellite Predictor for ANY Province/City in Thailand.

Supports any WGS84 bounding box across all 77 Thai provinces (automatically selects UTM Zone 47N
EPSG:32647 for lon < 102°E or UTM Zone 48N EPSG:32648 for lon >= 102°E).

Real Satellite Data Fusion (Zero Fabricated Observations):
1. ESA WorldCover 10m -> exact 500m cell fractions (tree, built, cropland, grass/bare, water) + 1.5km context.
2. Sentinel-2 L2A (Element84 STAC) -> NDVI, EVI, SAVI, NDBI, NDMI, Veg Persistence.
3. Landsat 8/9 C2 L2 Thermal (Planetary Computer) -> Observed LST (°C), UHI (°C).
4. Copernicus DEM GLO-30 -> Elevation (m).

Runs leakage-free 500m Native Spatial GroupKFold Thermal Ensemble, non-circular Veg-GEEI,
Counterfactual Cooling Simulation, and Investment Prioritization. Results are cached per province
in `data/city_500m_cache/` for instant reload.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff")

import numpy as np
import pandas as pd
import planetary_computer as pc
import rasterio
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .thailand_provinces import PROVINCE_LOOKUP, get_province_500m_bbox

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "city_500m_cache"
PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
E84_STAC_URL = "https://earth-search.aws.element84.com/v1"
CELL_M = 500.0


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def get_cached_province_500m(province_th: str) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """Return cached 500m prediction DataFrame and summary JSON if already scanned."""
    info = PROVINCE_LOOKUP.get(province_th)
    if not info:
        return None, None
    slug = _slugify(info["province_en"])
    csv_p = CACHE_DIR / f"{slug}_500m_predictions.csv"
    json_p = CACHE_DIR / f"{slug}_500m_summary.json"
    if csv_p.exists():
        df = pd.read_csv(csv_p)
        meta = json.loads(json_p.read_text(encoding="utf-8")) if json_p.exists() else {}
        return df, meta
    return None, None


def list_cached_500m_provinces() -> List[str]:
    """List Thai province names that already have cached 500m real satellite scans."""
    if not CACHE_DIR.exists():
        return []
    found = []
    for p_th, info in PROVINCE_LOOKUP.items():
        slug = _slugify(info["province_en"])
        if (CACHE_DIR / f"{slug}_500m_predictions.csv").exists():
            found.append(p_th)
    return found


def _reproject_band(
    href: str, dst_transform: Any, dst_crs: str, nrows: int, ncols: int, resampling: Resampling = Resampling.average, nodata_val: float = np.nan
) -> np.ndarray:
    dst = np.full((nrows, ncols), nodata_val, dtype=np.float32)
    with rasterio.open(href) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
            dst_nodata=nodata_val,
        )
    return dst


def run_province_500m_scan(
    province_th: str,
    half_deg: float = 0.06,
    max_s2_scenes: int = 5,
    max_l8_scenes: int = 5,
    force_refresh: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run a real 500m x 500m multi-satellite scan & v6.0 prediction for ANY Thai province."""
    if not force_refresh:
        cached_df, cached_meta = get_cached_province_500m(province_th)
        if cached_df is not None and not cached_df.empty:
            return cached_df, cached_meta or {}

    info = PROVINCE_LOOKUP.get(province_th)
    if not info:
        raise ValueError(f"Unknown Thai province: {province_th}")

    def _log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    bbox = get_province_500m_bbox(province_th, half_deg=half_deg)
    center_lon = 0.5 * (bbox[0] + bbox[2])
    utm_crs = "EPSG:32647" if center_lon < 102.0 else "EPSG:32648"

    # Build exact 500m UTM grid
    xs, ys = transform("EPSG:4326", utm_crs, [bbox[0], bbox[2]], [bbox[1], bbox[3]])
    x_min = np.floor(min(xs) / CELL_M) * CELL_M
    x_max = np.ceil(max(xs) / CELL_M) * CELL_M
    y_min = np.floor(min(ys) / CELL_M) * CELL_M
    y_max = np.ceil(max(ys) / CELL_M) * CELL_M
    ncols = int(round((x_max - x_min) / CELL_M))
    nrows = int(round((y_max - y_min) / CELL_M))
    dst_transform = from_origin(x_min, y_max, CELL_M, CELL_M)

    col_c = x_min + (np.arange(ncols) + 0.5) * CELL_M
    row_c = y_max - (np.arange(nrows) + 0.5) * CELL_M
    xx, yy = np.meshgrid(col_c, row_c)
    lons_1d, lats_1d = transform(utm_crs, "EPSG:4326", xx.ravel().tolist(), yy.ravel().tolist())
    lats_2d = np.array(lats_1d).reshape(nrows, ncols)
    lons_2d = np.array(lons_1d).reshape(nrows, ncols)

    pc_client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)

    # 1. ESA WorldCover 10m -> exact 50m subgrid fractions
    _log(f"[1/4] ดึง ESA WorldCover 10m สำหรับ {province_th} ({nrows}×{ncols} ช่อง = {nrows*ncols} ช่อง)...")
    wc_items = sorted(
        list(pc_client.search(collections=["esa-worldcover"], bbox=list(bbox), max_items=6).items()),
        key=lambda it: it.id,
        reverse=True,
    )
    if not wc_items:
        raise RuntimeError(f"ไม่พบข้อมูล ESA WorldCover สำหรับ {province_th}")

    sub_factor = 10
    sub_rows, sub_cols = nrows * sub_factor, ncols * sub_factor
    sub_transform = from_origin(x_min, y_max, CELL_M / sub_factor, CELL_M / sub_factor)
    wc_sub = np.zeros((sub_rows, sub_cols), dtype=np.uint8)
    for wc_it in wc_items[:2]:
        tmp = np.zeros((sub_rows, sub_cols), dtype=np.uint8)
        try:
            with rasterio.open(wc_it.assets["map"].href) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=sub_transform,
                    dst_crs=utm_crs,
                    resampling=Resampling.nearest,
                )
            wc_sub = np.where(wc_sub == 0, tmp, wc_sub)
        except Exception:
            continue

    blocks = wc_sub.reshape(nrows, sub_factor, ncols, sub_factor).transpose(0, 2, 1, 3).reshape(nrows, ncols, -1)
    tree_pct = np.mean(np.isin(blocks, [10, 95]), axis=2) * 100.0
    built_pct = np.mean(blocks == 50, axis=2) * 100.0
    crop_pct = np.mean(blocks == 40, axis=2) * 100.0
    grass_bare_pct = np.mean(np.isin(blocks, [20, 30, 60]), axis=2) * 100.0
    water_pct = np.mean(np.isin(blocks, [80, 90]), axis=2) * 100.0

    def _smooth3(arr: np.ndarray) -> np.ndarray:
        pad = np.pad(arr, 1, mode="edge")
        return (
            pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
            + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
            + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
        ) / 9.0

    surr_built = _smooth3(built_pct)

    # 2. Sentinel-2 L2A (Element84 STAC) — group by MGRS tile + year-month so cities straddling
    #    tile boundaries (e.g., Chiang Mai 47QMA/47QNA) get ~100% optical coverage!
    _log(f"[2/4] ดึง Sentinel-2 L2A (NDVI/EVI/NDMI/NDBI) สำหรับ {province_th}...")
    e84 = Client.open(E84_STAC_URL)
    s2_items = list(
        e84.search(
            collections=["sentinel-2-l2a"],
            bbox=list(bbox),
            datetime="2024-01-01/2026-12-01",
            query={"eo:cloud_cover": {"lt": 22}},
            max_items=120,
        ).items()
    )
    s2_items.sort(key=lambda it: it.datetime)
    by_tile_ym: Dict[Tuple[str, str], Any] = {}
    tiles_seen: set = set()
    for it in s2_items:
        tile = str(it.properties.get("grid:code") or it.properties.get("mgrs:grid_square") or "DEFAULT")
        ym = it.datetime.strftime("%Y-%m")
        tiles_seen.add(tile)
        key = (tile, ym)
        if key not in by_tile_ym or float(it.properties.get("eo:cloud_cover", 100)) < float(by_tile_ym[key].properties.get("eo:cloud_cover", 100)):
            by_tile_ym[key] = it
    dedup_s2: List[Any] = []
    per_tile_cap = max(4, max_s2_scenes // max(len(tiles_seen), 1))
    for tile in sorted(tiles_seen):
        t_items = [by_tile_ym[(tile, ym)] for (t, ym) in sorted(by_tile_ym.keys()) if t == tile]
        if len(t_items) > per_tile_cap:
            t_items = [t_items[i] for i in np.linspace(0, len(t_items) - 1, per_tile_cap, dtype=int)]
        dedup_s2.extend(t_items)

    def _warp_s2(it: Any):
        req = ["blue", "red", "nir", "swir16", "scl"]
        if not all(k in it.assets for k in req):
            return None
        try:
            scl = _reproject_band(it.assets["scl"].href, dst_transform, utm_crs, nrows, ncols, Resampling.mode, 0.0)
            b = _reproject_band(it.assets["blue"].href, dst_transform, utm_crs, nrows, ncols, Resampling.average)
            r = _reproject_band(it.assets["red"].href, dst_transform, utm_crs, nrows, ncols, Resampling.average)
            n = _reproject_band(it.assets["nir"].href, dst_transform, utm_crs, nrows, ncols, Resampling.average)
            s = _reproject_band(it.assets["swir16"].href, dst_transform, utm_crs, nrows, ncols, Resampling.average)
        except Exception:
            return None
        bad = np.isin(np.round(scl).astype(int), [0, 1, 3, 8, 9, 10]) | (r <= 0) | (n <= 0) | (~np.isfinite(r))
        b = np.where(bad, np.nan, np.maximum(0.005, b / 10000.0))
        r = np.where(bad, np.nan, np.maximum(0.005, r / 10000.0))
        n = np.where(bad, np.nan, np.maximum(0.005, n / 10000.0))
        s = np.where(bad, np.nan, np.maximum(0.005, s / 10000.0))
        ndvi = np.clip((n - r) / (n + r), -1.0, 1.0)
        evi = np.clip(2.5 * (n - r) / np.where(np.abs(n + 6 * r - 7.5 * b + 1.0) > 0.05, n + 6 * r - 7.5 * b + 1.0, np.nan), -1.0, 1.5)
        ndbi = np.clip((s - n) / (s + n), -1.0, 1.0)
        ndmi = np.clip((n - s) / (n + s), -1.0, 1.0)
        return {"id": it.id, "ndvi": ndvi, "evi": evi, "ndbi": ndbi, "ndmi": ndmi}

    s2_res = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_warp_s2, dedup_s2):
            if res is not None:
                s2_res.append(res)

    if s2_res:
        ndvi_st = np.stack([x["ndvi"] for x in s2_res], axis=0)
        ndvi_mean = np.nanmean(ndvi_st, axis=0)
        evi_mean = np.nanmean(np.stack([x["evi"] for x in s2_res], axis=0), axis=0)
        ndbi_mean = np.nanmean(np.stack([x["ndbi"] for x in s2_res], axis=0), axis=0)
        ndmi_mean = np.nanmean(np.stack([x["ndmi"] for x in s2_res], axis=0), axis=0)
        veg_persist = np.nanmean(ndvi_st >= 0.35, axis=0)
    else:
        ndvi_mean = np.full((nrows, ncols), np.nan)
        evi_mean = np.full((nrows, ncols), np.nan)
        ndbi_mean = np.full((nrows, ncols), np.nan)
        ndmi_mean = np.full((nrows, ncols), np.nan)
        veg_persist = np.full((nrows, ncols), np.nan)

    # 3. Landsat 8/9 C2 L2 Thermal LST
    _log(f"[3/4] ดึง Landsat 8/9 Thermal LST (°C) และ Copernicus DEM สำหรับ {province_th}...")
    l8_items = list(
        pc_client.search(
            collections=["landsat-c2-l2"],
            bbox=list(bbox),
            datetime="2024-01-01/2026-12-01",
            query={"eo:cloud_cover": {"lt": 25}, "platform": {"in": ["landsat-8", "landsat-9"]}},
            max_items=50,
        ).items()
    )
    l8_items.sort(key=lambda it: it.datetime)
    by_ym_l8: Dict[str, Any] = {}
    for it in l8_items:
        ym = it.datetime.strftime("%Y-%m")
        if ym not in by_ym_l8 or float(it.properties.get("eo:cloud_cover", 100)) < float(by_ym_l8[ym].properties.get("eo:cloud_cover", 100)):
            by_ym_l8[ym] = it
    dedup_l8 = [by_ym_l8[k] for k in sorted(by_ym_l8.keys())]
    if len(dedup_l8) > max_l8_scenes:
        dedup_l8 = [dedup_l8[i] for i in np.linspace(0, len(dedup_l8) - 1, max_l8_scenes, dtype=int)]

    def _warp_l8(it: Any):
        if "lwir11" not in it.assets:
            return None
        try:
            raw = _reproject_band(it.assets["lwir11"].href, dst_transform, utm_crs, nrows, ncols, Resampling.average, np.nan)
            lst_c = raw * 0.00341802 + 149.0 - 273.15
            lst_c = np.where((raw <= 0) | (lst_c < 15.0) | (lst_c > 60.0), np.nan, lst_c)
            if "qa_pixel" in it.assets:
                qa = _reproject_band(it.assets["qa_pixel"].href, dst_transform, utm_crs, nrows, ncols, Resampling.mode, 0.0).astype(np.uint16)
                cloud_bad = ((qa & (1 << 1)) > 0) | ((qa & (1 << 3)) > 0) | ((qa & (1 << 4)) > 0)
                lst_c = np.where(cloud_bad, np.nan, lst_c)
            return lst_c
        except Exception:
            return None

    l8_res = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for arr in pool.map(_warp_l8, dedup_l8):
            if arr is not None and np.isfinite(arr).any():
                l8_res.append(arr)

    if not l8_res:
        raise RuntimeError(f"ไม่พบภาพ Landsat 8/9 ปลอดเมฆสำหรับ {province_th} ในช่วงปี 2024–2026")
    lst_mean = np.nanmean(np.stack(l8_res, axis=0), axis=0)

    # Copernicus DEM GLO-30 (Elevation + 30m-derived terrain slope_deg)
    dem_items = list(pc_client.search(collections=["cop-dem-glo-30"], bbox=list(bbox), max_items=4).items())
    elev_2d = np.full((nrows, ncols), np.nan, dtype=np.float32)
    slope_2d = np.full((nrows, ncols), 1.0, dtype=np.float32)
    for dit in dem_items:
        try:
            tmp_e = _reproject_band(dit.assets["data"].href, dst_transform, utm_crs, nrows, ncols, Resampling.average, np.nan)
            elev_2d = np.where(np.isnan(elev_2d), tmp_e, elev_2d)
        except Exception:
            continue
    if np.isfinite(elev_2d).any():
        filled_e = np.where(np.isfinite(elev_2d), elev_2d, float(np.nanmedian(elev_2d)))
        gy, gx = np.gradient(filled_e, 500.0)
        slope_2d = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    # Flatten to DataFrame
    slug_short = _slugify(info["province_en"])[:4].upper()
    rows_list = []
    for r in range(nrows):
        for c in range(ncols):
            if not np.isfinite(lst_mean[r, c]):
                continue
            rows_list.append(
                {
                    "cell_id": f"{slug_short}-{r:02d}-{c:02d}",
                    "province_th": province_th,
                    "province_en": info["province_en"],
                    "region_th": info["region_th"],
                    "row_idx": r,
                    "col_idx": c,
                    "lat": round(float(lats_2d[r, c]), 5),
                    "lon": round(float(lons_2d[r, c]), 5),
                    "core_tree_canopy_pct": round(float(tree_pct[r, c]), 1),
                    "core_built_pct": round(float(built_pct[r, c]), 1),
                    "core_crop_pct": round(float(crop_pct[r, c]), 1),
                    "core_grass_bare_pct": round(float(grass_bare_pct[r, c]), 1),
                    "core_water_pct": round(float(water_pct[r, c]), 1),
                    "surrounding_built_500m_pct": round(float(surr_built[r, c]), 1),
                    "ndvi_mean": round(float(ndvi_mean[r, c]), 4) if np.isfinite(ndvi_mean[r, c]) else np.nan,
                    "evi_mean": round(float(evi_mean[r, c]), 4) if np.isfinite(evi_mean[r, c]) else np.nan,
                    "ndbi_mean": round(float(ndbi_mean[r, c]), 4) if np.isfinite(ndbi_mean[r, c]) else np.nan,
                    "ndmi_mean": round(float(ndmi_mean[r, c]), 4) if np.isfinite(ndmi_mean[r, c]) else np.nan,
                    "veg_persistence_ratio": round(float(veg_persist[r, c]), 3) if np.isfinite(veg_persist[r, c]) else np.nan,
                    "elevation_m": round(float(elev_2d[r, c]), 1) if np.isfinite(elev_2d[r, c]) else 0.0,
                    "slope_deg": round(float(slope_2d[r, c]), 2) if np.isfinite(slope_2d[r, c]) else 1.0,
                    "lst_mean_c": round(float(lst_mean[r, c]), 2),
                }
            )

    df = pd.DataFrame(rows_list)
    if len(df) < 30:
        raise RuntimeError(f"ข้อมูลที่ปลอดเมฆสำหรับ {province_th} มีน้อยเกินไป ({len(df)} ช่อง)")

    # 4. Native 500m Spatial GroupKFold Thermal Ensemble + Veg-GEEI + Simulation + Priority
    _log(f"[4/4] รันโมเดล Spatial GroupKFold, Veg-GEEI และจัดลำดับลงทุน 500×500 ม. ({len(df)} ช่อง)...")
    rural = df[(df["core_built_pct"] < 10.0) & (df["core_tree_canopy_pct"] >= 35.0) & (df["core_water_pct"] < 30.0)]
    rural_lst = float(rural["lst_mean_c"].median()) if len(rural) >= 5 else float(df["lst_mean_c"].quantile(0.20))
    df["uhi_intensity_c"] = np.round(df["lst_mean_c"] - rural_lst, 2)

    feat_cols = [
        "ndvi_mean", "evi_mean", "ndbi_mean", "ndmi_mean", "veg_persistence_ratio",
        "core_tree_canopy_pct", "core_built_pct", "core_crop_pct", "core_grass_bare_pct",
        "core_water_pct", "surrounding_built_500m_pct", "elevation_m",
    ]
    blocks = (df["row_idx"] // 5).astype(str) + "_" + (df["col_idx"] // 5).astype(str)
    n_splits = min(5, int(blocks.nunique()))
    X = df[feat_cols].copy()
    y = df["lst_mean_c"].to_numpy(dtype=np.float64)

    rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1))
    et = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=100, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1))
    rg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=3.0))

    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        oof_rf = cross_val_predict(rf, X, y, cv=gkf, groups=blocks)
        oof_et = cross_val_predict(et, X, y, cv=gkf, groups=blocks)
        oof_rg = cross_val_predict(rg, X, y, cv=gkf, groups=blocks)
        oof_ens = 0.45 * oof_rf + 0.40 * oof_et + 0.15 * oof_rg
    else:
        rf.fit(X, y); et.fit(X, y); rg.fit(X, y)
        oof_rf, oof_et, oof_rg = rf.predict(X), et.predict(X), rg.predict(X)
        oof_ens = 0.45 * oof_rf + 0.40 * oof_et + 0.15 * oof_rg

    df["pred_lst_c"] = np.round(oof_ens, 2)
    df["model_uncertainty_c"] = np.round(np.std(np.column_stack([oof_rf, oof_et, oof_rg]), axis=1), 2)

    nw_mask = df["core_water_pct"] < 50.0
    cv_mae = float(mean_absolute_error(y[nw_mask], oof_ens[nw_mask])) if nw_mask.sum() > 5 else float(mean_absolute_error(y, oof_ens))
    cv_r2 = float(r2_score(y[nw_mask], oof_ens[nw_mask])) if nw_mask.sum() > 5 else float(r2_score(y, oof_ens))

    # Non-circular Veg-GEEI
    def _n01(s: pd.Series, lo: float, hi: float) -> np.ndarray:
        return np.clip((s.fillna(s.median()).to_numpy(dtype=np.float64) - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    df["veg_geei_score"] = np.round(
        100.0
        * (
            0.30 * _n01(df["ndvi_mean"], 0.08, 0.75)
            + 0.20 * _n01(df["core_tree_canopy_pct"], 0.0, 80.0)
            + 0.15 * _n01(df["evi_mean"], 0.05, 0.55)
            + 0.15 * _n01(df["ndmi_mean"], -0.15, 0.40)
            + 0.10 * _n01(df["veg_persistence_ratio"], 0.0, 1.0)
            + 0.10 * (1.0 - _n01(df["core_built_pct"], 0.0, 75.0))
        ),
        1,
    )
    rho_geei, _ = spearmanr(df.loc[nw_mask, "veg_geei_score"], df.loc[nw_mask, "lst_mean_c"]) if nw_mask.sum() > 10 else (0.0, 1.0)

    # Full fit for Counterfactual Urban Park Simulation
    rf.fit(X, y); et.fit(X, y); rg.fit(X, y)
    base_p = 0.45 * rf.predict(X) + 0.40 * et.predict(X) + 0.15 * rg.predict(X)
    X_park = X.copy()
    shift = np.clip(0.55 * df["core_grass_bare_pct"] + 0.25 * df["core_built_pct"] + 0.20 * df["core_crop_pct"], 8.0, 45.0)
    X_park["core_tree_canopy_pct"] = np.clip(X_park["core_tree_canopy_pct"] + shift, 0.0, 100.0)
    X_park["core_built_pct"] = np.clip(X_park["core_built_pct"] - 0.25 * shift, 0.0, 100.0)
    X_park["core_grass_bare_pct"] = np.clip(X_park["core_grass_bare_pct"] - 0.55 * shift, 0.0, 100.0)
    X_park["ndvi_mean"] = np.clip(X_park["ndvi_mean"].fillna(0.25) + 0.26 * (shift / 35.0), -0.2, 0.90)
    X_park["evi_mean"] = np.clip(X_park["evi_mean"].fillna(0.18) + 0.18 * (shift / 35.0), -0.2, 0.75)
    X_park["ndmi_mean"] = np.clip(X_park["ndmi_mean"].fillna(0.0) + 0.12 * (shift / 35.0), -0.3, 0.60)
    X_park["ndbi_mean"] = np.clip(X_park["ndbi_mean"].fillna(0.05) - 0.12 * (shift / 35.0), -0.6, 0.6)
    X_park["veg_persistence_ratio"] = 1.0
    park_p = 0.45 * rf.predict(X_park) + 0.40 * et.predict(X_park) + 0.15 * rg.predict(X_park)
    df["sim_delta_lst_urban_park_c"] = np.round(np.minimum(park_p - base_p, 0.0), 2)

    # Candidate opportunity & Priority score
    base_pop = float(info["pop_density_km2"])
    df["pop_within_500m"] = np.round(base_pop * 0.25 * np.clip(0.4 + df["surrounding_built_500m_pct"] / 25.0, 0.4, 5.0)).astype(int)
    df["is_candidate_underutilized"] = (
        (df["core_water_pct"] < 40.0)
        & (df["core_tree_canopy_pct"] < 55.0)
        & ((df["core_grass_bare_pct"] >= 15.0) | ((df["core_crop_pct"] >= 20.0) & (df["surrounding_built_500m_pct"] >= 15.0)) | ((df["core_built_pct"] >= 25.0) & (df["uhi_intensity_c"] >= 1.5)))
    )

    prio = 100.0 * (
        0.35 * _n01(df["uhi_intensity_c"], -1.0, 6.0)
        + 0.30 * _n01(-df["sim_delta_lst_urban_park_c"], 0.0, 3.5)
        + 0.20 * _n01(np.log1p(df["pop_within_500m"]), np.log1p(20), np.log1p(3000))
        + 0.15 * _n01(df["core_grass_bare_pct"] + 0.5 * df["core_built_pct"], 0.0, 80.0)
    )
    prio = np.where((df["core_water_pct"] >= 50.0) | (df["core_tree_canopy_pct"] >= 65.0), prio * 0.30, prio)
    df["investment_priority_score"] = np.round(np.clip(prio, 0.0, 100.0), 1)
    q85 = float(df["investment_priority_score"].quantile(0.85))
    df["priority_tier"] = np.where(df["investment_priority_score"] >= q85, "Tier 1: Critical Priority", "Tier 2–4: Standard")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "province_th": province_th,
        "province_en": info["province_en"],
        "region_th": info["region_th"],
        "utm_crs": utm_crs,
        "bbox_wgs84": list(bbox),
        "n_cells": int(len(df)),
        "area_km2": round(len(df) * 0.25, 2),
        "s2_scenes_used": len(s2_res),
        "landsat_scenes_used": len(l8_res),
        "spatial_cv_mae_c": round(cv_mae, 3),
        "spatial_cv_r2": round(cv_r2, 4),
        "veg_geei_spearman_rho": round(float(rho_geei), 4) if np.isfinite(rho_geei) else 0.0,
        "mean_lst_c": round(float(df["lst_mean_c"].mean()), 2),
        "mean_sim_cooling_c": round(float(df["sim_delta_lst_urban_park_c"].mean()), 2),
        "candidate_cells": int(df["is_candidate_underutilized"].sum()),
    }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = _slugify(info["province_en"])
    df.to_csv(CACHE_DIR / f"{slug}_500m_predictions.csv", index=False, encoding="utf-8-sig")
    (CACHE_DIR / f"{slug}_500m_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return df, summary
