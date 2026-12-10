"""Multi-Satellite Live Fusion (4 Free Constellations, Zero API Key Required).

Combines:
1. Sentinel-2 L2A (ESA, 10m Optical): NDVI, SAVI, NDBI, SCL cloud mask (via Element84 STAC)
2. Sentinel-1 RTC (ESA, 10m Radar SAR): VV, VH, VH/VV dB ratio — cloud-free canopy structure (via Microsoft Planetary Computer)
3. Landsat 8 & 9 C2 L2 (NASA/USGS, 30m Thermal): Land Surface Temperature (°C) — irrigated farm vs hot urban/bare lot
4. Copernicus DEM GLO-30 (ESA, 30m Elevation): Elevation (m) & local terrain slope (°)
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd


PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
E84_STAC_URL = "https://earth-search.aws.element84.com/v1"


def fetch_sentinel1_sar_point(
    lat: float,
    lon: float,
    start_date: str = "2024-06-01",
    end_date: str = "2026-12-09",
    max_scenes: int = 4,
) -> pd.DataFrame:
    """Fetch real cloud-free Sentinel-1 RTC Radar SAR (VV, VH, VH/VV dB) via Planetary Computer."""
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)
    delta = 0.002
    search = client.search(
        collections=["sentinel-1-rtc"],
        bbox=[lon - delta, lat - delta, lon + delta, lat + delta],
        datetime=f"{start_date}/{end_date}",
        max_items=20,
    )
    items = sorted(list(search.items()), key=lambda it: it.datetime)
    if not items:
        return pd.DataFrame(columns=["date", "vv_db", "vh_db", "vh_vv_ratio_db"])
    if len(items) > max_scenes:
        idxs = np.linspace(0, len(items) - 1, max_scenes, dtype=int)
        items = [items[i] for i in idxs]

    rows = []
    for item in items:
        if "vv" not in item.assets or "vh" not in item.assets:
            continue
        try:
            def _read_lin(href: str) -> Optional[float]:
                with rasterio.open(href) as src:
                    xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                    r, c = src.index(xs[0], ys[0])
                    if r < 1 or c < 1 or r >= src.height - 1 or c >= src.width - 1:
                        return None
                    arr = src.read(1, window=Window(c - 1, r - 1, 3, 3)).astype(float)
                    valid = arr[(arr > 0) & np.isfinite(arr)]
                    return float(np.median(valid)) if valid.size > 0 else None

            vv = _read_lin(item.assets["vv"].href)
            vh = _read_lin(item.assets["vh"].href)
            if vv is None or vh is None:
                continue
            vv_db = 10.0 * np.log10(max(1e-6, vv))
            vh_db = 10.0 * np.log10(max(1e-6, vh))
            rows.append(
                {
                    "date": pd.to_datetime(item.datetime).tz_localize(None),
                    "vv_db": round(float(vv_db), 2),
                    "vh_db": round(float(vh_db), 2),
                    "vh_vv_ratio_db": round(float(vh_db - vv_db), 2),
                }
            )
        except Exception:
            continue

    return pd.DataFrame(rows)


def fetch_landsat_thermal_point(
    lat: float,
    lon: float,
    start_date: str = "2024-01-01",
    end_date: str = "2026-12-09",
    max_cloud: int = 25,
    max_scenes: int = 4,
) -> pd.DataFrame:
    """Fetch real Landsat 8/9 Collection 2 L2 Land Surface Temperature (°C) via Planetary Computer."""
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)
    delta = 0.002
    search = client.search(
        collections=["landsat-c2-l2"],
        bbox=[lon - delta, lat - delta, lon + delta, lat + delta],
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
        max_items=20,
    )
    items = sorted(list(search.items()), key=lambda it: it.datetime)
    if not items:
        return pd.DataFrame(columns=["date", "lst_celsius", "platform"])
    if len(items) > max_scenes:
        idxs = np.linspace(0, len(items) - 1, max_scenes, dtype=int)
        items = [items[i] for i in idxs]

    rows = []
    for item in items:
        if "lwir11" not in item.assets:
            continue
        try:
            with rasterio.open(item.assets["lwir11"].href) as src:
                xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
                r, c = src.index(xs[0], ys[0])
                if r < 1 or c < 1 or r >= src.height - 1 or c >= src.width - 1:
                    continue
                arr = src.read(1, window=Window(c - 1, r - 1, 3, 3)).astype(float)
                valid = arr[arr > 0]
                if valid.size == 0:
                    continue
                # Official USGS Landsat C2 L2 Surface Temperature formula: Kelvin = DN * 0.00341802 + 149.0
                kelvin = float(np.median(valid)) * 0.00341802 + 149.0
                celsius = kelvin - 273.15
                if 10.0 <= celsius <= 65.0:
                    rows.append(
                        {
                            "date": pd.to_datetime(item.datetime).tz_localize(None),
                            "lst_celsius": round(celsius, 1),
                            "platform": str(item.properties.get("platform", "landsat")),
                        }
                    )
        except Exception:
            continue

    return pd.DataFrame(rows)


def fetch_copernicus_dem_point(lat: float, lon: float) -> Dict[str, Optional[float]]:
    """Fetch real Copernicus DEM GLO-30 elevation (m) & local slope (°) via Planetary Computer."""
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    try:
        client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)
        delta = 0.002
        items = list(
            client.search(
                collections=["cop-dem-glo-30"],
                bbox=[lon - delta, lat - delta, lon + delta, lat + delta],
                max_items=1,
            ).items()
        )
        if not items or "data" not in items[0].assets:
            return {"elevation_m": None, "slope_deg": None}

        with rasterio.open(items[0].assets["data"].href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
            r, c = src.index(xs[0], ys[0])
            arr = src.read(1, window=Window(max(0, c - 1), max(0, r - 1), 3, 3)).astype(float)
            elev = float(arr[arr.shape[0] // 2, arr.shape[1] // 2])
            if arr.shape == (3, 3):
                dz_dy, dz_dx = np.gradient(arr, 30.0)
                slope = float(np.degrees(np.arctan(np.hypot(dz_dx[1, 1], dz_dy[1, 1]))))
            else:
                slope = 0.0
            return {"elevation_m": round(elev, 1), "slope_deg": round(slope, 2)}
    except Exception:
        return {"elevation_m": None, "slope_deg": None}


ESA_WORLDCOVER_LABELS: Dict[int, str] = {
    10: "ไม้ยืนต้น / ป่า (Tree cover)",
    20: "ไม้พุ่ม (Shrubland)",
    30: "ทุ่งหญ้า / รกร้าง (Grassland)",
    40: "พื้นที่เกษตรกรรม (Cropland)",
    50: "สิ่งปลูกสร้าง / เมือง (Built-up)",
    60: "ดินโล่ง / ไม่มีพืช (Bare / Sparse)",
    80: "แหล่งน้ำ (Water)",
    90: "พื้นที่ชุ่มน้ำ (Wetland)",
    95: "ป่าชายเลน (Mangroves)",
}


def fetch_esa_worldcover_point(lat: float, lon: float) -> Dict[str, Optional[str]]:
    """Fetch official ESA WorldCover 10m land-cover classification via Planetary Computer (Free)."""
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    try:
        client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)
        delta = 0.002
        items = sorted(
            list(
                client.search(
                    collections=["esa-worldcover"],
                    bbox=[lon - delta, lat - delta, lon + delta, lat + delta],
                    max_items=2,
                ).items()
            ),
            key=lambda it: it.id,
            reverse=True,
        )
        if not items or "map" not in items[0].assets:
            return {"code": None, "label": None}

        with rasterio.open(items[0].assets["map"].href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
            r, c = src.index(xs[0], ys[0])
            val = int(src.read(1, window=Window(c, r, 1, 1))[0, 0])
            return {"code": str(val), "label": ESA_WORLDCOVER_LABELS.get(val, f"Class {val}")}
    except Exception:
        return {"code": None, "label": None}


def predict_live_5sat_ensemble(
    s2_df: pd.DataFrame,
    grid_df: Optional[pd.DataFrame],
    s1_df: pd.DataFrame,
    l8_df: pd.DataFrame,
    dem_info: Dict[str, Optional[float]],
    wc_info: Dict[str, Optional[str]],
    model_path: str = "models/idle_land_ensemble.joblib",
) -> Optional[Dict[str, float]]:
    """Run the saved 5-Satellite Stacking Ensemble on live multi-satellite observations."""
    from pathlib import Path
    import joblib
    from .features import fit_harmonic_regression

    p = Path(model_path)
    if not p.exists() or s2_df.empty:
        return None

    bundle = joblib.load(p)
    model = bundle["model"]
    le = bundle["label_encoder"]
    feat_cols = bundle["features"]

    ndvi = s2_df["ndvi"].to_numpy(dtype=float)
    savi = s2_df["savi"].to_numpy(dtype=float)
    ndbi = s2_df["ndbi"].to_numpy(dtype=float)
    months = ((s2_df["date"] - s2_df["date"].min()).dt.days / 30.44).to_numpy(dtype=float)

    ndvi_mean = float(np.mean(ndvi))
    ndvi_std = float(np.std(ndvi))
    savi_mean = float(np.mean(savi))
    ndbi_mean = float(np.mean(ndbi))
    mid = max(1, len(ndvi) // 2)
    recent_jump = float(np.mean(ndvi[mid:]) - np.mean(ndvi[:mid])) if len(ndvi) >= 4 else 0.0
    slope_yr = float(np.polyfit(months, ndvi, 1)[0]) * 12.0 if len(ndvi) >= 3 and months[-1] > 0 else 0.0
    ndbi_slope = float(np.polyfit(months, ndbi, 1)[0]) * 12.0 if len(ndbi) >= 3 and months[-1] > 0 else 0.0
    amp1, amp2, h_rmse = fit_harmonic_regression(months, ndvi) if len(ndvi) >= 6 else (0.0, 0.0, 0.0)

    sar_vals = s1_df["vh_vv_ratio_db"].to_numpy(dtype=float) if not s1_df.empty else np.array([-7.5])
    lst_vals = l8_df["lst_celsius"].to_numpy(dtype=float) if not l8_df.empty else np.array([36.0])
    wc_code = str(wc_info.get("code") or "")
    veg_cov = float((grid_df["ndvi"] >= 0.30).mean() * 100.0) if (grid_df is not None and not grid_df.empty) else float(np.clip((ndvi_mean - 0.15) / 0.45 * 100.0, 0.0, 100.0))

    # Proxy Dynamic World & urban surround from ESA WorldCover + NDBI when GEE is not connected
    esa_crop = 1 if wc_code == "40" else 0
    esa_built = 1 if wc_code == "50" else 0
    esa_grass = 1 if wc_code in ("20", "30", "60") else 0
    dw_crops_proxy = 0.65 if esa_crop else (0.20 if esa_grass else 0.10)
    dw_grass_proxy = 0.60 if esa_grass else (0.20 if esa_crop else 0.35)
    urban_proxy = float(np.clip(0.55 + ndbi_mean * 1.5 + (0.20 if esa_built else -0.10), 0.10, 0.95))

    row_map = {
        "ndvi_mean": ndvi_mean,
        "ndvi_std": ndvi_std,
        "ndvi_p10": float(np.percentile(ndvi, 10)),
        "ndvi_p90": float(np.percentile(ndvi, 90)),
        "ndvi_iqr": float(np.percentile(ndvi, 75) - np.percentile(ndvi, 25)),
        "ndvi_amplitude": float(np.percentile(ndvi, 95) - np.percentile(ndvi, 5)),
        "ndvi_slope_5yr": slope_yr,
        "harvest_cycles_per_yr": float(np.sum(np.diff(ndvi) < -0.14)) / max(1.0, (months[-1] / 12.0) if len(months) > 1 and months[-1] > 0 else 1.0),
        "early_ndvi_mean": float(np.mean(ndvi[:mid])),
        "recent_ndvi_mean": float(np.mean(ndvi[mid:])),
        "recent_greenup_jump": recent_jump,
        "max_6m_jump": max(0.0, recent_jump),
        "ndvi_low_months_ratio": float(np.mean(ndvi < 0.25)),
        "harmonic_amp1": amp1,
        "harmonic_amp2": amp2,
        "harmonic_rmse": h_rmse,
        "savi_mean": savi_mean,
        "soil_exposure_gap": ndvi_mean - savi_mean,
        "savi_to_ndvi_ratio": savi_mean / (ndvi_mean + 0.05),
        "ndbi_mean": ndbi_mean,
        "ndbi_slope_5yr": ndbi_slope,
        "sar_vh_vv_ratio_mean": float(np.mean(sar_vals)),
        "sar_vh_vv_std": float(np.std(sar_vals)),
        "sar_recent_jump": 0.0,
        "dw_crops_mean": dw_crops_proxy,
        "dw_grass_shrub_mean": dw_grass_proxy,
        "dw_crops_vs_shrub_ratio": dw_crops_proxy / (dw_grass_proxy + 0.05),
        "lst_mean_c": float(np.mean(lst_vals)),
        "lst_dry_season_c": float(np.max(lst_vals)),
        "elevation_m": float(dem_info.get("elevation_m") or 10.0),
        "slope_deg": float(dem_info.get("slope_deg") or 1.5),
        "esa_wc_cropland": esa_crop,
        "esa_wc_built": esa_built,
        "esa_wc_grass_shrub": esa_grass,
        "veg_coverage_pct": veg_cov,
        "coverage_deficit_from_75": max(0.0, 75.0 - veg_cov),
        "agri_continuity_ratio": float(np.mean(ndvi >= 0.35)),
        "pre_jan_greenup_spike": max(0.0, recent_jump * 0.5),
        "urban_surround_ratio": urban_proxy,
        "tax_incentive_index": float(np.log1p(50_000.0 * 8.0) * urban_proxy),
        "est_price_per_sqw": 50_000.0,
        "area_rai": 8.0,
    }

    X_live = np.array([[row_map[c] for c in feat_cols]], dtype=float)
    probs = model.predict_proba(X_live)[0]
    classes = list(le.classes_)
    return {c: round(float(pr * 100.0), 1) for c, pr in zip(classes, probs)}


def predict_live_real_pure36(
    s2_df: pd.DataFrame,
    grid_df: Optional[pd.DataFrame],
    s1_df: pd.DataFrame,
    l8_df: pd.DataFrame,
    dem_info: Dict[str, Optional[float]],
    model_path: str = "models/idle_land_real_pure36.joblib",
) -> Optional[Dict[str, float]]:
    """Run the LEAK-FREE REAL-DATA model trained on 36 pure Central Thailand sites (86.1% 5-fold CV / 83.3% Spatial CV)."""
    from pathlib import Path
    import joblib
    from .features import fit_harmonic_regression

    p = Path(model_path)
    if not p.exists() or s2_df.empty:
        return None

    bundle = joblib.load(p)
    model = bundle["model"]
    le = bundle["label_encoder"]
    feat_cols = bundle["features"]

    ndvi = s2_df["ndvi"].to_numpy(dtype=float)
    savi = s2_df["savi"].to_numpy(dtype=float)
    ndbi = s2_df["ndbi"].to_numpy(dtype=float)
    ndwi = s2_df["ndwi"].to_numpy(dtype=float) if "ndwi" in s2_df.columns else -ndvi
    mndwi = s2_df["mndwi"].to_numpy(dtype=float) if "mndwi" in s2_df.columns else -0.5 * (ndvi + ndbi)
    water_scl_ratio = float((s2_df["scl_mode"] == 6).mean()) if "scl_mode" in s2_df.columns else 0.0
    months = ((s2_df["date"] - s2_df["date"].min()).dt.days / 30.44).to_numpy(dtype=float)
    mid = max(1, len(ndvi) // 2)
    amp1 = fit_harmonic_regression(months, ndvi)[0] if len(ndvi) >= 6 else 0.0
    veg_cov = (
        float((grid_df["ndvi"] >= 0.30).mean() * 100.0)
        if (grid_df is not None and not grid_df.empty)
        else float(np.clip((np.mean(ndvi) - 0.15) / 0.45 * 100.0, 0.0, 100.0))
    )

    row_map = {
        "ndvi_mean": float(np.mean(ndvi)),
        "ndvi_std": float(np.std(ndvi)),
        "savi_mean": float(np.mean(savi)),
        "soil_exposure_gap": float(np.mean(ndvi) - np.mean(savi)),
        "ndbi_mean": float(np.mean(ndbi)),
        "ndwi_mean": float(np.mean(ndwi)),
        "mndwi_mean": float(np.mean(mndwi)),
        "water_scl_ratio": water_scl_ratio,
        "recent_greenup_jump": float(np.mean(ndvi[mid:]) - np.mean(ndvi[:mid])) if len(ndvi) >= 4 else 0.0,
        "harmonic_amp1": float(amp1),
        "agri_continuity_ratio": float(np.mean(ndvi >= 0.35)),
        "veg_coverage_pct": veg_cov,
        "sar_vh_vv_mean": float(s1_df["vh_vv_ratio_db"].mean()) if not s1_df.empty else -7.5,
        "sar_vv_mean": float(s1_df["vv_db"].mean()) if not s1_df.empty else -9.0,
        "sar_vh_mean": float(s1_df["vh_db"].mean()) if not s1_df.empty else -16.5,
        "lst_mean_c": float(l8_df["lst_celsius"].mean()) if not l8_df.empty else 36.0,
        "lst_max_c": float(l8_df["lst_celsius"].max()) if not l8_df.empty else 40.0,
        "elevation_m": float(dem_info.get("elevation_m") or 10.0),
        "slope_deg": float(dem_info.get("slope_deg") or 1.5),
    }

    X_live = np.array([[row_map.get(c, 0.0) for c in feat_cols]], dtype=float)
    probs = model.predict_proba(X_live)[0]
    classes = list(le.classes_)
    return {c: round(float(pr * 100.0), 1) for c, pr in zip(classes, probs)}
