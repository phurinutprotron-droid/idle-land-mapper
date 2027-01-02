"""Re-scan Chiang Mai 500x500m with MGRS-tile-aware Sentinel-2 L2A (covering BOTH
47QMA and 47QNA tiles for ~100% optical NDVI/EVI/NDMI coverage) + true 30m Copernicus
DEM GLO-30 terrain slope_deg.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.grid_500m_engine import run_province_500m_scan


def main() -> None:
    df, summary = run_province_500m_scan(
        "เชียงใหม่", half_deg=0.06, max_s2_scenes=12, max_l8_scenes=8, force_refresh=True
    )
    na_cnt = int(df["ndvi_mean"].isna().sum())
    cov_pct = round(100.0 * (1.0 - na_cnt / max(len(df), 1)), 1)
    print(
        f"Chiang Mai rescanned: {len(df)} cells | NDVI missing={na_cnt} ({100.0 - cov_pct:.1f}%) | "
        f"MAE={summary['spatial_cv_mae_c']}°C | R²={summary['spatial_cv_r2']}"
    )

    fn = ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_predictions.csv"
    df = pd.read_csv(fn)
    pc = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    bbox = [
        float(df["lon"].min()) - 0.02,
        float(df["lat"].min()) - 0.02,
        float(df["lon"].max()) + 0.02,
        float(df["lat"].max()) + 0.02,
    ]
    items = list(pc.search(collections=["cop-dem-glo-30"], bbox=bbox, max_items=4).items())
    xs, ys = transform("EPSG:4326", "EPSG:32647", df["lon"].tolist(), df["lat"].tolist())
    xs, ys = np.array(xs), np.array(ys)
    minx, maxx = float(xs.min()) - 300.0, float(xs.max()) + 300.0
    miny, maxy = float(ys.min()) - 300.0, float(ys.max()) + 300.0
    px = 30.0
    ncols = int(np.ceil((maxx - minx) / px))
    nrows = int(np.ceil((maxy - miny) / px))
    tf = from_origin(minx, maxy, px, px)
    dem = np.full((nrows, ncols), np.nan, dtype=np.float32)
    for it in items:
        tmp = np.full((nrows, ncols), np.nan, dtype=np.float32)
        with rasterio.open(it.assets["data"].href) as src:
            reproject(
                rasterio.band(src, 1),
                tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=tf,
                dst_crs="EPSG:32647",
                resampling=Resampling.bilinear,
                dst_nodata=np.nan,
            )
        dem = np.where(np.isnan(dem), tmp, dem)

    gy, gx = np.gradient(dem, px)
    slope_30m = np.degrees(np.arctan(np.hypot(gx, gy)))
    slopes = []
    for x, y in zip(xs, ys):
        c0 = max(0, int(np.floor((x - 250.0 - minx) / px)))
        c1 = min(ncols, int(np.ceil((x + 250.0 - minx) / px)))
        r0 = max(0, int(np.floor((maxy - (y + 250.0)) / px)))
        r1 = min(nrows, int(np.ceil((maxy - (y - 250.0)) / px)))
        patch = slope_30m[r0:r1, c0:c1]
        slopes.append(round(float(np.nanmean(patch)) if np.isfinite(patch).any() else 1.0, 2))
    df["slope_deg"] = slopes
    df.to_csv(fn, index=False, encoding="utf-8-sig")

    sum_path = ROOT / "data" / "city_500m_cache" / "chiang_mai_500m_summary.json"
    s = json.loads(sum_path.read_text(encoding="utf-8"))
    s["optical_ndvi_coverage_pct"] = cov_pct
    s["slope_source"] = "Copernicus DEM GLO-30 (30m native gradient averaged per 500m cell)"
    sum_path.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Chiang Mai 30m DEM slope attached: max={max(slopes)}°, gt20deg={sum(v > 20 for v in slopes)}, optical_cov={cov_pct}%")


if __name__ == "__main__":
    main()
