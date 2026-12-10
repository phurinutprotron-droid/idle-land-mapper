"""Edge-Aware Parcel Boundary Detection (OBIA) on 10m Sentinel-2 L2A Imagery.

Instead of a rigid square 5x5 box that spills over into roads or neighboring roofs,
this module reads a 25x25 pixel (250m x 250m) Sentinel-2 10m window around (lat, lon),
detects spectral/NDVI boundaries (roads, fences, canals, walls) via Sobel gradients,
and runs edge-constrained region growing from the center seed to delineate THAT plot's
actual extent, area (in rai), and interior-only vegetation metrics.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, sobel
from scipy.spatial import ConvexHull

from .stac_live import STAC_URL


def detect_parcel_boundary_sentinel2(
    lat: float,
    lon: float,
    window_px: int = 25,
    start_date: str = "2025-01-01",
    end_date: str = "2026-12-09",
    max_cloud: int = 15,
    ndvi_tol: float = 0.16,
    edge_percentile: float = 78.0,
) -> Optional[Dict]:
    """Detect the visible boundary of the parcel containing (lat, lon) on latest clear Sentinel-2 10m scene.

    Returns dict with:
      - scene_date, n_pixels, est_area_sqm, est_area_rai
      - interior_ndvi, interior_savi, interior_ndbi, interior_soil_gap, interior_veg_pct
      - polygon_latlon: list of (lat, lon) vertices of the detected parcel boundary
      - ndvi_grid (2D), mask_grid (2D bool), edge_grid (2D)
      - interior_df: per-pixel DataFrame strictly inside the detected boundary
    """
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    client = Client.open(STAC_URL)
    delta = 0.003
    search = client.search(
        collections=["sentinel-2-l2a"],
        bbox=[lon - delta, lat - delta, lon + delta, lat + delta],
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
        max_items=20,
    )
    items = sorted(list(search.items()), key=lambda it: it.datetime, reverse=True)
    if not items:
        return None

    item = items[0]
    scene_date = pd.to_datetime(item.datetime).strftime("%Y-%m-%d")
    half = window_px // 2

    def _read_10m(asset_name: str):
        with rasterio.open(item.assets[asset_name].href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
            r0, c0 = src.index(xs[0], ys[0])
            win = Window(c0 - half, r0 - half, window_px, window_px)
            arr = src.read(1, window=win).astype(float)
            return arr, src.crs, src.transform, r0, c0

    red_raw, crs, tfm, r0, c0 = _read_10m("red")
    nir_raw, _, _, _, _ = _read_10m("nir")
    grn_raw, _, _, _, _ = _read_10m("green")

    if red_raw.shape != (window_px, window_px) or nir_raw.shape != (window_px, window_px):
        return None

    # Read SWIR16 (20m) for NDBI per pixel
    swir_10m = None
    if "swir16" in item.assets:
        with rasterio.open(item.assets["swir16"].href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
            rs0, cs0 = src.index(xs[0], ys[0])
            h20 = max(2, half // 2 + 2)
            w20 = src.read(1, window=Window(max(0, cs0 - h20), max(0, rs0 - h20), 2 * h20 + 1, 2 * h20 + 1)).astype(float)
            s_tfm = src.transform
            r_off, c_off = max(0, rs0 - h20), max(0, cs0 - h20)
            swir_10m = np.zeros((window_px, window_px), dtype=float)
            for iy in range(window_px):
                for ix in range(window_px):
                    x_u, y_u = tfm * (c0 - half + ix + 0.5, r0 - half + iy + 0.5)
                    c20, r20 = ~s_tfm * (x_u, y_u)
                    ri = int(np.clip(int(r20) - r_off, 0, w20.shape[0] - 1))
                    ci = int(np.clip(int(c20) - c_off, 0, w20.shape[1] - 1))
                    swir_10m[iy, ix] = w20[ri, ci]

    r = np.maximum(0.0001, red_raw / 10000.0)
    n = np.maximum(0.0001, nir_raw / 10000.0)
    g = np.maximum(0.0001, grn_raw / 10000.0)
    s = np.maximum(0.0001, swir_10m / 10000.0) if swir_10m is not None else n

    ndvi = np.clip((n - r) / (n + r), -1.0, 1.0)
    savi = np.clip(((n - r) / (n + r + 0.5)) * 1.5, -1.0, 1.0)
    ndbi = np.clip((s - n) / (s + n), -1.0, 1.0)

    # Multi-band Sobel edge magnitude (detects roads, concrete walls, canals, fence lines)
    def _grad(mat: np.ndarray) -> np.ndarray:
        gx = sobel(mat, axis=1)
        gy = sobel(mat, axis=0)
        mag = np.hypot(gx, gy)
        return mag / (np.percentile(mag, 95) + 1e-6)

    edge_map = 0.50 * _grad(ndvi) + 0.25 * _grad(r) + 0.25 * _grad(g)
    edge_thresh = float(np.percentile(edge_map, edge_percentile))

    # Edge-constrained BFS region growing from center seed (half, half)
    seed_ndvi = float(ndvi[half, half])
    seed_r = float(r[half, half])
    mask = np.zeros((window_px, window_px), dtype=bool)
    visited = np.zeros((window_px, window_px), dtype=bool)
    q = deque([(half, half)])
    visited[half, half] = True
    mask[half, half] = True

    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < window_px and 0 <= nx < window_px) or visited[ny, nx]:
                continue
            visited[ny, nx] = True

            # Stop if hitting a strong physical boundary edge OR sharp NDVI/reflectance discontinuity
            ndvi_diff_seed = abs(float(ndvi[ny, nx]) - seed_ndvi)
            ndvi_step = abs(float(ndvi[ny, nx]) - float(ndvi[cy, cx]))
            r_diff = abs(float(r[ny, nx]) - seed_r)
            is_hard_edge = float(edge_map[ny, nx]) > edge_thresh and ndvi_step > 0.08

            if ndvi_diff_seed <= ndvi_tol and ndvi_step <= 0.12 and r_diff <= 0.08 and not is_hard_edge:
                mask[ny, nx] = True
                q.append((ny, nx))

    # Fill small 1-pixel interior holes (e.g., isolated tree shadow / small shed inside the plot)
    mask = binary_fill_holes(mask)

    # Extract interior pixel coordinates and trace boundary polygon
    ys_idx, xs_idx = np.where(mask)
    n_pixels = int(len(ys_idx))
    est_area_sqm = n_pixels * 100.0  # Sentinel-2 10m x 10m = 100 sqm per pixel
    est_area_rai = round(est_area_sqm / 1600.0, 2)

    interior_rows = []
    corner_pts_utm: List[Tuple[float, float]] = []
    for iy, ix in zip(ys_idx, xs_idx):
        r_px = r0 - half + int(iy)
        c_px = c0 - half + int(ix)
        x_c, y_c = tfm * (c_px + 0.5, r_px + 0.5)
        lon_p, lat_p = transform(crs, "EPSG:4326", [x_c], [y_c])
        interior_rows.append(
            {
                "px_y": int(iy),
                "px_x": int(ix),
                "lat": round(float(lat_p[0]), 6),
                "lon": round(float(lon_p[0]), 6),
                "ndvi": round(float(ndvi[iy, ix]), 3),
                "savi": round(float(savi[iy, ix]), 3),
                "ndbi": round(float(ndbi[iy, ix]), 3),
                "soil_gap": round(float(ndvi[iy, ix] - savi[iy, ix]), 3),
            }
        )
        # Collect outer pixel corners for boundary polygon
        for dc, dr in ((0, 0), (1, 0), (1, 1), (0, 1)):
            xc, yc = tfm * (c_px + dc, r_px + dr)
            corner_pts_utm.append((xc, yc))

    # Build clean closed boundary polygon in WGS84 (ConvexHull of detected parcel pixels' outer corners)
    pts_arr = np.array(corner_pts_utm, dtype=float)
    hull = ConvexHull(pts_arr)
    hull_pts = pts_arr[hull.vertices]
    lons_h, lats_h = transform(crs, "EPSG:4326", hull_pts[:, 0].tolist(), hull_pts[:, 1].tolist())
    polygon_latlon = [(round(float(la), 6), round(float(lo), 6)) for la, lo in zip(lats_h, lons_h)]
    polygon_latlon.append(polygon_latlon[0])  # close ring

    int_df = pd.DataFrame(interior_rows)
    int_ndvi = float(int_df["ndvi"].mean())
    int_savi = float(int_df["savi"].mean())
    int_ndbi = float(int_df["ndbi"].mean())
    int_veg_pct = float((int_df["ndvi"] >= 0.30).mean() * 100.0)

    return {
        "scene_date": scene_date,
        "n_pixels": n_pixels,
        "est_area_sqm": int(est_area_sqm),
        "est_area_rai": est_area_rai,
        "interior_ndvi": round(int_ndvi, 3),
        "interior_savi": round(int_savi, 3),
        "interior_ndbi": round(int_ndbi, 3),
        "interior_soil_gap": round(int_ndvi - int_savi, 3),
        "interior_veg_pct": round(int_veg_pct, 1),
        "polygon_latlon": polygon_latlon,
        "ndvi_grid": np.round(ndvi, 3),
        "mask_grid": mask,
        "edge_grid": np.round(edge_map, 3),
        "interior_df": int_df,
    }
