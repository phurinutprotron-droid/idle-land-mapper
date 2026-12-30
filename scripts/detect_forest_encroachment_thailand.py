"""All-Thailand Forest Encroachment & Canopy Disturbance Harvester + Detector (77 Provinces).

Harvests 100% REAL historical baseline (2020–2021) and fire/burn (2023–2025) NASA MODIS
observations across all 21,201 5x5 km land cells of Thailand (~530,025 km²):
1. NASA MODIS 13A1 (500 m, Wet Aug–Oct 2020 & Dry Feb–Apr 2021) -> Baseline NDVI, EVI, NDMI
2. NASA MODIS 11A2 (1 km, Dry Feb–Apr 2021) -> Baseline Dry LST (°C)
3. NASA MODIS 64A1 (500 m Burned Area, 2023–2025) -> Count of burned months per cell
4. NASA MODIS 14A2 (1 km Active Fire FireMask, 2024–2025) -> Count of fire detections per cell

Merges with verified 2024–2025 national observations (`data/thailand_v6_national_predictions.csv`),
executes Module F (`compute_forest_encroachment_scores`), and saves:
- data/thailand_forest_encroachment_national.csv
- data/thailand_forest_encroachment_summary.json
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict_thailand_national import _sample_modis_asset_over_points
from src.forest_encroachment import compute_forest_encroachment_scores

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TH_BBOX = [97.35, 5.60, 105.65, 20.46]


def _count_modis_events_over_points(
    items: List[Any],
    asset_key: str,
    lats: np.ndarray,
    lons: np.ndarray,
    threshold_min: float,
    max_per_tile: int = 12,
) -> np.ndarray:
    """Count how many scenes in a MODIS collection detect a burn/fire event (>= threshold_min) at each point."""
    by_tile: Dict[str, List[Any]] = {}
    for it in sorted(items, key=lambda x: x.datetime or datetime.min.replace(tzinfo=timezone.utc)):
        parts = it.id.split(".")
        tile = parts[2] if len(parts) > 2 else it.id
        by_tile.setdefault(tile, []).append(it)

    selected: List[Any] = []
    for _, t_items in sorted(by_tile.items()):
        if len(t_items) <= max_per_tile:
            selected.extend(t_items)
        else:
            idxs = np.linspace(0, len(t_items) - 1, max_per_tile, dtype=int)
            selected.extend([t_items[i] for i in idxs])

    n_pts = len(lats)
    hits = np.zeros(n_pts, dtype=np.int32)
    crs_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _read_one(item: Any) -> np.ndarray | None:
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
                # Sample a 3x3 neighborhood (~1.5–3 km) around cell center so narrow clearing/burns inside a 5km cell are NOT missed!
                detected = np.zeros(len(idx_in), dtype=bool)
                for dr in (-1, 0, 1):
                    rr = np.clip(rows + dr, 0, src.height - 1)
                    for dc in (-1, 0, 1):
                        cc = np.clip(cols + dc, 0, src.width - 1)
                        detected |= (arr[rr, cc] >= threshold_min)
                return idx_in[detected]
        except Exception as exc:
            print(f"    [WARN] Failed {item.id}/{asset_key}: {exc}", flush=True)
            return None

    if selected:
        r0 = _read_one(selected[0])
        if r0 is not None and len(r0) > 0:
            hits[r0] += 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_read_one, selected[1:]):
            if res is not None and len(res) > 0:
                hits[res] += 1

    return hits


def harvest_baseline_and_fire(nat_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    client = Client.open(PC_STAC_URL, modifier=pc.sign_inplace)
    lats = nat_df["lat"].to_numpy(dtype=np.float64)
    lons = nat_df["lon"].to_numpy(dtype=np.float64)
    df = nat_df.copy()

    print("[1/4] Fetching 2020 Wet & 2021 Dry Baseline MODIS 13A1 (NDVI/EVI/NIR/MIR 500m)...", flush=True)
    vi_wet20 = list(client.search(collections=["modis-13A1-061"], bbox=TH_BBOX, datetime="2020-08-01/2020-10-31", max_items=100).items())
    vi_dry21 = list(client.search(collections=["modis-13A1-061"], bbox=TH_BBOX, datetime="2021-02-01/2021-04-30", max_items=100).items())
    df["ndvi_base_wet_2020"] = _sample_modis_asset_over_points(vi_wet20, "500m_16_days_NDVI", lats, lons, 0.0001, 0.0, -0.2, 1.0, max_per_tile=3)
    df["ndvi_base_dry_2021"] = _sample_modis_asset_over_points(vi_dry21, "500m_16_days_NDVI", lats, lons, 0.0001, 0.0, -0.2, 1.0, max_per_tile=3)
    evi_w20 = _sample_modis_asset_over_points(vi_wet20, "500m_16_days_EVI", lats, lons, 0.0001, 0.0, -0.2, 1.0, max_per_tile=2)
    evi_d21 = _sample_modis_asset_over_points(vi_dry21, "500m_16_days_EVI", lats, lons, 0.0001, 0.0, -0.2, 1.0, max_per_tile=2)
    df["evi_base_2021"] = np.nanmean(np.column_stack([evi_w20, evi_d21]), axis=1)
    nir_d21 = _sample_modis_asset_over_points(vi_dry21, "500m_16_days_NIR_reflectance", lats, lons, 0.0001, 0.0, 0.001, 1.0, max_per_tile=2)
    mir_d21 = _sample_modis_asset_over_points(vi_dry21, "500m_16_days_MIR_reflectance", lats, lons, 0.0001, 0.0, 0.001, 1.0, max_per_tile=2)
    df["ndmi_base_2021"] = (nir_d21 - mir_d21) / (nir_d21 + mir_d21 + 1e-6)
    print(f"      Baseline VI coverage -> wet2020: {df['ndvi_base_wet_2020'].notna().mean()*100:.1f}%, dry2021: {df['ndvi_base_dry_2021'].notna().mean()*100:.1f}%", flush=True)

    print("[2/4] Fetching 2021 Dry Baseline MODIS 11A2 (LST 1km)...", flush=True)
    lst_d21 = list(client.search(collections=["modis-11A2-061"], bbox=TH_BBOX, datetime="2021-02-15/2021-04-30", max_items=120).items())
    df["lst_base_dry_2021_c"] = _sample_modis_asset_over_points(lst_d21, "LST_Day_1km", lats, lons, 0.02, -273.15, 15.0, 60.0, max_per_tile=3)
    print(f"      Baseline LST 2021 coverage -> {df['lst_base_dry_2021_c'].notna().mean()*100:.1f}%", flush=True)

    print("[3/4] Fetching NASA MODIS 64A1 Burned Area (500m, 2023–2025) & 14A2 Active Fire (1km, 2024–2025)...", flush=True)
    burn_items = list(client.search(collections=["modis-64A1-061"], bbox=TH_BBOX, datetime="2023-01-01/2025-05-01", max_items=150).items())
    fire_items = list(client.search(collections=["modis-14A2-061"], bbox=TH_BBOX, datetime="2024-01-01/2025-05-01", max_items=180).items())
    print(f"      Found {len(burn_items)} burned-area scenes and {len(fire_items)} active-fire scenes.", flush=True)
    df["burn_months_23_25"] = _count_modis_events_over_points(burn_items, "Burn_Date", lats, lons, threshold_min=1, max_per_tile=14)
    # MODIS 14A2 FireMask: 7=low, 8=nominal, 9=high confidence fire
    df["fire_detections_24_25"] = _count_modis_events_over_points(fire_items, "FireMask", lats, lons, threshold_min=7, max_per_tile=16)
    print(
        f"      Burned cells detected: {int((df['burn_months_23_25'] > 0).sum()):,} | "
        f"Active-fire cells detected: {int((df['fire_detections_24_25'] > 0).sum()):,}",
        flush=True,
    )

    meta = {
        "harvested_at_utc": datetime.now(timezone.utc).isoformat(),
        "modis_13a1_base_wet2020_scenes": len(vi_wet20),
        "modis_13a1_base_dry2021_scenes": len(vi_dry21),
        "modis_11a2_base_dry2021_scenes": len(lst_d21),
        "modis_64a1_burned_area_scenes": len(burn_items),
        "modis_14a2_active_fire_scenes": len(fire_items),
        "sources": [
            "ESA WorldCover 10m v2.0 (2021 Forest Canopy Baseline >= 25% Tree)",
            "NASA MODIS 13A1 500m (Wet 2020 & Dry 2021 Baseline vs Wet 2024 & Dry 2025)",
            "NASA MODIS 11A2 1km LST (Dry 2021 vs Dry 2025, regionally weather-detrended)",
            "NASA MODIS 64A1 500m Burned Area (2023–2025) & MODIS 14A2 1km Active Fire (2024–2025)",
        ],
    }
    return df, meta


def main() -> None:
    from_cache = "--from-cache" in sys.argv
    out_csv = ROOT / "data" / "thailand_forest_encroachment_national.csv"
    out_json = ROOT / "data" / "thailand_forest_encroachment_summary.json"
    nat_csv = ROOT / "data" / "thailand_v6_national_predictions.csv"

    if from_cache and out_csv.exists():
        print(f"Loading cached baseline & fire data from {out_csv}...", flush=True)
        raw_df = pd.read_csv(out_csv)
        meta = json.loads(out_json.read_text(encoding="utf-8")).get("provenance", {}) if out_json.exists() else {}
    else:
        nat_df = pd.read_csv(nat_csv)
        print(f"Loaded {len(nat_df):,} national cells from {nat_csv}.", flush=True)
        raw_df, meta = harvest_baseline_and_fire(nat_df)
        raw_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("[4/4] Computing Module F Forest Encroachment Risk & Isolation Forest Anomalies...", flush=True)
    scored_df, summary = compute_forest_encroachment_scores(raw_df)
    summary["provenance"] = meta
    scored_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ALL-THAILAND FOREST ENCROACHMENT DETECTION COMPLETE ===", flush=True)
    print(f"Monitored Forest Cells (>=25% Tree): {summary['monitored_forest_cells']:,} (~{summary['monitored_forest_area_km2']:,} km²)", flush=True)
    print(f"Critical Alerts (>=70)             : {summary['critical_alert_cells']:,} cells", flush=True)
    print(f"High Watch (50-69)                 : {summary['high_watch_cells']:,} cells", flush=True)
    print(f"Burned Forest Cells (2023-2025)    : {summary['burned_forest_cells_23_25']:,} cells", flush=True)
    print(f"Est. Disturbed Area (Crit+High)    : {summary['est_total_disturbed_ha_critical_high']:,.1f} ha (~{summary['est_total_disturbed_rai_critical_high']:,} rai)", flush=True)
    print(f"Est. Standing Carbon at Risk       : {summary['est_carbon_at_risk_tco2_critical_high']:,} tCO2e", flush=True)
    print("Top 5 Provinces by Critical+High Forest Alerts:", flush=True)
    for p in summary["top_15_provinces"][:5]:
        print(f"  - {p['province_th']} ({p['region_th']}): Critical={p['critical_cells']}, High={p['high_watch_cells']}, Burned={p['burned_forest_cells']}, EstRai={p['est_disturbed_rai']:,.0f}", flush=True)


if __name__ == "__main__":
    main()
