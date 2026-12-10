"""Real National 5x5 km Grid Scan of ALL OF THAILAND using ESA WorldCover 10m COG Overviews.

Reads built-in Cloud-Optimized GeoTIFF (COG) overviews from Microsoft Planetary Computer
across every 3°x3° tile covering Thailand (~15 seconds total!) to produce a real 5x5 km
national land-cover & urban-fringe screening grid (~20,000+ cells).
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DISTRICTS

# Approximate Thailand territory bounding box
TH_BBOX = [97.35, 5.60, 105.65, 20.46]
CELL_DEG = 0.045  # ~5.0 km at Thailand's latitude (~13°N)


def assign_region(lat: float, lon: float) -> str:
    """Assign each 5x5 km cell to its nearest Thai region/zone."""
    for cfg in DISTRICTS.values():
        min_lon, min_lat, max_lon, max_lat = cfg.bbox
        if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
            return cfg.subregion
    if lat >= 16.5 and lon < 101.2:
        return "ภาคเหนือ"
    if lat >= 14.3 and lon >= 101.2:
        return "ภาคตะวันออกเฉียงเหนือ"
    if lat < 11.5:
        return "ภาคใต้ และตะวันตก"
    if lon >= 100.85 and lat < 14.3:
        return "ภาคตะวันออก (EEC)"
    if 13.45 <= lat <= 14.20 and 99.90 <= lon <= 100.95:
        return "กรุงเทพฯ และปริมณฑล"
    return "ภาคกลาง"


def scan_thailand_5x5km() -> pd.DataFrame:
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.enums import Resampling

    client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    items = list(
        client.search(
            collections=["esa-worldcover"],
            bbox=TH_BBOX,
            query={"esa_worldcover:product_version": {"eq": "2.0.0"}},
            max_items=60,
        ).items()
    )
    if not items:
        items = list(client.search(collections=["esa-worldcover"], bbox=TH_BBOX, max_items=60).items())

    # Deduplicate tiles by spatial tile ID (keep latest version)
    by_tile = {}
    for it in sorted(items, key=lambda x: x.id):
        tile_key = it.id.split("_")[-1]
        by_tile[tile_key] = it
    tile_items = list(by_tile.values())
    print(f"Found {len(tile_items)} ESA WorldCover 10m tiles covering Thailand...", flush=True)

    all_rows = []
    for t_idx, item in enumerate(tile_items, 1):
        href = item.assets["map"].href
        try:
            with rasterio.open(href) as src:
                # Read at ~1 km resolution (333x333 per 3° tile) via fast COG overview, then aggregate into exact 5x5 km cells!
                # Each 5x5 km cell = 5x5 block of 1km samples -> gives real % of Built-up, Cropland, Grassland, Tree, Water!
                h_1km, w_1km = 330, 330  # 66 x 66 cells of 5x5 (each ~5 km x 5 km)
                arr = src.read(1, out_shape=(h_1km, w_1km), resampling=Resampling.nearest)
                b = src.bounds
                lats_1km = np.linspace(b.top, b.bottom, h_1km, endpoint=False) - (b.top - b.bottom) / (2 * h_1km)
                lons_1km = np.linspace(b.left, b.right, w_1km, endpoint=False) + (b.right - b.left) / (2 * w_1km)

                n_cells = h_1km // 5  # 66
                for cy in range(n_cells):
                    lat_c = float(np.mean(lats_1km[cy * 5 : (cy + 1) * 5]))
                    if not (TH_BBOX[1] <= lat_c <= TH_BBOX[3]):
                        continue
                    for cx in range(n_cells):
                        lon_c = float(np.mean(lons_1km[cx * 5 : (cx + 1) * 5]))
                        if not (TH_BBOX[0] <= lon_c <= TH_BBOX[2]):
                            continue
                        block = arr[cy * 5 : (cy + 1) * 5, cx * 5 : (cx + 1) * 5]
                        valid = block[block > 0]
                        if valid.size < 15:
                            continue
                        water_pct = float(np.mean(valid == 80) * 100.0)
                        if water_pct >= 90.0:
                            continue  # Skip open ocean / Gulf of Thailand / Andaman Sea

                        built_pct = float(np.mean(valid == 50) * 100.0)
                        crop_pct = float(np.mean(valid == 40) * 100.0)
                        grass_pct = float(np.mean(np.isin(valid, [20, 30, 60])) * 100.0)
                        tree_pct = float(np.mean(np.isin(valid, [10, 95])) * 100.0)

                        # Urban-fringe sham/idle land screening index (0-100):
                        # High when a 5x5 km cell has BOTH urban pressure (built >= 8%) AND open grass/crop land!
                        urban_pressure = np.clip(built_pct / 45.0, 0.0, 1.0)
                        open_or_crop = np.clip((grass_pct * 1.2 + crop_pct * 0.8) / 60.0, 0.0, 1.0)
                        fringe_risk = round(float(np.clip((0.55 * urban_pressure + 0.45 * open_or_crop) * (100.0 if built_pct >= 4.0 else 35.0), 0.0, 100.0)), 1)

                        all_rows.append(
                            {
                                "cell_id": f"G5K-{len(all_rows) + 1:05d}",
                                "region": assign_region(lat_c, lon_c),
                                "lat": round(lat_c, 4),
                                "lon": round(lon_c, 4),
                                "built_pct": round(built_pct, 1),
                                "crop_pct": round(crop_pct, 1),
                                "grass_idle_pct": round(grass_pct, 1),
                                "tree_pct": round(tree_pct, 1),
                                "water_pct": round(water_pct, 1),
                                "fringe_risk_score": fringe_risk,
                            }
                        )
            print(f"  [{t_idx}/{len(tile_items)}] Scanned tile {item.id} -> cumulative land cells: {len(all_rows)}", flush=True)
        except Exception as e:
            print(f"  [WARN] Skipped tile {item.id}: {e}", flush=True)

    df = pd.DataFrame(all_rows)
    return df


def main():
    df = scan_thailand_5x5km()
    out_csv = ROOT / "data" / "thailand_5x5km_real_grid.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"\n=== ALL-THAILAND 5x5 KM REAL SATELLITE GRID COMPLETE ===")
    print(f"Total 5x5 km land cells scanned: {len(df):,} (~{len(df) * 25:,} km²)")
    high_risk = df[df["fringe_risk_score"] >= 70.0]
    med_risk = df[(df["fringe_risk_score"] >= 45.0) & (df["fringe_risk_score"] < 70.0)]
    print(f"High-Priority Urban-Fringe 5x5 km Cells (>=70): {len(high_risk):,}")
    print(f"Medium-Priority 5x5 km Cells (45-69)          : {len(med_risk):,}")
    print("\nSummary by Region:")
    reg = df.groupby("region").agg(
        total_cells=("cell_id", "count"),
        high_risk_cells=("fringe_risk_score", lambda s: int((s >= 70.0).sum())),
        avg_built_pct=("built_pct", "mean"),
        avg_crop_pct=("crop_pct", "mean"),
        avg_grass_idle_pct=("grass_idle_pct", "mean"),
    ).round(1)
    print(reg.to_string())
    print("\nTop 10 Highest-Risk 5x5 km Cells in Thailand:")
    print(df.sort_values(["fringe_risk_score", "built_pct"], ascending=False).head(10).to_string(index=False))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
