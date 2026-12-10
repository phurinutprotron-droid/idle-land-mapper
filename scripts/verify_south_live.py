"""Live end-to-end verification on real Southern Thailand Water vs. Agriculture coordinates."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.multi_satellite import (
    fetch_copernicus_dem_point,
    fetch_landsat_thermal_point,
    fetch_sentinel1_sar_point,
    predict_live_real_pure36,
)
from src.stac_live import (
    estimate_live_class_probabilities,
    fetch_live_sentinel2_point,
    scan_live_sentinel2_subgrid,
)

TEST_POINTS = [
    ("ทะเลสาบสงขลา (แหล่งน้ำภาคใต้)", 7.32496, 100.52837, "water"),
    ("แปลงเกษตร สงขลา–หาดใหญ่ (เกษตรภาคใต้)", 7.27371, 100.32471, "active_agriculture"),
    ("ลุ่มน้ำปากพนัง นครศรีธรรมราช (แหล่งน้ำชายฝั่ง)", 8.35200, 100.21500, "water"),
]

for label, lat, lon, expected in TEST_POINTS:
    s2 = fetch_live_sentinel2_point(lat, lon, max_cloud=35, max_scenes=6)
    grid, _ = scan_live_sentinel2_subgrid(lat, lon, grid_size=5, step_px=3, max_cloud=30)
    s1 = fetch_sentinel1_sar_point(lat, lon, max_scenes=3)
    l8 = fetch_landsat_thermal_point(lat, lon, max_cloud=35, max_scenes=3)
    dem = fetch_copernicus_dem_point(lat, lon)

    heur, _ = estimate_live_class_probabilities(s2, grid_df=grid)
    ml = predict_live_real_pure36(s2, grid, s1, l8, dem)
    top_heur = max(heur, key=heur.get)
    top_ml = max(ml, key=ml.get) if ml else "N/A"
    print(f"\n[{label}] ({lat}, {lon}) | Expected: {expected}")
    print(f"  Signals  : NDVI={s2['ndvi'].mean():+.3f} | NDWI={s2['ndwi'].mean():+.3f} | MNDWI={s2['mndwi'].mean():+.3f} | SCL_water={(s2['scl_mode']==6).mean():.2f} | SAR_VV={s1['vv_db'].mean() if not s1.empty else float('nan'):.1f}dB")
    print(f"  Heuristic: top={top_heur} ({heur[top_heur]}%) | water={heur['water']}% vs agri={heur['active_agriculture']}%")
    print(f"  Real ML  : top={top_ml} ({ml[top_ml]}%) | {ml}")
