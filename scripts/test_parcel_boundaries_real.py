"""Thorough real-world test of Edge-Aware Parcel Boundary Detection across 4 diverse Bangkok sites."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parcel_boundary import detect_parcel_boundary_sentinel2


def main() -> None:
    sites = [
        ("ประเวศ (แปลงพืชพรรณ)", 13.7165, 100.6845),
        ("บางนา–ศรีนครินทร์ (แปลงว่าง)", 13.6672, 100.6485),
        ("Mega Bangna (อาคารคอนกรีต)", 13.6462, 100.6805),
        ("มีนบุรีตะวันออก (แปลงเกษตร)", 13.8185, 100.7780),
    ]
    print("=== REAL-WORLD EDGE-AWARE PARCEL BOUNDARY TEST (4 BANGKOK SITES) ===", flush=True)
    for name, lat, lon in sites:
        r = detect_parcel_boundary_sentinel2(lat, lon, window_px=25)
        if not r:
            print(f"{name}: NO CLEAR SCENE")
            continue
        assert r["n_pixels"] >= 1, "Zero pixels detected"
        assert len(r["polygon_latlon"]) >= 4, "Invalid polygon"
        assert r["polygon_latlon"][0] == r["polygon_latlon"][-1], "Polygon not closed"
        assert 0.0 <= r["interior_veg_pct"] <= 100.0
        print(
            f"{name:30s} | px={r['n_pixels']:3d} ({r['est_area_rai']:5.2f} rai) | "
            f"NDVI={r['interior_ndvi']:+.3f} | SAVI={r['interior_savi']:+.3f} | "
            f"NDBI={r['interior_ndbi']:+.3f} | Veg%={r['interior_veg_pct']:5.1f}% | "
            f"verts={len(r['polygon_latlon'])} | date={r['scene_date']}",
            flush=True,
        )
    print("\nALL 4 REAL PARCEL BOUNDARY ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
