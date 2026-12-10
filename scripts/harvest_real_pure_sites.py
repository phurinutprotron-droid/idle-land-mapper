"""Harvest 36 pure, spatially-separated real Thailand coordinates from ESA WorldCover 10m.

Only picks points where a 5x5 pixel patch (~50m x 50m) is 100% pure of a single class,
guaranteeing clean interior real-world targets (no road/edge mixing).
Note: When benchmarking ML models against these labels, ESA WorldCover features are EXCLUDED
from model inputs to prevent any data leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TARGET_CLASSES = {
    40: "active_agriculture",   # Cropland
    30: "idle_abandoned",       # Grassland / unmanaged open land
    50: "built_up",             # Built-up / Urban concrete
    80: "water",                # Permanent water bodies
}


def main(per_class: int = 9, seed: int = 42) -> None:
    import planetary_computer as pc
    from pystac_client import Client
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window

    client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    # Central Thailand tile covering Bangkok, Nonthaburi, Pathum Thani, Ayutthaya, Suphan Buri
    lat0, lon0 = 13.85, 100.55
    items = sorted(
        list(
            client.search(
                collections=["esa-worldcover"],
                bbox=[lon0 - 0.1, lat0 - 0.1, lon0 + 0.1, lat0 + 0.1],
                max_items=2,
            ).items()
        ),
        key=lambda it: it.id,
        reverse=True,
    )
    assert items, "No ESA WorldCover tile found"
    href = items[0].assets["map"].href
    print(f"Sampling pure 50m x 50m interior sites from {items[0].id}...")

    rng = np.random.default_rng(seed)
    rows = []
    idx = 1

    with rasterio.open(href) as src:
        # Read a 6000x6000 window (~60km x 60km covering Bangkok -> Pathum Thani -> Ayutthaya) at stride 20 (200m)
        xs, ys = transform("EPSG:4326", src.crs, [100.25, 100.85], [13.60, 14.20])
        r_top, c_left = src.index(min(xs), max(ys))
        r_bot, c_right = src.index(max(xs), min(ys))
        r_top, r_bot = max(5, r_top), min(src.height - 6, r_bot)
        c_left, c_right = max(5, c_left), min(src.width - 6, c_right)

        for code, cls_name in TARGET_CLASSES.items():
            found = []
            # Randomly probe candidate interior locations until we get `per_class` spaced >= 2km apart
            for _ in range(1500):
                r = int(rng.integers(r_top, r_bot))
                c = int(rng.integers(c_left, c_right))
                arr = src.read(1, window=Window(c - 2, r - 2, 5, 5))
                if arr.shape != (5, 5) or not np.all(arr == code):
                    continue
                x_u, y_u = src.transform * (c + 0.5, r + 0.5)
                lon_p, lat_p = transform(src.crs, "EPSG:4326", [x_u], [y_u])
                lat_f, lon_f = float(lat_p[0]), float(lon_p[0])
                # Enforce >= ~2.2 km spacing between points of same class
                if any(abs(lat_f - fl) < 0.02 and abs(lon_f - flo) < 0.02 for fl, flo in found):
                    continue
                found.append((lat_f, lon_f))
                rows.append(
                    {
                        "parcel_id": f"PURE-{idx:03d}",
                        "lat": round(lat_f, 5),
                        "lon": round(lon_f, 5),
                        "district_code": "central_th",
                        "area_rai": 10.0,
                        "est_price_per_sqw": 45000,
                        "true_class": cls_name,
                        "note": f"ESA WorldCover 5x5 pure code={code}",
                    }
                )
                idx += 1
                if len(found) >= per_class:
                    break
            print(f"  Class '{cls_name}' (code {code}): found {len(found)} pure interior sites")

    out_df = pd.DataFrame(rows)
    out_csv = ROOT / "data" / "real_pure_36_sites.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {len(out_df)} pure real Central Thailand sites to {out_csv}")


if __name__ == "__main__":
    main(per_class=9)
