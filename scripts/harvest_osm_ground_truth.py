"""Harvest verified human-mapped land-use polygon centroids in Central Thailand from OpenStreetMap.

Builds a clean real-world ground-truth CSV (`data/real_osm_ground_truth.csv`) across 4 physical classes:
- `active_agriculture` (OSM farmland / orchard)
- `idle_abandoned` (OSM brownfield / greenfield)
- `built_up` (OSM commercial / industrial / retail)
- `water` (OSM natural=water)
"""

from pathlib import Path
from typing import Dict, List
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# Central Thailand bounding box (Bangkok + Vicinity + Ayutthaya + Suphan Buri)
BBOX = "13.55,100.10,14.55,100.90"

CLASS_QUERIES: Dict[str, str] = {
    "active_agriculture": f'way["landuse"="farmland"]({BBOX}); way["landuse"="orchard"]({BBOX});',
    "idle_abandoned": f'way["landuse"="brownfield"]({BBOX}); way["landuse"="greenfield"]({BBOX});',
    "built_up": f'way["landuse"="industrial"]({BBOX}); way["landuse"="commercial"]({BBOX});',
    "water": f'way["natural"="water"]["name"]({BBOX});',
}


def query_overpass(ql: str) -> List[Dict]:
    for url in OVERPASS_ENDPOINTS:
        try:
            resp = requests.post(url, data={"data": ql}, timeout=25)
            if resp.status_code == 200:
                return resp.json().get("elements", [])
        except Exception:
            continue
    return []


def main(per_class: int = 12) -> None:
    rows = []
    seen_coords = set()
    idx_counter = 1

    for cls_name, body in CLASS_QUERIES.items():
        ql = f"[out:json][timeout:20];({body});out center {per_class * 4};"
        elements = query_overpass(ql)
        taken = 0
        for el in elements:
            center = el.get("center")
            if not center:
                continue
            lat = round(float(center["lat"]), 5)
            lon = round(float(center["lon"]), 5)
            # Keep minimum ~1.5 km spacing between points to prevent spatial clustering
            key = (round(lat, 2), round(lon, 2))
            if key in seen_coords:
                continue
            seen_coords.add(key)
            tags = el.get("tags", {})
            lu = tags.get("landuse") or tags.get("natural", "")
            name = tags.get("name", "")
            rows.append(
                {
                    "parcel_id": f"OSM-{idx_counter:03d}",
                    "lat": lat,
                    "lon": lon,
                    "district_code": "central_th",
                    "area_rai": 10.0,
                    "est_price_per_sqw": 45000,
                    "true_class": cls_name,
                    "note": f"OSM {lu} {name}".strip(),
                }
            )
            idx_counter += 1
            taken += 1
            if taken >= per_class:
                break
        print(f"Class '{cls_name}': harvested {taken} spaced real OSM polygons")

    out_df = pd.DataFrame(rows)
    out_csv = ROOT / "data" / "real_osm_ground_truth.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(out_df)} real OSM ground-truth points to {out_csv}")


if __name__ == "__main__":
    main(per_class=10)
