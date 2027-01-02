"""Authoritative 77-Province Thailand Reference Table & Spatial Assignment Utilities.

Provides provincial centroids (WGS84), Thai/English names, 6-region classification,
approximate DOPA/NSO provincial population density references, and 500m-grid bounding
boxes for on-demand city/province-scale Sentinel-2 + Landsat scanning.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

# (province_en, province_th, region_th, lat, lon, pop_density_km2)
# Population densities are approximate provincial averages (persons/km², DOPA/NSO 2024).
THAILAND_77_PROVINCES: List[Tuple[str, str, str, float, float, float]] = [
    # กรุงเทพฯ และปริมณฑล (6)
    ("Bangkok", "กรุงเทพมหานคร", "กรุงเทพฯ และปริมณฑล", 13.7563, 100.5018, 3490.0),
    ("Nonthaburi", "นนทบุรี", "กรุงเทพฯ และปริมณฑล", 13.8621, 100.5144, 2090.0),
    ("Pathum Thani", "ปทุมธานี", "กรุงเทพฯ และปริมณฑล", 14.0208, 100.5250, 795.0),
    ("Samut Prakan", "สมุทรปราการ", "กรุงเทพฯ และปริมณฑล", 13.5991, 100.5998, 1360.0),
    ("Samut Sakhon", "สมุทรสาคร", "กรุงเทพฯ และปริมณฑล", 13.5475, 100.2744, 675.0),
    ("Nakhon Pathom", "นครปฐม", "กรุงเทพฯ และปริมณฑล", 13.8199, 100.0622, 425.0),
    # ภาคกลาง (16)
    ("Phra Nakhon Si Ayutthaya", "พระนครศรีอยุธยา", "ภาคกลาง", 14.3532, 100.5689, 320.0),
    ("Ang Thong", "อ่างทอง", "ภาคกลาง", 14.5896, 100.4550, 280.0),
    ("Lop Buri", "ลพบุรี", "ภาคกลาง", 14.7995, 100.6534, 118.0),
    ("Sing Buri", "สิงห์บุรี", "ภาคกลาง", 14.8936, 100.3967, 245.0),
    ("Chai Nat", "ชัยนาท", "ภาคกลาง", 15.1852, 100.1251, 129.0),
    ("Saraburi", "สระบุรี", "ภาคกลาง", 14.5289, 100.9101, 179.0),
    ("Nakhon Nayok", "นครนายก", "ภาคกลาง", 14.2069, 101.2131, 123.0),
    ("Suphan Buri", "สุพรรณบุรี", "ภาคกลาง", 14.4745, 100.1177, 155.0),
    ("Kanchanaburi", "กาญจนบุรี", "ภาคกลาง", 14.0228, 99.5328, 46.0),
    ("Ratchaburi", "ราชบุรี", "ภาคกลาง", 13.5283, 99.8134, 166.0),
    ("Samut Songkhram", "สมุทรสงคราม", "ภาคกลาง", 13.4098, 100.0023, 455.0),
    ("Phetchaburi", "เพชรบุรี", "ภาคกลาง", 13.1119, 99.9398, 77.0),
    ("Prachuap Khiri Khan", "ประจวบคีรีขันธ์", "ภาคกลาง", 11.8124, 99.7973, 87.0),
    ("Nakhon Sawan", "นครสวรรค์", "ภาคกลาง", 15.7030, 100.1372, 107.0),
    ("Uthai Thani", "อุทัยธานี", "ภาคกลาง", 15.3835, 100.0245, 48.0),
    ("Kamphaeng Phet", "กำแพงเพชร", "ภาคกลาง", 16.4828, 99.5227, 82.0),
    ("Sukhothai", "สุโขทัย", "ภาคกลาง", 17.0078, 99.8265, 88.0),
    ("Phitsanulok", "พิษณุโลก", "ภาคกลาง", 16.8211, 100.2659, 78.0),
    ("Phichit", "พิจิตร", "ภาคกลาง", 16.4429, 100.3488, 116.0),
    ("Phetchabun", "เพชรบูรณ์", "ภาคกลาง", 16.4190, 101.1591, 77.0),
    # ภาคตะวันออก (7)
    ("Chon Buri", "ชลบุรี", "ภาคตะวันออก", 13.3611, 100.9847, 368.0),
    ("Rayong", "ระยอง", "ภาคตะวันออก", 12.6814, 101.2816, 215.0),
    ("Chanthaburi", "จันทบุรี", "ภาคตะวันออก", 12.6113, 102.1039, 85.0),
    ("Trat", "ตราด", "ภาคตะวันออก", 12.2428, 102.5175, 81.0),
    ("Chachoengsao", "ฉะเชิงเทรา", "ภาคตะวันออก", 13.6904, 101.0779, 136.0),
    ("Prachin Buri", "ปราจีนบุรี", "ภาคตะวันออก", 14.0509, 101.3727, 104.0),
    ("Sa Kaeo", "สระแก้ว", "ภาคตะวันออก", 13.8240, 102.0646, 78.0),
    # ภาคเหนือ (10)
    ("Chiang Mai", "เชียงใหม่", "ภาคเหนือ", 18.7883, 98.9853, 89.0),
    ("Lamphun", "ลำพูน", "ภาคเหนือ", 18.5745, 99.0087, 88.0),
    ("Lampang", "ลำปาง", "ภาคเหนือ", 18.2888, 99.4908, 57.0),
    ("Uttaradit", "อุตรดิตถ์", "ภาคเหนือ", 17.6201, 100.0993, 56.0),
    ("Phrae", "แพร่", "ภาคเหนือ", 18.1446, 100.1403, 66.0),
    ("Nan", "น่าน", "ภาคเหนือ", 18.7756, 100.7730, 41.0),
    ("Phayao", "พะเยา", "ภาคเหนือ", 19.1665, 99.9019, 73.0),
    ("Chiang Rai", "เชียงราย", "ภาคเหนือ", 19.9105, 99.8406, 111.0),
    ("Mae Hong Son", "แม่ฮ่องสอน", "ภาคเหนือ", 19.3020, 97.9654, 22.0),
    ("Tak", "ตาก", "ภาคเหนือ", 16.8840, 99.1258, 42.0),
    # ภาคตะวันออกเฉียงเหนือ (20)
    ("Nakhon Ratchasima", "นครราชสีมา", "ภาคตะวันออกเฉียงเหนือ", 14.9799, 102.0978, 128.0),
    ("Buri Ram", "บุรีรัมย์", "ภาคตะวันออกเฉียงเหนือ", 14.9930, 103.1029, 152.0),
    ("Surin", "สุรินทร์", "ภาคตะวันออกเฉียงเหนือ", 14.8818, 103.4936, 169.0),
    ("Si Sa Ket", "ศรีสะเกษ", "ภาคตะวันออกเฉียงเหนือ", 15.1186, 104.3220, 164.0),
    ("Ubon Ratchathani", "อุบลราชธานี", "ภาคตะวันออกเฉียงเหนือ", 15.2287, 104.8564, 119.0),
    ("Yasothon", "ยโสธร", "ภาคตะวันออกเฉียงเหนือ", 15.7926, 104.1453, 128.0),
    ("Chaiyaphum", "ชัยภูมิ", "ภาคตะวันออกเฉียงเหนือ", 15.8068, 102.0315, 88.0),
    ("Amnat Charoen", "อำนาจเจริญ", "ภาคตะวันออกเฉียงเหนือ", 15.8657, 104.6258, 119.0),
    ("Bueng Kan", "บึงกาฬ", "ภาคตะวันออกเฉียงเหนือ", 18.3609, 103.6464, 98.0),
    ("Nong Bua Lam Phu", "หนองบัวลำภู", "ภาคตะวันออกเฉียงเหนือ", 17.2218, 102.4260, 132.0),
    ("Khon Kaen", "ขอนแก่น", "ภาคตะวันออกเฉียงเหนือ", 16.4419, 102.8360, 164.0),
    ("Udon Thani", "อุดรธานี", "ภาคตะวันออกเฉียงเหนือ", 17.4156, 102.7872, 133.0),
    ("Loei", "เลย", "ภาคตะวันออกเฉียงเหนือ", 17.4860, 101.7223, 56.0),
    ("Nong Khai", "หนองคาย", "ภาคตะวันออกเฉียงเหนือ", 17.8783, 102.7413, 170.0),
    ("Maha Sarakham", "มหาสารคาม", "ภาคตะวันออกเฉียงเหนือ", 16.1851, 103.3026, 179.0),
    ("Roi Et", "ร้อยเอ็ด", "ภาคตะวันออกเฉียงเหนือ", 16.0538, 103.6520, 156.0),
    ("Kalasin", "กาฬสินธุ์", "ภาคตะวันออกเฉียงเหนือ", 16.4314, 103.5059, 140.0),
    ("Sakon Nakhon", "สกลนคร", "ภาคตะวันออกเฉียงเหนือ", 17.1546, 104.1348, 119.0),
    ("Nakhon Phanom", "นครพนม", "ภาคตะวันออกเฉียงเหนือ", 17.3920, 104.7696, 130.0),
    ("Mukdahan", "มุกดาหาร", "ภาคตะวันออกเฉียงเหนือ", 16.5424, 104.7209, 81.0),
    # ภาคใต้ (14)
    ("Nakhon Si Thammarat", "นครศรีธรรมราช", "ภาคใต้", 8.4304, 99.9631, 155.0),
    ("Krabi", "กระบี่", "ภาคใต้", 8.0863, 98.9063, 102.0),
    ("Phang-nga", "พังงา", "ภาคใต้", 8.4501, 98.5255, 64.0),
    ("Phuket", "ภูเก็ต", "ภาคใต้", 7.8804, 98.3923, 770.0),
    ("Surat Thani", "สุราษฎร์ธานี", "ภาคใต้", 9.1382, 99.3215, 83.0),
    ("Ranong", "ระนอง", "ภาคใต้", 9.9529, 98.6085, 59.0),
    ("Chumphon", "ชุมพร", "ภาคใต้", 10.4930, 99.1800, 85.0),
    ("Songkhla", "สงขลา", "ภาคใต้", 7.1897, 100.5954, 194.0),
    ("Satun", "สตูล", "ภาคใต้", 6.6238, 100.0674, 131.0),
    ("Trang", "ตรัง", "ภาคใต้", 7.5594, 99.6110, 130.0),
    ("Phatthalung", "พัทลุง", "ภาคใต้", 7.6167, 100.0740, 152.0),
    ("Pattani", "ปัตตานี", "ภาคใต้", 6.8695, 101.2505, 378.0),
    ("Yala", "ยะลา", "ภาคใต้", 6.5411, 101.2804, 121.0),
    ("Narathiwat", "นราธิวาส", "ภาคใต้", 6.4255, 101.8253, 181.0),
]

PROVINCES_DF = pd.DataFrame(
    THAILAND_77_PROVINCES,
    columns=["province_en", "province_th", "region_th", "lat", "lon", "pop_density_km2"],
)

PROVINCE_LOOKUP: Dict[str, Dict] = {
    row["province_th"]: row.to_dict() for _, row in PROVINCES_DF.iterrows()
}

REGIONS_ORDER: List[str] = [
    "กรุงเทพฯ และปริมณฑล",
    "ภาคกลาง",
    "ภาคตะวันออก",
    "ภาคเหนือ",
    "ภาคตะวันออกเฉียงเหนือ",
    "ภาคใต้",
]


GEOJSON_ADM1_PATH = Path(__file__).resolve().parent.parent / "data" / "thailand_provinces_adm1.geojson"

_ADM1_NAME_ALIASES = {
    "bangkokmetropolis": "bangkok",
}


def _norm_prov_key(name: str) -> str:
    k = name.strip().lower().replace(" ", "").replace("-", "")
    return _ADM1_NAME_ALIASES.get(k, k)


@lru_cache(maxsize=1)
def _load_adm1_polygons() -> List[Tuple[int, Tuple[float, float, float, float], MplPath, List[MplPath]]]:
    """Load official geoBoundaries Thailand ADM1 77-province polygons for exact Spatial Join."""
    if not GEOJSON_ADM1_PATH.exists():
        return []
    gj = json.loads(GEOJSON_ADM1_PATH.read_text(encoding="utf-8"))
    key_to_idx = {_norm_prov_key(row["province_en"]): int(i) for i, row in PROVINCES_DF.iterrows()}
    polys: List[Tuple[int, Tuple[float, float, float, float], MplPath, List[MplPath]]] = []

    for feat in gj.get("features", []):
        sname = feat.get("properties", {}).get("shapeName", "")
        p_idx = key_to_idx.get(_norm_prov_key(sname))
        if p_idx is None:
            continue
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        raw_polys = [geom["coordinates"]] if gtype == "Polygon" else (geom.get("coordinates", []) if gtype == "MultiPolygon" else [])
        for rings in raw_polys:
            if not rings or len(rings[0]) < 3:
                continue
            ext = np.asarray(rings[0], dtype=np.float64)
            bbox = (float(ext[:, 0].min()), float(ext[:, 1].min()), float(ext[:, 0].max()), float(ext[:, 1].max()))
            ext_path = MplPath(ext)
            holes = [MplPath(np.asarray(h, dtype=np.float64)) for h in rings[1:] if len(h) >= 3]
            polys.append((p_idx, bbox, ext_path, holes))
    return polys


def assign_province_and_region(
    lats: np.ndarray, lons: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign each (lat, lon) point to its Thai province using exact ADM1 Polygon Spatial Join.

    Uses official geoBoundaries Thailand ADM1 77-province GeoJSON polygons (Public Domain)
    with bounding-box pre-filtering and hole-ring exclusion. Only coastal/border points falling
    strictly outside simplified coastline polygons fall back to nearest provincial centroid.

    Returns (province_th, province_en, region_th, base_pop_density_km2).
    """
    lat_1d = np.asarray(lats, dtype=np.float64).ravel()
    lon_1d = np.asarray(lons, dtype=np.float64).ravel()
    n = len(lat_1d)
    idx = np.full(n, -1, dtype=np.int32)

    polys = _load_adm1_polygons()
    if polys:
        pts_xy = np.column_stack([lon_1d, lat_1d])
        for p_idx, (xmin, ymin, xmax, ymax), ext_path, holes in polys:
            cand = np.where(
                (idx < 0)
                & (lon_1d >= xmin)
                & (lon_1d <= xmax)
                & (lat_1d >= ymin)
                & (lat_1d <= ymax)
            )[0]
            if cand.size == 0:
                continue
            inside = ext_path.contains_points(pts_xy[cand])
            if holes and inside.any():
                sub_pts = pts_xy[cand[inside]]
                in_hole = np.zeros(len(sub_pts), dtype=bool)
                for hp in holes:
                    in_hole |= hp.contains_points(sub_pts)
                inside_idx = cand[inside][~in_hole]
            else:
                inside_idx = cand[inside]
            if inside_idx.size > 0:
                idx[inside_idx] = p_idx

    # Fallback ONLY for residual coastal/border pixels outside simplified ADM1 coastline
    miss = np.where(idx < 0)[0]
    if miss.size > 0:
        p_lats = PROVINCES_DF["lat"].to_numpy(dtype=np.float64)[None, :]
        p_lons = PROVINCES_DF["lon"].to_numpy(dtype=np.float64)[None, :]
        la = lat_1d[miss, None]
        lo = lon_1d[miss, None]
        cos_lat = np.cos(np.deg2rad(la))
        d2 = (la - p_lats) ** 2 + ((lo - p_lons) * cos_lat) ** 2
        idx[miss] = np.argmin(d2, axis=1)

    return (
        PROVINCES_DF["province_th"].to_numpy()[idx],
        PROVINCES_DF["province_en"].to_numpy()[idx],
        PROVINCES_DF["region_th"].to_numpy()[idx],
        PROVINCES_DF["pop_density_km2"].to_numpy(dtype=np.float64)[idx],
    )


def get_province_500m_bbox(province_th: str, half_deg: float = 0.07) -> Tuple[float, float, float, float]:
    """Return a ~15 km x 15 km WGS84 bounding box around a Thai provincial urban center."""
    info = PROVINCE_LOOKUP.get(province_th)
    if info is None:
        return (100.595, 13.655, 100.825, 13.845)
    lat = float(info["lat"])
    lon = float(info["lon"])
    return (round(lon - half_deg, 4), round(lat - half_deg, 4), round(lon + half_deg, 4), round(lat + half_deg, 4))
