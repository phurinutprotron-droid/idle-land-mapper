"""Verify real-world optical classification accuracy on known East Bangkok ground-truth sites.

Uses fixed, non-clamped Sentinel-2 L2A (NDVI, SAVI, NDBI) + SCL pixel cloud/water mask via STAC.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stac_live import fetch_live_sentinel2_point


# 8 well-known verifiable East Bangkok ground-truth coordinates
GROUND_TRUTH_SITES = [
    {"id": "GT-01", "name": "Mega Bangna (อาคาร/คอนกรีต)", "lat": 13.6462, "lon": 100.6805, "true": "built_up"},
    {"id": "GT-02", "name": "Seacon Square ศรีนครินทร์ (อาคาร)", "lat": 13.6941, "lon": 100.6479, "true": "built_up"},
    {"id": "GT-03", "name": "ตระพังแก้ว สวนหลวง ร.9 (แหล่งน้ำ)", "lat": 13.6885, "lon": 100.6638, "true": "water"},
    {"id": "GT-04", "name": "บึงหนองบอน (แหล่งน้ำ)", "lat": 13.6895, "lon": 100.6780, "true": "water"},
    {"id": "GT-05", "name": "สวนหลวง ร.9 โซนต้นไม้หนาแน่น", "lat": 13.6852, "lon": 100.6608, "true": "dense_veg"},
    {"id": "GT-06", "name": "แปลงพืชพรรณหนาแน่น ประเวศ", "lat": 13.7165, "lon": 100.6845, "true": "dense_veg"},
    {"id": "GT-07", "name": "แปลงเปิดโล่ง/หญ้าบาง บางนา-ศรีนครินทร์", "lat": 13.6672, "lon": 100.6485, "true": "open_or_sparse"},
    {"id": "GT-08", "name": "พื้นที่เกษตร/ทุ่งโล่ง มีนบุรีตะวันออก", "lat": 13.8185, "lon": 100.7780, "true": "open_or_sparse"},
]


def classify_real_site(df: pd.DataFrame) -> str:
    ndvi = float(df["ndvi"].mean())
    savi = float(df["savi"].mean())
    ndbi = float(df["ndbi"].mean())
    water_ratio = float((df["scl_mode"] == 6).mean()) if "scl_mode" in df.columns else 0.0

    if water_ratio >= 0.4 or (ndvi < 0.12 and ndbi < -0.02):
        return "water"
    if ndvi < 0.22 or (savi < 0.12 and ndbi > -0.05):
        return "built_up"
    if ndvi >= 0.48 and savi >= 0.28:
        return "dense_veg"
    return "open_or_sparse"


def main() -> None:
    rows = []
    for s in GROUND_TRUTH_SITES:
        df = fetch_live_sentinel2_point(
            lat=s["lat"],
            lon=s["lon"],
            start_date="2024-01-01",
            end_date="2026-12-09",
            max_cloud=25,
            max_scenes=6,
        )
        if df.empty:
            continue
        pred = classify_real_site(df)
        rows.append(
            {
                "id": s["id"],
                "name": s["name"],
                "n_clear": len(df),
                "ndvi": round(float(df["ndvi"].mean()), 3),
                "savi": round(float(df["savi"].mean()), 3),
                "ndbi": round(float(df["ndbi"].mean()), 3),
                "true": s["true"],
                "pred": pred,
                "correct": pred == s["true"],
            }
        )

    res = pd.DataFrame(rows)
    acc = accuracy_score(res["true"], res["pred"])
    mf1 = f1_score(res["true"], res["pred"], average="macro")
    print(res.to_string(index=False))
    print(f"\nReal Sentinel-2 Ground-Truth Accuracy: {acc:.1%} ({res['correct'].sum()}/{len(res)}) | Macro-F1: {mf1:.3f}")


if __name__ == "__main__":
    main()
