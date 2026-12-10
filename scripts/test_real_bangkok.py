"""Real-world field test on actual East Bangkok (Prawet, Bang Na, Min Buri) coordinates.

Uses radiometrically-calibrated, SCL cloud-masked Sentinel-2 L2A (2022–2026) via Element84 STAC.
"""

import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DISTRICTS
from src.stac_live import fetch_live_sentinel2_point
from src.tax_gap import calc_agriculture_tax_thb, calc_idle_land_tax_thb


REAL_TEST_SITES: List[Dict] = [
    {"site_id": "REAL-PRA-PARK", "district_code": "prawet", "ground_truth": "สวนหลวง ร.9 (ไม้ยืนต้น/สวน)", "lat": 13.6860, "lon": 100.6615, "est_area_rai": 10.0},
    {"site_id": "REAL-PRA-LOT", "district_code": "prawet", "ground_truth": "แปลงเปิดโล่ง/พืชพรรณ ประเวศ", "lat": 13.7165, "lon": 100.6845, "est_area_rai": 8.0},
    {"site_id": "REAL-BAN-LOT", "district_code": "bangna", "ground_truth": "แปลงว่างรอยต่อบางนา-ศรีนครินทร์", "lat": 13.6672, "lon": 100.6485, "est_area_rai": 5.0},
    {"site_id": "REAL-BAN-BLT", "district_code": "bangna", "ground_truth": "ย่านอาคาร/คอนกรีต บางนา-ตราด", "lat": 13.6682, "lon": 100.6350, "est_area_rai": 5.0},
    {"site_id": "REAL-MIN-AGR", "district_code": "minburi", "ground_truth": "พื้นที่เกษตรโซนมีนบุรีตะวันออก", "lat": 13.8185, "lon": 100.7780, "est_area_rai": 12.0},
]


def _fit_order1_harmonic(months: np.ndarray, values: np.ndarray) -> float:
    """1st-order annual harmonic amplitude (avoids overfitting on sparse clear-sky dates)."""
    t = months / 12.0
    w1 = 2.0 * np.pi * t
    X = np.column_stack([np.ones_like(t), np.cos(w1), np.sin(w1)])
    coef, _, _, _ = np.linalg.lstsq(X, values, rcond=None)
    return float(np.hypot(coef[1], coef[2]))


def assess_real_optical_signature(df: pd.DataFrame) -> Dict:
    """Classify real SCL-masked Sentinel-2 L2A time-series into interpretable Thai land classes."""
    m_idx = (df["date"] - df["date"].min()).dt.days / 30.44
    ndvi = df["ndvi"].to_numpy(dtype=float)
    savi = df["savi"].to_numpy(dtype=float)
    ndbi = df["ndbi"].to_numpy(dtype=float)
    water_ratio = float(np.mean(df["scl_mode"] == 6)) if "scl_mode" in df.columns else 0.0

    ndvi_mean = float(np.mean(ndvi))
    ndvi_std = float(np.std(ndvi))
    savi_mean = float(np.mean(savi))
    ndbi_mean = float(np.mean(ndbi))
    soil_gap = ndvi_mean - savi_mean
    amp1 = _fit_order1_harmonic(m_idx.to_numpy(), ndvi) if len(ndvi) >= 5 else 0.0

    mid = max(1, len(ndvi) // 2)
    recent_jump = float(np.mean(ndvi[mid:]) - np.mean(ndvi[:mid]))

    if water_ratio >= 0.4 or (ndvi_mean < 0.05 and ndbi_mean < 0.0):
        verdict = "water_body"
        verdict_th = "แหล่งน้ำ"
        risk = 0.0
    elif ndvi_mean < 0.24:
        verdict = "built_up_or_bare_cleared"
        verdict_th = "สิ่งปลูกสร้าง / ลานดินโล่ง"
        risk = 35.0 if ndbi_mean > 0.0 else 72.0
    elif ndvi_mean >= 0.52 and savi_mean >= 0.35 and ndvi_std < 0.14 and recent_jump < 0.10:
        verdict = "dense_perennial_or_park"
        verdict_th = "ไม้ยืนต้นหนาแน่น / สวนจริง"
        risk = 12.0
    elif ndvi_mean >= 0.35 and (amp1 >= 0.14 or ndvi_std >= 0.15):
        verdict = "active_agriculture"
        verdict_th = "เกษตรกรรมจริง (มีรอบฤดูกาล)"
        risk = 18.0
    elif (recent_jump >= 0.08 and soil_gap >= 0.15) or (0.30 <= ndvi_mean <= 0.65 and soil_gap >= 0.22):
        verdict = "suspected_tax_farming"
        verdict_th = "เสี่ยงทำเกษตรบังหน้า (ควรลงตรวจ)"
        risk = 88.0
    else:
        verdict = "idle_abandoned"
        verdict_th = "ที่ดินรกร้าง / พืชปกคลุมบาง"
        risk = 78.0

    return {
        "n_clear": len(df),
        "ndvi_mean": round(ndvi_mean, 3),
        "ndvi_std": round(ndvi_std, 3),
        "savi_mean": round(savi_mean, 3),
        "soil_gap": round(soil_gap, 3),
        "ndbi_mean": round(ndbi_mean, 3),
        "amp1": round(amp1, 3),
        "recent_jump": round(recent_jump, 3),
        "verdict": verdict,
        "verdict_th": verdict_th,
        "risk_score": risk,
    }


def main() -> None:
    print(f"=== Testing {len(REAL_TEST_SITES)} REAL East Bangkok Locations (Calibrated + SCL-Masked Sentinel-2, 2022–2026) ===")
    rows = []
    for s in REAL_TEST_SITES:
        df = fetch_live_sentinel2_point(
            lat=s["lat"],
            lon=s["lon"],
            start_date="2022-01-01",
            end_date="2026-12-09",
            max_cloud=25,
            max_scenes=10,
        )
        if df.empty or len(df) < 3:
            print(f"  {s['site_id']}: insufficient clear scenes ({len(df)})")
            continue

        m = assess_real_optical_signature(df)
        d_cfg = DISTRICTS[s["district_code"]]
        mid_price = int(sum(d_cfg.price_sqw_range) / 2)
        val = s["est_area_rai"] * 400 * mid_price
        gap = max(0.0, calc_idle_land_tax_thb(val, 4) - calc_agriculture_tax_thb(val, True)) if m["verdict"] in ("suspected_tax_farming", "idle_abandoned") else 0.0

        rows.append(
            {
                "site_id": s["site_id"],
                "ground_truth": s["ground_truth"],
                "lat": s["lat"],
                "lon": s["lon"],
                **m,
                "est_tax_gap_thb": round(gap, 0),
            }
        )

    out_df = pd.DataFrame(rows)
    out_csv = ROOT / "data" / "real_bangkok_test_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    cols = ["site_id", "n_clear", "ndvi_mean", "savi_mean", "soil_gap", "ndbi_mean", "amp1", "recent_jump", "verdict", "risk_score"]
    print(out_df[cols].to_string(index=False))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
