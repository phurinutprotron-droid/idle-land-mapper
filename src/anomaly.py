"""Agricultural Anomaly Detection (0-100 Score) based on 8 Sham-Agriculture Behavioral Indicators.

Legal Safeguard:
- Per Department of Local Administration (สถ.) guidance, agricultural use includes personal
  consumption, commercial sale, internal farm use, and fallow/resting periods.
- Therefore, a high Anomaly Score is strictly an inspection-prioritization indicator,
  NOT legal proof of tax evasion.
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd

from .config import SQW_PER_RAI
from .tax_gap import calc_agriculture_tax_thb, calc_idle_land_tax_thb

# Typical gross annual revenue per rai for low-effort banana/lime plots (THB/rai/year)
TYPICAL_BANANA_YIELD_THB_PER_RAI = 40_000.0

LEGAL_DISCLAIMER_TH = (
    "**ข้อจำกัดทางกฎหมาย:** ตามแนวทางกรมส่งเสริมการปกครองท้องถิ่น การทำเกษตรกรรมครอบคลุมทั้งการปลูกเพื่อบริโภคเอง "
    "จำหน่าย ใช้ภายในฟาร์ม รวมถึงช่วงพักการเพาะปลูก ดังนั้นการปลูกพืชในเมืองหรือบนที่ดินราคาสูง "
    "**ไม่ได้หมายความว่าผิดกฎหมายโดยอัตโนมัติ** — คะแนน **Agricultural Anomaly Score (0–100)** "
    "เป็นเพียงเครื่องมือจัดลำดับความสำคัญให้เจ้าหน้าที่ลงตรวจสอบภาคสนาม ไม่ใช่หลักฐานกล่าวหาเจ้าของที่ดิน"
)


def compute_parcel_anomaly_breakdown(row: pd.Series) -> Tuple[float, str, Dict[str, float]]:
    """Compute 0-100 Agricultural Anomaly Score and 8 sub-indicator scores (each 0-100)."""
    # 1. Sudden conversion from idle to agriculture (ประวัติภาพดาวเทียม)
    jump = float(row.get("recent_greenup_jump", 0.0))
    pre_jan = float(row.get("pre_jan_greenup_spike", 0.0))
    s1_sudden = float(np.clip((max(0.0, jump) * 350.0) + (max(0.0, pre_jan) * 300.0), 0.0, 100.0))

    # 2. High-value urban context (ราคาประเมินและบริบทเมืองรอบแปลง)
    urban = float(row.get("urban_surround_ratio", 0.0))
    price = float(row.get("est_price_per_sqw", 0.0))
    price_norm = np.clip(np.log1p(price) / np.log1p(200_000.0), 0.0, 1.0)
    s2_urban_val = float(np.clip((0.55 * urban + 0.45 * price_norm) * 100.0, 0.0, 100.0))

    # 3. Borderline density / under 75% (3/4) area rule + exposed soil
    cov = float(row.get("veg_coverage_pct", 75.0))
    soil_gap = float(row.get("soil_exposure_gap", 0.12))
    cov_pen = np.clip((75.0 - cov) / 45.0, 0.0, 1.0) if cov < 75.0 else 0.0
    gap_pen = np.clip((soil_gap - 0.12) / 0.15, 0.0, 1.0)
    s3_density = float(np.clip((0.60 * cov_pen + 0.40 * gap_pen) * 100.0, 0.0, 100.0))

    # 4. Lack of continuous care (ความต่อเนื่อง 3 ปีล่าสุด)
    cont = float(row.get("agri_continuity_ratio", 0.7))
    s4_continuity = float(np.clip((0.80 - cont) / 0.65 * 100.0, 0.0, 100.0))

    # 5. Absence of harvest / active agricultural cycles
    cycles = float(row.get("harvest_cycles_per_yr", 0.0))
    dw_ratio = float(row.get("dw_crops_vs_shrub_ratio", 1.0))
    cyc_pen = np.clip((1.0 - cycles) / 1.0, 0.0, 1.0)
    dw_pen = np.clip((0.85 - dw_ratio) / 0.70, 0.0, 1.0)
    s5_no_activity = float(np.clip((0.55 * cyc_pen + 0.45 * dw_pen) * 100.0, 0.0, 100.0))

    # 6. Lack of agricultural canopy / water-support structure (SAR + SAVI proxy)
    sar = float(row.get("sar_vh_vv_ratio_mean", -7.0))
    savi = float(row.get("savi_mean", 0.30))
    sar_pen = np.clip((-6.2 - sar) / 3.0, 0.0, 1.0)
    savi_pen = np.clip((0.36 - savi) / 0.22, 0.0, 1.0)
    s6_no_infra = float(np.clip((0.50 * sar_pen + 0.50 * savi_pen) * 100.0, 0.0, 100.0))

    # 7. Post-planting vegetation decay (ปลูกแล้วปล่อยเสื่อมโทรม)
    slope = float(row.get("ndvi_slope_5yr", 0.0))
    s7_decay = float(np.clip((-slope) / 0.045 * 100.0, 0.0, 100.0))

    # 8. Economic mismatch: tiny crop yield vs massive land value & high tax savings %
    area_rai = float(row.get("area_rai", 5.0))
    assessed_val = max(1.0, area_rai * SQW_PER_RAI * price)
    est_yield_val = area_rai * TYPICAL_BANANA_YIELD_THB_PER_RAI
    yield_to_land_pct = (est_yield_val / assessed_val) * 100.0
    # Lower yield-to-land ratio (< 0.5%) -> higher economic anomaly
    econ_pen = np.clip((0.60 - yield_to_land_pct) / 0.58, 0.0, 1.0)
    agri_tax = calc_agriculture_tax_thb(assessed_val, is_individual=False)
    idle_tax = calc_idle_land_tax_thb(assessed_val, consecutive_idle_years=int(row.get("est_idle_years", 4)))
    tax_saving_pct = ((idle_tax - agri_tax) / max(1.0, idle_tax)) * 100.0
    s8_economic = float(np.clip((0.65 * econ_pen + 0.35 * (tax_saving_pct / 100.0)) * 100.0, 0.0, 100.0))

    indicators = {
        "1. เปลี่ยนเป็นเกษตรกะทันหัน": round(s1_sudden, 1),
        "2. เมืองมูลค่าสูง": round(s2_urban_val, 1),
        "3. ความหนาแน่น/ไม่ครบ 75%": round(s3_density, 1),
        "4. ขาดความต่อเนื่อง": round(s4_continuity, 1),
        "5. ไม่พบรอบเก็บเกี่ยว": round(s5_no_activity, 1),
        "6. โครงสร้างพุ่ม/น้ำต่ำ": round(s6_no_infra, 1),
        "7. ปลูกแล้วปล่อยเสื่อมโทรม": round(s7_decay, 1),
        "8. ความคุ้มค่าต่ำเทียบมูลค่าที่ดิน": round(s8_economic, 1),
    }

    # Weighted composite Agricultural Anomaly Score (0-100)
    weights = [0.16, 0.12, 0.18, 0.14, 0.12, 0.08, 0.08, 0.12]
    raw_score = float(np.dot(list(indicators.values()), weights))

    # Calibrate slightly with ML predicted probability of sham/idle so genuine urban farms stay low
    p_sham = float(row.get("prob_tax_farming", 0.0))
    p_idle = float(row.get("prob_idle", 0.0))
    ml_signal = (p_sham * 1.0 + p_idle * 0.75) * 100.0
    score = round(float(np.clip(0.55 * raw_score + 0.45 * ml_signal, 0.0, 100.0)), 1)

    if score >= 70.0:
        band = "🔴 ความเสี่ยงสูง (70–100)"
    elif score >= 40.0:
        band = "🟡 ควรตรวจสอบ (40–69)"
    else:
        band = "🟢 ความเสี่ยงต่ำ (0–39)"

    return score, band, indicators


def annotate_anomaly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Attach Agricultural Anomaly Score (0-100), 3-tier band, and yield-to-land-value ratio."""
    out = df.copy()
    scores = []
    bands = []
    yield_ratios = []

    for _, row in out.iterrows():
        sc, bd, _ = compute_parcel_anomaly_breakdown(row)
        area_rai = float(row.get("area_rai", 5.0))
        assessed_val = max(1.0, area_rai * SQW_PER_RAI * float(row.get("est_price_per_sqw", 1.0)))
        yr = (area_rai * TYPICAL_BANANA_YIELD_THB_PER_RAI / assessed_val) * 100.0
        scores.append(sc)
        bands.append(bd)
        yield_ratios.append(round(yr, 3))

    out["anomaly_score"] = scores
    out["anomaly_band"] = bands
    out["yield_to_land_pct"] = yield_ratios
    return out
