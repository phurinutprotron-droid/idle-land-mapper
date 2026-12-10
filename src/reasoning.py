"""Explainable AI Reasoning Engine: generates Thai legal + remote-sensing justifications per parcel."""

from typing import List
import pandas as pd


def explain_parcel_decision(row: pd.Series) -> List[str]:
    """Produce structured, human-readable Thai reasoning bullets explaining WHY a parcel got its verdict."""
    reasons: List[str] = []
    cls = str(row.get("predicted_class", ""))
    cov = float(row.get("veg_coverage_pct", 0.0))
    cont = float(row.get("agri_continuity_ratio", 0.0)) * 100.0
    soil_gap = float(row.get("soil_exposure_gap", 0.0))
    jump = float(row.get("recent_greenup_jump", 0.0))
    pre_jan = float(row.get("pre_jan_greenup_spike", 0.0))
    cycles = float(row.get("harvest_cycles_per_yr", 0.0))
    urban = float(row.get("urban_surround_ratio", 0.0)) * 100.0
    price = float(row.get("est_price_per_sqw", 0.0))
    dw_ratio = float(row.get("dw_crops_vs_shrub_ratio", 0.0))
    ndvi_slope = float(row.get("ndvi_slope_5yr", 0.0))

    # 1. Spatial vegetation coverage indicator (screening heuristic, NOT a legal parcel boundary verdict)
    if cov < 75.0:
        reasons.append(
            f"⚠️ พื้นที่สีเขียวในกรอบสำรวจค่อนข้างน้อย ({cov:.1f}%) — ควรตรวจเทียบขอบเขตแปลงจริงและเกณฑ์ตามชนิดพืช/ช่วงพักแปลงในประกาศ กค./มท."
        )
    else:
        reasons.append(f"✅ พื้นที่สีเขียวปกคลุมกว้าง ({cov:.1f}% ของพื้นที่สำรวจ)")

    # 2. Temporal continuity & sudden pre-tax-survey planting
    if pre_jan >= 0.08 or jump >= 0.10:
        reasons.append(
            f"⚠️ พบการพุ่งเขียวผิดปกติ (Recent Jump {jump:+.2f}, ช่วงก่อน 1 ม.ค. {pre_jan:+.2f}) — เข้าข่ายเพิ่งลงต้นไม้ก่อนรอบสำรวจภาษี"
        )
    elif cont >= 65.0:
        reasons.append(f"✅ มีความเขียวต่อเนื่องระยะยาว ({cont:.0f}% ของช่วง 3 ปีล่าสุด)")
    else:
        reasons.append(f"⚠️ ความต่อเนื่องต่ำ ({cont:.0f}% < 65%) — ไม่พบการเพาะปลูกหรือดูแลรักษาสม่ำเสมอ")

    # 3. Canopy density vs bare soil exposure (sparse banana/pots vs dense real orchard)
    if soil_gap >= 0.16:
        reasons.append(f"⚠️ ช่องว่างแสงดินสูง (NDVI−SAVI = {soil_gap:.2f}) — พุ่มใบโปร่ง/ปลูกห่างหรือวางกระถางจนเห็นพื้นดินโล่ง")
    else:
        reasons.append(f"✅ พุ่มใบหนาแน่นสม่ำเสมอ (NDVI−SAVI = {soil_gap:.2f}) สอดคล้องกับการปลูกลงดินจริง")

    # 4. Phenology / Crop vs Weed separation
    if cycles >= 0.8:
        reasons.append(f"✅ พบรอบการไถ–ปลูก–เก็บเกี่ยวชัดเจน ({cycles:.1f} รอบ/ปี)")
    elif dw_ratio < 0.45 and cls in ("idle_abandoned", "suspected_tax_farming"):
        reasons.append(f"⚠️ สัญญาณ Dynamic World ชี้ว่าเป็นหญ้า/ไม้พุ่มธรรมชาติมากกว่าพืชเกษตร (Crops/Shrub = {dw_ratio:.2f})")

    if ndvi_slope < -0.025 and cls == "suspected_tax_farming":
        reasons.append(f"⚠️ แนวโน้มความเขียวลดลงต่อเนื่อง ({ndvi_slope:+.3f}/ปี) — เข้าข่ายปลูกทิ้งขว้างไม่ดูแลรักษา")

    # 5. Economic & Urban context (Motivation for tax avoidance)
    if urban >= 55.0 and price >= 40_000:
        reasons.append(
            f"💰 อยู่ในเขตเมืองหนาแน่น ({urban:.0f}%) ราคาประเมินโซน ~{price:,.0f} บ./ตร.ว. — มีแรงจูงใจทางภาษีสูงในการแจ้งเกษตรบังหน้า"
        )

    return reasons


def summarize_reason_short(row: pd.Series) -> str:
    """Single-line concise Thai justification for CSV export & map popups."""
    bullets = explain_parcel_decision(row)
    # Prioritize warning/fail bullets first for officers
    alerts = [b for b in bullets if b.startswith(("❌", "⚠️", "💰"))]
    chosen = alerts[:3] if alerts else bullets[:2]
    return " | ".join(chosen)
