"""Module F — All-Thailand Forest Encroachment & Canopy Disturbance Screening Engine.

Multi-year, multi-sensor change detection across all 77 Thai provinces (21,201 real 5x5 km cells)
PLUS on-demand 10m Sentinel-2 L2A Before/After (2020–2021 vs 2025–2026) hotspot verifier.

Scientific Safeguards Built In:
1. Deciduous Phenology Control: Prioritizes WET-SEASON canopy loss (Aug–Oct 2020 -> Aug–Oct 2024)
   so natural dry-season leaf-drop in Northern/Northeastern dipterocarp forests is NOT misclassified
   as deforestation.
2. Inter-Annual Weather Detrending: Subtracts regional median ΔLST from local ΔLST (2021 -> 2025)
   so El Niño / La Niña macro-climate shifts do not inflate thermal clearing anomalies.
3. Multi-Signal Convergence: Combines wet-season ΔNDVI, structural ΔEVI/ΔNDMI drying, detrended
   thermal warming spike, NASA MODIS Burned Area (64A1 500m) + Active Fire (14A2 1km), and an
   unsupervised Isolation Forest anomaly detector trained strictly on baseline forest cells.
4. Strict Legal & Ethical Framing: Produces non-accusatory satellite early-warning alerts for field
   ranger prioritization (RFD / DNP). Does NOT accuse individuals of illegal encroachment because
   satellite canopy loss can also reflect permitted plantation rotation, wildfire, or landslides.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff")

import numpy as np
import pandas as pd
import rasterio
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

E84_STAC_URL = "https://earth-search.aws.element84.com/v1"

# Major Thai Protected Forest Complexes & Watersheds (reference coordinates for contextual tagging only)
MAJOR_FOREST_COMPLEXES: List[Tuple[str, str, float, float, float]] = [
    ("กลุ่มป่าตะวันตก (ห้วยขาแข้ง–ทุ่งใหญ่)", "Western Forest Complex", 15.40, 99.05, 1.35),
    ("กลุ่มป่าดงพญาเย็น–เขาใหญ่", "Dong Phayayen–Khao Yai", 14.35, 101.95, 0.90),
    ("ป่าต้นน้ำภาคเหนือตอนบน (เชียงใหม่–แม่ฮ่องสอน–ตาก)", "Upper Northern Watersheds", 18.65, 98.45, 1.45),
    ("ป่าต้นน้ำน่าน–พะเยา–เชียงราย", "Nan–Phayao Headwaters", 19.10, 100.75, 0.95),
    ("กลุ่มป่าภูเขียว–น้ำหนาว–เพชรบูรณ์", "Phu Khieo–Nam Nao", 16.55, 101.55, 0.85),
    ("กลุ่มป่าแก่งกระจาน–ตะนาวศรี", "Kaeng Krachan–Tenasserim", 12.85, 99.40, 1.10),
    ("กลุ่มป่าเขาสก–คลองแสง–สุราษฎร์ฯ", "Khao Sok–Khlong Saeng", 9.05, 98.75, 0.85),
    ("กลุ่มป่าฮาลา–บาลา–เทือกเขาสันกาลาคีรี", "Hala–Bala Southern Complex", 6.10, 101.35, 0.75),
    ("กลุ่มป่าภูพาน–อีสานตอนบน", "Phu Phan Range", 17.05, 103.95, 0.80),
    ("กลุ่มป่าพนมดงรัก–อีสานใต้", "Phanom Dong Rak Frontier", 14.45, 104.25, 0.85),
    ("กลุ่มป่าตะวันออก (เขาอ่างฤๅไน–เขาสอยดาว)", "Eastern Forest Complex", 13.25, 102.05, 0.75),
]

ALERT_TIER_TH = {
    "Critical Alert": "เฝ้าระวังเร่งด่วนมาก (Critical ≥70)",
    "High Watch": "เฝ้าระวังสูง (High 50–69)",
    "Moderate Change": "มีการเปลี่ยนแปลงปานกลาง (30–49)",
    "Stable Forest": "ป่าสมบูรณ์/คงที่ (<30)",
    "Non-Forest": "นอกเขตพื้นที่ป่า (<25% Tree)",
}


def tag_nearest_forest_complex(lats: np.ndarray, lons: np.ndarray) -> List[str]:
    """Attach contextual forest-complex zone label if within radius, else 'ป่าชุมชน/แนวกันชนทั่วไป'."""
    labels: List[str] = []
    for la, lo in zip(lats, lons):
        best_lbl = "แนวป่าสงวน/ป่าชุมชนทั่วไป"
        best_d = 999.0
        for name_th, _, c_la, c_lo, rad in MAJOR_FOREST_COMPLEXES:
            d = float(np.hypot(la - c_la, lo - c_lo))
            if d <= rad and d < best_d:
                best_d = d
                best_lbl = name_th
        labels.append(best_lbl)
    return labels


def compute_forest_encroachment_scores(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute multi-sensor physics disturbance score + Isolation Forest anomaly across Thailand."""
    out = df.copy().reset_index(drop=True)

    # Forest baseline mask: ESA WorldCover 2021 tree_pct >= 25%
    is_forest = (out["tree_pct"] >= 25.0) & (out["water_pct"] < 50.0)
    out["is_monitored_forest"] = is_forest
    out["forest_complex_th"] = tag_nearest_forest_complex(out["lat"].to_numpy(), out["lon"].to_numpy())

    # 1. Multi-year change features (2020–2021 Baseline -> 2024–2025 Recent)
    out["delta_ndvi_wet"] = np.round(out["ndvi_wet"] - out["ndvi_base_wet_2020"], 4)
    out["delta_ndvi_dry"] = np.round(out["ndvi_dry"] - out["ndvi_base_dry_2021"], 4)
    out["delta_evi"] = np.round(out["evi_mean"] - out["evi_base_2021"], 4)
    out["delta_ndmi"] = np.round(out["ndmi_proxy"] - out["ndmi_base_2021"], 4)

    raw_dlst = out["lst_dry_day_c"] - out["lst_base_dry_2021_c"]
    # Weather-detrended ΔLST: subtract regional median inter-annual LST shift!
    reg_med_dlst = raw_dlst.groupby(out["region_th"]).transform("median")
    out["delta_lst_raw_c"] = np.round(raw_dlst, 2)
    out["delta_lst_detrended_c"] = np.round(raw_dlst - reg_med_dlst, 2)

    # 2. Physics-based Forest Disturbance Signals (0 to 1 each; higher = stronger clearing signal)
    # Wet-season NDVI loss is strongest non-deciduous clearing indicator (-0.03 to -0.25)
    s_wet_loss = np.clip((-out["delta_ndvi_wet"].fillna(0.0) - 0.015) / 0.16, 0.0, 1.0)
    # Structural EVI + dry NDVI loss
    s_evi_loss = np.clip((-out["delta_evi"].fillna(0.0) - 0.015) / 0.14, 0.0, 1.0)
    s_dry_loss = np.clip((-out["delta_ndvi_dry"].fillna(0.0) - 0.02) / 0.18, 0.0, 1.0)
    # Canopy moisture drying (NDMI drop)
    s_dry_ndmi = np.clip((-out["delta_ndmi"].fillna(0.0) - 0.015) / 0.14, 0.0, 1.0)
    # Weather-detrended thermal warming spike (+0.5°C to +4.5°C above regional baseline shift)
    s_thermal = np.clip((out["delta_lst_detrended_c"].fillna(0.0) - 0.4) / 3.8, 0.0, 1.0)
    # Burned area & fire persistence (MODIS 64A1 + 14A2)
    burn_cnt = out["burn_months_23_25"].fillna(0.0).to_numpy(dtype=np.float64)
    fire_cnt = out["fire_detections_24_25"].fillna(0.0).to_numpy(dtype=np.float64)
    s_fire = np.clip(0.60 * np.clip(burn_cnt / 2.0, 0.0, 1.0) + 0.40 * np.clip(fire_cnt / 3.0, 0.0, 1.0), 0.0, 1.0)
    # Forest frontier edge pressure (cells with forest + adjacent cropland/built-up)
    frontier_pressure = np.clip((out["crop_pct"] * 0.7 + out["grass_idle_pct"] * 0.8 + out["built_pct"] * 1.2) / 55.0, 0.0, 1.0)

    # Multi-signal convergence bonus: when wet canopy loss AND (thermal OR fire OR drying) happen together!
    converging = ((s_wet_loss >= 0.30).astype(float) + (s_dry_ndmi >= 0.30).astype(float) + (s_thermal >= 0.30).astype(float) + (s_fire >= 0.25).astype(float))
    conv_bonus = np.clip((converging - 1.0) / 3.0, 0.0, 1.0) * 12.0

    physics_score = 100.0 * (
        0.30 * s_wet_loss
        + 0.14 * s_evi_loss
        + 0.10 * s_dry_loss
        + 0.14 * s_dry_ndmi
        + 0.14 * s_thermal
        + 0.13 * s_fire
        + 0.05 * frontier_pressure
    ) + conv_bonus
    physics_score = np.clip(physics_score, 0.0, 100.0)

    # 3. Unsupervised Isolation Forest trained STRICTLY on monitored forest cells' multi-sensor change vectors
    iso_feats = [
        "delta_ndvi_wet", "delta_ndvi_dry", "delta_evi", "delta_ndmi",
        "delta_lst_detrended_c", "burn_months_23_25", "fire_detections_24_25",
    ]
    iso_score = np.zeros(len(out), dtype=np.float64)
    f_idx = np.where(is_forest.to_numpy())[0]
    if len(f_idx) >= 50:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            RobustScaler(),
            IsolationForest(n_estimators=180, contamination=0.05, random_state=42, n_jobs=-1),
        )
        X_f = out.loc[f_idx, iso_feats]
        pipe.fit(X_f)
        # decision_function: negative = anomalous -> invert and scale to [0, 100]
        raw_dfunc = -pipe.decision_function(X_f)
        p05, p99 = float(np.percentile(raw_dfunc, 5)), float(np.percentile(raw_dfunc, 99))
        norm_iso = np.clip(100.0 * (raw_dfunc - p05) / max(p99 - p05, 1e-6), 0.0, 100.0)
        # Gate Isolation Forest so positive greening anomalies (reforestation!) are NOT flagged as clearing!
        loss_direction = (
            (out.loc[f_idx, "delta_ndvi_wet"].fillna(0) < -0.01)
            | (out.loc[f_idx, "delta_ndmi"].fillna(0) < -0.01)
            | (out.loc[f_idx, "burn_months_23_25"].fillna(0) > 0)
            | (out.loc[f_idx, "fire_detections_24_25"].fillna(0) > 0)
        ).to_numpy(dtype=float)
        iso_score[f_idx] = norm_iso * (0.20 + 0.80 * loss_direction)

    # Combined Forest Encroachment Risk Score (0–100), strictly zero outside baseline forest mask
    final_score = np.where(is_forest, np.clip(0.75 * physics_score + 0.25 * iso_score, 0.0, 100.0), 0.0)
    out["physics_disturbance_score"] = np.round(np.where(is_forest, physics_score, 0.0), 1)
    out["iso_anomaly_score"] = np.round(iso_score, 1)
    out["encroachment_risk_score"] = np.round(final_score, 1)
    out["converging_signals_count"] = np.where(is_forest, converging.astype(int), 0)

    def _alert_tier(forest_flag: bool, score: float) -> str:
        if not forest_flag:
            return "Non-Forest"
        if score >= 70.0:
            return "Critical Alert"
        if score >= 50.0:
            return "High Watch"
        if score >= 30.0:
            return "Moderate Change"
        return "Stable Forest"

    out["encroachment_tier"] = [_alert_tier(bool(f), float(s)) for f, s in zip(is_forest, final_score)]
    out["encroachment_tier_th"] = out["encroachment_tier"].map(ALERT_TIER_TH)

    # Dominant disturbance driver explanation (interpretable for rangers!)
    s_wet_arr = np.asarray(s_wet_loss, dtype=np.float64)
    s_fire_arr = np.asarray(s_fire, dtype=np.float64)
    s_therm_arr = np.asarray(s_thermal, dtype=np.float64)
    s_ndmi_arr = np.asarray(s_dry_ndmi, dtype=np.float64)
    drivers: List[str] = []
    for i in range(len(out)):
        if not is_forest.iloc[i]:
            drivers.append("นอกเขตพื้นที่ป่า")
            continue
        parts = []
        if s_wet_arr[i] >= 0.35:
            parts.append(f"เรือนยอดฤดูฝนลด ({out['delta_ndvi_wet'].iloc[i]:+.2f})")
        if s_fire_arr[i] >= 0.25:
            parts.append(f"ร่องรอยเผา/ไฟป่า ({int(burn_cnt[i])} เดือนเผา, {int(fire_cnt[i])} จุดความร้อน)")
        if s_therm_arr[i] >= 0.35:
            parts.append(f"อุณหภูมิพุ่งผิดปกติ ({out['delta_lst_detrended_c'].iloc[i]:+.1f}°C)")
        if s_ndmi_arr[i] >= 0.35:
            parts.append(f"ความชื้นป่าลด ({out['delta_ndmi'].iloc[i]:+.2f})")
        drivers.append(" + ".join(parts) if parts else "การเปลี่ยนแปลงเล็กน้อย/คงที่")
    out["primary_driver_th"] = drivers

    # Conservative estimated disturbed forest area (ha) & standing carbon stock at risk (tCO2e)
    # IPCC tropical moist/dry forest average ~180 tCO2e/ha (conservative below primary rainforest 300+ tCO2e/ha)
    forest_ha_cell = 2500.0 * (out["tree_pct"] / 100.0)
    est_loss_frac = np.where(
        is_forest & (final_score >= 30.0),
        np.clip((-out["delta_ndvi_wet"].fillna(0.0)) * 0.55 + 0.04 * (s_fire > 0.3), 0.005, 0.25),
        0.0,
    )
    out["est_disturbed_forest_ha"] = np.round(forest_ha_cell * est_loss_frac, 1)
    out["est_disturbed_forest_rai"] = np.round(out["est_disturbed_forest_ha"] * 6.25, 0)
    out["est_carbon_at_risk_tco2"] = np.round(out["est_disturbed_forest_ha"] * 180.0, 0)

    f_df = out[out["is_monitored_forest"]]
    crit = f_df[f_df["encroachment_tier"] == "Critical Alert"]
    high = f_df[f_df["encroachment_tier"] == "High Watch"]
    mod = f_df[f_df["encroachment_tier"] == "Moderate Change"]

    prov_rank = (
        f_df.groupby(["province_th", "province_en", "region_th"], as_index=False)
        .agg(
            monitored_forest_cells=("cell_id", "count"),
            critical_cells=("encroachment_tier", lambda s: int((s == "Critical Alert").sum())),
            high_watch_cells=("encroachment_tier", lambda s: int((s == "High Watch").sum())),
            burned_forest_cells=("burn_months_23_25", lambda s: int((s > 0).sum())),
            mean_risk_score=("encroachment_risk_score", "mean"),
            mean_delta_ndvi_wet=("delta_ndvi_wet", "mean"),
            est_disturbed_rai=("est_disturbed_forest_rai", "sum"),
            est_carbon_at_risk_tco2=("est_carbon_at_risk_tco2", "sum"),
        )
        .sort_values(["critical_cells", "high_watch_cells", "mean_risk_score"], ascending=False)
    )

    summary = {
        "total_national_cells": int(len(out)),
        "monitored_forest_cells": int(len(f_df)),
        "monitored_forest_area_km2": int(len(f_df) * 25),
        "critical_alert_cells": int(len(crit)),
        "high_watch_cells": int(len(high)),
        "moderate_change_cells": int(len(mod)),
        "stable_forest_cells": int((f_df["encroachment_tier"] == "Stable Forest").sum()),
        "burned_forest_cells_23_25": int((f_df["burn_months_23_25"] > 0).sum()),
        "active_fire_forest_cells_24_25": int((f_df["fire_detections_24_25"] > 0).sum()),
        "est_total_disturbed_ha_critical_high": round(float(f_df[f_df["encroachment_risk_score"] >= 50.0]["est_disturbed_forest_ha"].sum()), 1),
        "est_total_disturbed_rai_critical_high": int(f_df[f_df["encroachment_risk_score"] >= 50.0]["est_disturbed_forest_rai"].sum()),
        "est_carbon_at_risk_tco2_critical_high": int(f_df[f_df["encroachment_risk_score"] >= 50.0]["est_carbon_at_risk_tco2"].sum()),
        "top_15_provinces": prov_rank.head(15).round(2).to_dict(orient="records"),
    }
    return out, summary


def _circular_doy_diff(doy_a: int, doy_b: int) -> int:
    diff = abs(int(doy_a) - int(doy_b))
    return min(diff, 365 - diff)


def _select_same_season_pairs(
    base_items: List[Any],
    rec_items: List[Any],
    lat: float,
    season_mode: str = "auto",
    max_pairs: int = 3,
    max_doy_gap: int = 35,
) -> Tuple[List[Any], List[Any], str, float]:
    """Select matched (Baseline 2020-2021, Recent 2025-2026) Sentinel-2 scenes from the SAME season.

    Eliminates seasonal phenology false alarms (e.g. deciduous dry leaf-drop vs monsoon greenness)
    by locking both periods to identical calendar months and minimizing circular Day-of-Year gap.
    """
    if season_mode == "nov_dec":
        windows = [((11, 12), "พ.ย.–ธ.ค. (ปลายฝน–ต้นหนาว)"), ((10, 11, 12, 1), "ต.ค.–ม.ค. (Same-Season)")]
    elif season_mode == "sep_nov":
        windows = [((9, 10, 11), "ก.ย.–พ.ย. (ปลายฤดูฝน)"), ((8, 9, 10, 11, 12), "ส.ค.–ธ.ค. (Same-Season)")]
    elif season_mode == "jan_mar":
        windows = [((1, 2, 3), "ม.ค.–มี.ค. (ฤดูแล้ง)"), ((12, 1, 2, 3, 4), "ธ.ค.–เม.ย. (Same-Season)")]
    else:
        # Auto mode: South Thailand (lat < 11.5) gets heavy NE monsoon in Nov-Dec -> prefer Feb-Apr!
        if lat < 11.5:
            windows = [
                ((2, 3, 4), "ก.พ.–เม.ย. (ฤดูฟ้าเปิดภาคใต้)"),
                ((1, 2, 3, 4, 5), "ม.ค.–พ.ค. (Same-Season ภาคใต้)"),
                (tuple(range(1, 13)), "จับคู่วันในรอบปีเดียวกัน (±35 วัน)"),
            ]
        else:
            windows = [
                ((11, 12), "พ.ย.–ธ.ค. (ปลายฝน–ต้นหนาว ฟ้าเปิด/เรือนยอดเขียว)"),
                ((10, 11, 12), "ต.ค.–ธ.ค. (ปลายฝน–ต้นหนาว)"),
                ((9, 10, 11), "ก.ย.–พ.ย. (ปลายฤดูฝน)"),
                (tuple(range(1, 13)), "จับคู่วันในรอบปีเดียวกัน (±35 วัน)"),
            ]

    def _pair_subset(b_pool: List[Any], r_pool: List[Any], doy_limit: int) -> Tuple[List[Any], List[Any], List[int]]:
        if not b_pool or not r_pool:
            return [], [], []
        # Score every (b, r) candidate pair by circular DOY gap + cloud cover
        scored = []
        for bi in b_pool:
            b_doy = bi.datetime.timetuple().tm_yday
            b_cc = float(bi.properties.get("eo:cloud_cover", 50.0))
            for ri in r_pool:
                r_doy = ri.datetime.timetuple().tm_yday
                r_cc = float(ri.properties.get("eo:cloud_cover", 50.0))
                gap = _circular_doy_diff(b_doy, r_doy)
                if gap <= doy_limit:
                    cost = gap * 1.4 + 0.5 * (b_cc + r_cc)
                    scored.append((cost, gap, bi, ri))
        scored.sort(key=lambda x: x[0])

        chosen_b, chosen_r, gaps = [], [], []
        used_b, used_r = set(), set()
        for _, gap, bi, ri in scored:
            if bi.id in used_b or ri.id in used_r:
                continue
            used_b.add(bi.id)
            used_r.add(ri.id)
            chosen_b.append(bi)
            chosen_r.append(ri)
            gaps.append(gap)
            if len(chosen_b) >= max_pairs:
                break
        return chosen_b, chosen_r, gaps

    for months, label in windows:
        b_sub = [it for it in base_items if it.datetime.month in months]
        r_sub = [it for it in rec_items if it.datetime.month in months]
        cb, cr, gaps = _pair_subset(b_sub, r_sub, max_doy_gap)
        if cb and cr:
            return cb, cr, label, round(float(np.mean(gaps)), 1)

    # Relaxed fallback (up to ±55 days) if region had persistent monsoon clouds
    cb, cr, gaps = _pair_subset(base_items, rec_items, 55)
    if cb and cr:
        return cb, cr, "จับคู่วันในรอบปีใกล้เคียง (±55 วัน)", round(float(np.mean(gaps)), 1)

    # Last resort: lowest cloud cover
    b_sort = sorted(base_items, key=lambda it: float(it.properties.get("eo:cloud_cover", 100)))[:max_pairs]
    r_sort = sorted(rec_items, key=lambda it: float(it.properties.get("eo:cloud_cover", 100)))[:max_pairs]
    return b_sort, r_sort, "ภาพปลอดเมฆสุด (ไม่สามารถล็อกฤดูได้)", 99.0


def verify_forest_hotspot_10m(
    lat: float, lon: float, half_m: float = 1000.0, season_mode: str = "auto"
) -> Dict[str, Any]:
    """On-demand Same-Season Sentinel-2 L2A Before (2020-2021) vs After (2025-2026) clearing verification.

    Locks Baseline and Recent scenes to the SAME calendar season & minimizes circular Day-of-Year
    gap (|ΔDOY| <= 35 days) so intact forest shows ΔNDVI ≈ 0 (white/cream) while genuine forest
    clearing, logging, or burn scars stand out sharply in deep red.
    """
    utm_crs = "EPSG:32647" if lon < 102.0 else "EPSG:32648"
    cx_list, cy_list = transform("EPSG:4326", utm_crs, [lon], [lat])
    cx, cy = float(cx_list[0]), float(cy_list[0])
    px_m = 20.0
    n_px = int(round((2.0 * half_m) / px_m))
    dst_transform = from_origin(cx - half_m, cy + half_m, px_m, px_m)
    bbox = [lon - 0.015, lat - 0.015, lon + 0.015, lat + 0.015]

    client = Client.open(E84_STAC_URL)
    base_items = [
        it for it in client.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime="2020-01-01/2021-12-31",
            query={"eo:cloud_cover": {"lt": 25}},
            max_items=80,
        ).items()
        if all(k in it.assets for k in ["red", "nir", "swir22", "scl"])
    ]
    rec_items = [
        it for it in client.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime="2025-01-01/2026-12-31",
            query={"eo:cloud_cover": {"lt": 25}},
            max_items=80,
        ).items()
        if all(k in it.assets for k in ["red", "nir", "swir22", "scl"])
    ]

    if not base_items or not rec_items:
        return {"ok": False, "error": "ไม่พบภาพ Sentinel-2 ปลอดเมฆครบทั้งช่วงปี 2020–2021 และ 2025–2026 ที่พิกัดนี้"}

    pick_base, pick_rec, matched_season_label, mean_doy_gap = _select_same_season_pairs(
        base_items, rec_items, lat=lat, season_mode=season_mode, max_pairs=3, max_doy_gap=35
    )

    def _warp_items(pick: List[Any]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        ndvis, nbrs, ids = [], [], []
        for it in pick:
            try:
                def _warp(key: str, resamp: Resampling = Resampling.average, nod: float = np.nan) -> np.ndarray:
                    arr = np.full((n_px, n_px), nod, dtype=np.float32)
                    with rasterio.open(it.assets[key].href) as src:
                        reproject(
                            source=rasterio.band(src, 1), destination=arr,
                            src_transform=src.transform, src_crs=src.crs,
                            dst_transform=dst_transform, dst_crs=utm_crs,
                            resampling=resamp, dst_nodata=nod,
                        )
                    return arr

                scl = _warp("scl", Resampling.mode, 0.0)
                r = _warp("red")
                n = _warp("nir")
                s2 = _warp("swir22")
                bad = np.isin(np.round(scl).astype(int), [0, 1, 3, 8, 9, 10]) | (r <= 0) | (n <= 0) | (~np.isfinite(r))
                r = np.where(bad, np.nan, r / 10000.0)
                n = np.where(bad, np.nan, n / 10000.0)
                s2 = np.where(bad, np.nan, s2 / 10000.0)
                ndvis.append(np.clip((n - r) / (n + r + 1e-6), -1.0, 1.0))
                nbrs.append(np.clip((n - s2) / (n + s2 + 1e-6), -1.0, 1.0))
                ids.append(f"{it.id} ({it.datetime.strftime('%Y-%m-%d')})")
            except Exception:
                continue
        if not ndvis:
            return np.full((n_px, n_px), np.nan), np.full((n_px, n_px), np.nan), []
        return np.nanmean(np.stack(ndvis, axis=0), axis=0), np.nanmean(np.stack(nbrs, axis=0), axis=0), ids

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_base = pool.submit(_warp_items, pick_base)
        f_rec = pool.submit(_warp_items, pick_rec)
        ndvi_base, nbr_base, ids_base = f_base.result()
        ndvi_rec, nbr_rec, ids_rec = f_rec.result()

    if not ids_base or not ids_rec:
        return {"ok": False, "error": "ไม่สามารถประมวลผลภาพ Sentinel-2 ที่จับคู่ฤดูกาลได้ ณ พิกัดนี้"}

    delta_ndvi = ndvi_rec - ndvi_base
    delta_nbr = nbr_rec - nbr_base
    # USGS Differenced Normalized Burn Ratio (dNBR = NBR_pre - NBR_post; positive = burn/clearing severity)
    dnbr = nbr_base - nbr_rec

    # Pixel-level change classification across the 2x2 km window:
    #  3 = Severe Burn Scar (fire-driven loss: dNBR >= 0.27)
    #  2 = Severe Canopy Clearing (NDVI drop <= -0.18 or dNBR >= 0.20 without severe fire)
    #  1 = Moderate Disturbance / Low-Mod Burn
    #  0 = Stable / Unchanged Forest
    # -1 = Regrowth / Greening (ΔNDVI >= +0.15)
    valid_px = np.isfinite(ndvi_base) & np.isfinite(ndvi_rec)
    was_veg = valid_px & (ndvi_base >= 0.40)
    severe_burn_mask = was_veg & (dnbr >= 0.27) & (delta_ndvi <= -0.10)
    cleared_mask = (ndvi_base >= 0.45) & ((delta_ndvi <= -0.18) | (delta_nbr <= -0.20))
    mod_loss_mask = was_veg & (~severe_burn_mask) & (~cleared_mask) & ((delta_ndvi <= -0.10) | (dnbr >= 0.12))
    regrowth_mask = valid_px & (~severe_burn_mask) & (~cleared_mask) & (delta_ndvi >= 0.15)

    change_class = np.zeros((n_px, n_px), dtype=np.int8)
    change_class[regrowth_mask] = -1
    change_class[mod_loss_mask] = 1
    change_class[cleared_mask] = 2
    change_class[severe_burn_mask] = 3

    px_area_ha = (px_m * px_m) / 10_000.0  # 0.04 ha per 20m pixel
    cleared_ha = float(np.nansum(cleared_mask | severe_burn_mask) * px_area_ha)
    cleared_rai = cleared_ha * 6.25
    burn_ha = float(np.nansum(severe_burn_mask) * px_area_ha)
    burn_rai = burn_ha * 6.25
    regrowth_rai = float(np.nansum(regrowth_mask) * px_area_ha * 6.25)

    # Geographic lat/lon axes for pixel centers so plots & patches carry exact WGS84 coordinates
    xs_utm = (cx - half_m) + (np.arange(n_px) + 0.5) * px_m
    ys_utm = (cy + half_m) - (np.arange(n_px) + 0.5) * px_m
    lons_row, _ = transform(utm_crs, "EPSG:4326", xs_utm.tolist(), [cy] * n_px)
    _, lats_col = transform(utm_crs, "EPSG:4326", [cx] * n_px, ys_utm.tolist())
    grid_lons = [round(float(v), 5) for v in lons_row]
    grid_lats = [round(float(v), 5) for v in lats_col]

    def _extract_patches(mask: np.ndarray, kind: str, min_pixels: int = 3, max_out: int = 8) -> List[Dict[str, Any]]:
        visited = np.zeros_like(mask, dtype=bool)
        clusters: List[List[Tuple[int, int]]] = []
        h, w = mask.shape
        for r0 in range(h):
            for c0 in range(w):
                if not mask[r0, c0] or visited[r0, c0]:
                    continue
                stack = [(r0, c0)]
                visited[r0, c0] = True
                pts: List[Tuple[int, int]] = []
                while stack:
                    rr, cc = stack.pop()
                    pts.append((rr, cc))
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = rr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                stack.append((nr, nc))
                if len(pts) >= min_pixels:
                    clusters.append(pts)
        clusters.sort(key=len, reverse=True)
        out_patches: List[Dict[str, Any]] = []
        for pts in clusters[:max_out]:
            rs = np.array([p[0] for p in pts], dtype=int)
            cs = np.array([p[1] for p in pts], dtype=int)
            mr, mc = float(rs.mean()), float(cs.mean())
            ux = (cx - half_m) + (mc + 0.5) * px_m
            uy = (cy + half_m) - (mr + 0.5) * px_m
            plon_l, plat_l = transform(utm_crs, "EPSG:4326", [ux], [uy])
            nb_v = float(np.nanmean(ndvi_base[rs, cs]))
            nr_v = float(np.nanmean(ndvi_rec[rs, cs]))
            dndvi_v = float(np.nanmean(delta_ndvi[rs, cs]))
            dnbr_v = float(np.nanmean(dnbr[rs, cs]))
            ha_v = len(pts) * px_area_ha
            rai_v = ha_v * 6.25

            if kind == "regrowth":
                ctype = "ป่าฟื้นตัว/เรือนยอดเขียวขึ้น (Regrowth)"
                severity = "regrowth"
                desc = f"NDVI เพิ่มจาก {nb_v:.2f} → {nr_v:.2f} ({dndvi_v:+.2f}), dNBR {dnbr_v:+.2f}"
            elif dnbr_v >= 0.27 and dndvi_v <= -0.15:
                ctype = "ไฟป่า/เผาไหม้รุนแรง + เรือนยอดหาย (Severe Burn & Clearing)"
                severity = "critical_burn"
                desc = f"NDVI ลดจาก {nb_v:.2f} → {nr_v:.2f} ({dndvi_v:+.2f}), dNBR {dnbr_v:+.2f} (สัญญาณเผาไหม้สูง)"
            elif dnbr_v >= 0.20:
                ctype = "ร่องรอยไฟป่า/เผาไหม้ (Burn Scar)"
                severity = "burn"
                desc = f"dNBR {dnbr_v:+.2f} (รอยไหม้ชัดเจน), NDVI {nb_v:.2f} → {nr_v:.2f} ({dndvi_v:+.2f})"
            elif dndvi_v <= -0.18:
                ctype = "แผ้วถาง/ตัดโค่นเรือนยอด (Canopy Clearing)"
                severity = "clearing"
                desc = f"NDVI ลดฮวบจาก {nb_v:.2f} → {nr_v:.2f} ({dndvi_v:+.2f}), dNBR {dnbr_v:+.2f}"
            else:
                ctype = "เรือนยอดลดลง/ไฟไหม้ระดับกลาง (Moderate Disturbance)"
                severity = "moderate"
                desc = f"NDVI เปลี่ยนจาก {nb_v:.2f} → {nr_v:.2f} ({dndvi_v:+.2f}), dNBR {dnbr_v:+.2f}"

            out_patches.append({
                "row": round(mr, 1),
                "col": round(mc, 1),
                "lat": round(float(plat_l[0]), 5),
                "lon": round(float(plon_l[0]), 5),
                "pixels": int(len(pts)),
                "area_ha": round(ha_v, 2),
                "area_rai": round(rai_v, 1),
                "ndvi_base": round(nb_v, 3),
                "ndvi_recent": round(nr_v, 3),
                "delta_ndvi": round(dndvi_v, 3),
                "dnbr": round(dnbr_v, 3),
                "severity": severity,
                "change_type_th": ctype,
                "summary_th": desc,
            })
        return out_patches

    loss_patches = _extract_patches(severe_burn_mask | cleared_mask, kind="loss", min_pixels=3, max_out=8)
    if not loss_patches:
        loss_patches = _extract_patches(mod_loss_mask, kind="loss", min_pixels=4, max_out=6)
    regrowth_patches = _extract_patches(regrowth_mask, kind="regrowth", min_pixels=6, max_out=2)
    changed_patches = loss_patches + regrowth_patches
    for idx_p, ptch in enumerate(changed_patches, start=1):
        ptch["patch_id"] = idx_p

    valid_total = max(int(np.sum(valid_px)), 1)
    class_breakdown_pct = {
        "severe_burn_pct": round(100.0 * float(np.sum(change_class == 3)) / valid_total, 2),
        "canopy_clearing_pct": round(100.0 * float(np.sum(change_class == 2)) / valid_total, 2),
        "moderate_loss_pct": round(100.0 * float(np.sum(change_class == 1)) / valid_total, 2),
        "stable_forest_pct": round(100.0 * float(np.sum((change_class == 0) & valid_px)) / valid_total, 2),
        "regrowth_pct": round(100.0 * float(np.sum(change_class == -1)) / valid_total, 2),
    }

    dnbr_valid = dnbr[np.isfinite(dnbr)]
    p95_dnbr = round(float(np.percentile(dnbr_valid, 95)), 3) if dnbr_valid.size else 0.0

    return {
        "ok": True,
        "utm_crs": utm_crs,
        "window_km": round(2.0 * half_m / 1000.0, 1),
        "matched_season_label": matched_season_label,
        "mean_doy_gap_days": mean_doy_gap,
        "baseline_scenes": ids_base,
        "recent_scenes": ids_rec,
        "grid_lats": grid_lats,
        "grid_lons": grid_lons,
        "ndvi_base": ndvi_base,
        "ndvi_recent": ndvi_rec,
        "delta_ndvi": delta_ndvi,
        "delta_nbr": delta_nbr,
        "dnbr": dnbr,
        "change_class": change_class,
        "cleared_mask": cleared_mask,
        "severe_burn_mask": severe_burn_mask,
        "changed_patches": changed_patches,
        "class_breakdown_pct": class_breakdown_pct,
        "mean_ndvi_base": round(float(np.nanmean(ndvi_base)), 3),
        "mean_ndvi_recent": round(float(np.nanmean(ndvi_rec)), 3),
        "mean_delta_ndvi": round(float(np.nanmean(delta_ndvi)), 3),
        "median_delta_ndvi": round(float(np.nanmedian(delta_ndvi)), 3),
        "mean_delta_nbr": round(float(np.nanmean(delta_nbr)), 3),
        "mean_dnbr": round(float(np.nanmean(dnbr)), 3),
        "p95_dnbr": p95_dnbr,
        "cleared_ha": round(cleared_ha, 2),
        "cleared_rai": round(cleared_rai, 1),
        "cleared_pct_of_window": round(100.0 * float(np.nanmean(cleared_mask | severe_burn_mask)), 2),
        "burn_ha": round(burn_ha, 2),
        "burn_rai": round(burn_rai, 1),
        "burn_pct_of_window": round(100.0 * float(np.nanmean(severe_burn_mask)), 2),
        "regrowth_rai": round(regrowth_rai, 1),
    }
