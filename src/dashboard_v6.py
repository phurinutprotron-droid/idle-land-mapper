"""Clean Editorial Research Views for Idle Land Mapper 6.0 (All-Thailand + 500m Drill-Down).

Flat, scannable Swiss-editorial views driven directly by left-sidebar navigation:
- View 01: All-Thailand Wall-to-Wall Prediction Map (77 Provinces, 21,201 Real 5x5 km Cells)
- View 02: High-Resolution 500x500m Prediction Map (Eastern Bangkok + On-Demand Any of 77 Provinces)
- View 03: Site Inspector & Multi-Temporal Time Series (141 Real Sites, 2023–2026)
- View 04: Cooling Opportunity Scenarios & Investment Prioritization (National + 500m + Site Scale)
- View 05: 18 Scientific Experiments, Nationwide Spatial CV & Data Provenance
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .forest_encroachment import verify_forest_hotspot_10m
from .grid_500m_engine import (
    get_cached_province_500m,
    list_cached_500m_provinces,
    run_province_500m_scan,
)
from .planting_optimizer import optimize_planting_network
from .thailand_provinces import PROVINCES_DF, REGIONS_ORDER
from .ui_theme import (
    HEAT,
    INK,
    MUTED,
    PINE,
    PINE_MID,
    SLATE_BLUE,
    apply_editorial_plotly,
    render_page_header,
)

ROOT = Path(__file__).resolve().parent.parent

DISTRICT_TH = {
    "Bang Na": "บางนา",
    "Prawet": "ประเวศ",
    "Min Buri": "มีนบุรี",
    "Lat Krabang": "ลาดกระบัง",
}

LAND_COVER_TH = {
    "tree_canopy": "เรือนยอดไม้ยืนต้น",
    "cropland_periurban": "เกษตรกรรมชานเมือง",
    "underutilized_shrub_grass": "หญ้า/พุ่มไม้รกร้าง",
    "underutilized_bare": "ดินโล่ง/รกร้าง",
    "underutilized_open": "ที่ดินว่าง/รกร้าง",
    "built_up_urban": "สิ่งปลูกสร้าง/เมือง",
    "water_wetland": "แหล่งน้ำ/พื้นที่ชุ่มน้ำ",
}

BEHAVIOR_TH = {
    "urban_dense_core": "เขตเมืองหนาแน่น",
    "urban_fringe_opportunity": "รอยต่อเมืองศักยภาพฟื้นฟู",
    "active_agriculture_rural": "เกษตรกรรม/ชนบท",
    "forest_canopy": "ป่าไม้/เรือนยอดหนาแน่น",
    "water_wetland": "แหล่งน้ำ/พื้นที่ชุ่มน้ำ",
}


@st.cache_data(show_spinner="กำลังโหลดชุดข้อมูลวิจัยทั่วประเทศไทยและกรุงเทพฯ ตะวันออก...")
def load_v6_artifacts() -> Tuple[pd.DataFrame, pd.DataFrame, Dict, Dict, pd.DataFrame, Dict, pd.DataFrame, Dict]:
    scored_path = ROOT / "data" / "eastern_bangkok_v6_scored.csv"
    ts_path = ROOT / "data" / "eastern_bangkok_v6_timeseries.csv"
    exp_path = ROOT / "models" / "v6_experiment_results.json"
    prov_path = ROOT / "data" / "data_provenance_registry.json"
    grid500_path = ROOT / "data" / "eastern_bangkok_500m_predictions.csv"
    grid500_sum_path = ROOT / "data" / "eastern_bangkok_500m_summary.json"
    nat_path = ROOT / "data" / "thailand_v6_national_predictions.csv"
    nat_sum_path = ROOT / "data" / "thailand_v6_national_summary.json"

    scored = pd.read_csv(scored_path) if scored_path.exists() else pd.DataFrame()
    ts = pd.read_csv(ts_path) if ts_path.exists() else pd.DataFrame()
    exp = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}
    prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    grid500 = pd.read_csv(grid500_path) if grid500_path.exists() else pd.DataFrame()
    grid500_sum = json.loads(grid500_sum_path.read_text(encoding="utf-8")) if grid500_sum_path.exists() else {}
    nat_df = pd.read_csv(nat_path) if nat_path.exists() else pd.DataFrame()
    nat_sum = json.loads(nat_sum_path.read_text(encoding="utf-8")) if nat_sum_path.exists() else {}
    return scored, ts, exp, prov, grid500, grid500_sum, nat_df, nat_sum


def _missing_data_notice() -> None:
    st.markdown(
        '<div class="editorial-card-muted">ยังไม่มีข้อมูลผลลัพธ์ v6.0 กรุณารัน '
        '<code>scripts/predict_thailand_national.py</code> และ '
        '<code>scripts/predict_grid_500m.py</code> ก่อน</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# VIEW 01 — All-Thailand Wall-to-Wall Prediction Map (77 Provinces)
# ---------------------------------------------------------------------------
def render_view_thailand_national(
    selected_regions: List[str], selected_provinces: List[str]
) -> None:
    _, _, _, _, _, _, nat_df, nat_sum = load_v6_artifacts()

    render_page_header(
        eyebrow="01 / ALL-THAILAND WALL-TO-WALL • 77 PROVINCES • ~530,025 KM²",
        title="แผนที่ทำนายศักยภาพลดความร้อนและจัดลำดับลงทุนทั่วประเทศไทย",
        lead=(
            "ครอบคลุมทั้ง 77 จังหวัด 6 ภูมิภาค (21,201 ช่องจริง 5×5 กม.) จากข้อมูลดาวเทียมจริง 4 แหล่ง "
            "(NASA MODIS LST 1 กม., MODIS NDVI/EVI 500 ม., ESA WorldCover 10 ม., Copernicus DEM 90 ม.)"
        ),
        show_epistemic_pills=True,
    )

    if nat_df.empty:
        _missing_data_notice()
        return

    nf = nat_df[nat_df["region_th"].isin(selected_regions)].copy()
    if selected_provinces:
        nf = nf[nf["province_th"].isin(selected_provinces)].copy()
    if nf.empty:
        st.info("กรุณาเลือกอย่างน้อย 1 ภูมิภาคหรือจังหวัดจากแถบด้านซ้าย")
        return

    cv_m = nat_sum.get("spatial_cv_thermal_metrics", {})
    bench = nat_sum.get("prioritization_benchmark", {})
    geei_v = nat_sum.get("external_validity_veg_geei", {})

    t1_cnt = int((nf["priority_tier"] == "Tier 1: Critical Priority").sum())
    fringe_cnt = int((nf["land_behavior_class"] == "urban_fringe_opportunity").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("พื้นที่ทำนาย (ทั่วไทย)", f"{len(nf):,} ช่อง", f"{len(nf) * 25:,} ตร.กม. • {nf['province_th'].nunique()} จังหวัด")
    k2.metric("พื้นที่เร่งด่วน Tier 1", f"{t1_cnt:,} ช่อง", f"รอยต่อเมืองศักยภาพ {fringe_cnt:,} ช่อง")
    k3.metric("ความแม่นยำอุณหภูมิ (Spatial CV)", f"MAE {cv_m.get('mae_c', 0):.2f} °C", f"R² = {cv_m.get('r2', 0):.3f} • Veg-GEEI ρ = {geei_v.get('spearman_rho_vs_observed_modis_lst', 0):.2f}")
    k4.metric("ความคุ้มค่าจัดลำดับ (Top 20%)", f"+{bench.get('v6_gain_vs_random_pct', 0):.1f}%", f"+{bench.get('v6_gain_vs_highest_lst_pct', 0):.1f}% เทียบจุดร้อนสุด")

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    layer_defs = {
        "คะแนนจัดลำดับลงทุน (Investment Priority 0–100) [Decision]": ("investment_priority_score", "YlOrRd", "คะแนน"),
        "อุณหภูมิพื้นผิวฤดูแล้ง (MODIS Dry LST °C) [Observed]": ("lst_dry_day_c", "YlOrRd", "°C"),
        "อุณหภูมิพื้นผิวเฉลี่ยทั้งปี (MODIS Mean LST °C) [Observed]": ("lst_mean_c", "YlOrRd", "°C"),
        "ความเข้มเกาะความร้อนเทียบชนบท (UHI Intensity °C) [Observed]": ("uhi_intensity_c", "RdYlBu_r", "°C"),
        "อุณหภูมิที่โมเดลทำนาย (Predicted LST °C) [Predicted]": ("predicted_lst_c", "YlOrRd", "°C"),
        "ศักยภาพลดอุณหภูมิเมื่อฟื้นฟูพื้นที่สีเขียว (ΔLST °C) [Simulated]": ("sim_delta_lst_park_c", "GnBu_r", "°C"),
        "ดัชนีประสิทธิภาพพืชพรรณ (Veg-GEEI 0–100) [Observed]": ("veg_geei_score", "YlGn", "GEEI"),
        "ความไม่แน่นอนของโมเดล (Uncertainty °C) [Predicted]": ("model_uncertainty_c", "Greys", "°C"),
    }

    c1, c2, c3 = st.columns([3.0, 1.3, 1.2])
    chosen_label = c1.selectbox("เลือกชั้นข้อมูลบนแผนที่ประเทศไทย", list(layer_defs.keys()), key="nat_layer_pick")
    only_t1 = c2.checkbox("แสดงเฉพาะ Tier 1 เร่งด่วน", value=False, key="nat_only_t1")
    min_prio = c3.slider("กรอง Priority ขั้นต่ำ", 0, 80, 0, 5, key="nat_min_prio")

    col_key, color_scale, unit = layer_defs[chosen_label]
    plot_df = nf.copy()
    if only_t1:
        plot_df = plot_df[plot_df["priority_tier"] == "Tier 1: Critical Priority"]
    if min_prio > 0:
        plot_df = plot_df[plot_df["investment_priority_score"] >= min_prio]

    if plot_df.empty:
        st.info("ไม่มีพื้นที่ที่ตรงกับตัวกรอง ลองลดค่า Priority ขั้นต่ำลง")
    else:
        plot_df["ลักษณะพื้นที่"] = plot_df["land_behavior_class"].map(lambda c: BEHAVIOR_TH.get(c, c))
        n_pts = len(plot_df)
        marker_sz = 4 if n_pts > 10000 else (6 if n_pts > 2000 else 9)
        zoom_lvl = 5.1 if n_pts > 8000 else (6.3 if n_pts > 1500 else 8.2)

        fig_nat = px.scatter_map(
            plot_df,
            lat="lat",
            lon="lon",
            color=col_key,
            color_continuous_scale=color_scale,
            zoom=zoom_lvl,
            center={"lat": float(plot_df["lat"].mean()), "lon": float(plot_df["lon"].mean())},
            hover_name="cell_id",
            hover_data={
                "province_th": True,
                "region_th": True,
                "ลักษณะพื้นที่": True,
                "lst_dry_day_c": ":.1f",
                "lst_mean_c": ":.1f",
                "uhi_intensity_c": ":+.2f",
                "veg_geei_score": ":.1f",
                "sim_delta_lst_park_c": ":.2f",
                "investment_priority_score": ":.1f",
                "elevation_m": ":.0f",
                "lat": False,
                "lon": False,
            },
            labels={
                col_key: unit,
                "province_th": "จังหวัด",
                "region_th": "ภูมิภาค",
                "lst_dry_day_c": "LST ฤดูแล้ง (°C)",
                "lst_mean_c": "LST เฉลี่ย (°C)",
                "uhi_intensity_c": "UHI (°C)",
                "veg_geei_score": "Veg-GEEI",
                "sim_delta_lst_park_c": "จำลอง ΔLST (°C)",
                "investment_priority_score": "Priority",
                "elevation_m": "ความสูง (ม.)",
            },
            map_style="carto-positron",
        )
        fig_nat.update_traces(marker=dict(size=marker_sz, opacity=0.82))
        fig_nat.update_layout(
            height=600,
            margin=dict(l=0, r=0, t=8, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Sans Thai, sans-serif", color=INK),
        )
        st.plotly_chart(fig_nat, width="stretch")

    # Regional comparison + 77-Province Ranking
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    col_r, col_p = st.columns([1.05, 1.95])

    with col_r:
        st.subheader("สรุปรายภูมิภาค (6 ภูมิภาค)")
        reg_df = (
            nf.groupby("region_th", as_index=False)
            .agg(
                ช่อง=("cell_id", "count"),
                Dry_LST=("lst_dry_day_c", "mean"),
                UHI=("uhi_intensity_c", "mean"),
                Veg_GEEI=("veg_geei_score", "mean"),
                Priority=("investment_priority_score", "mean"),
                Tier1=("priority_tier", lambda s: int((s == "Tier 1: Critical Priority").sum())),
            )
            .round(2)
            .sort_values("Priority", ascending=False)
        )
        reg_df.columns = ["ภูมิภาค", "ช่อง", "LST แล้ง (°C)", "UHI (°C)", "Veg-GEEI", "Priority", "Tier 1"]
        st.dataframe(reg_df, width="stretch", hide_index=True)

        fig_reg = go.Figure(
            go.Bar(
                x=reg_df["LST แล้ง (°C)"],
                y=reg_df["ภูมิภาค"],
                orientation="h",
                marker_color=[HEAT if v >= 35.0 else PINE_MID for v in reg_df["LST แล้ง (°C)"]],
                text=[f"{v:.1f} °C" for v in reg_df["LST แล้ง (°C)"]],
                textposition="outside",
            )
        )
        fig_reg.update_layout(title="อุณหภูมิพื้นผิวเฉลี่ยฤดูแล้งรายภูมิภาค [Observed]", xaxis_title="MODIS Dry LST (°C)")
        apply_editorial_plotly(fig_reg, height=270)
        st.plotly_chart(fig_reg, width="stretch")

        st.download_button(
            "ดาวน์โหลดผลทำนายทั่วไทย 21,201 ช่อง (CSV)",
            data=nat_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="thailand_v6_national_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

    with col_p:
        st.subheader(f"อันดับจังหวัดเร่งด่วน ({nf['province_th'].nunique()} จังหวัด)")
        prov_tbl = (
            nf.groupby(["province_th", "region_th"], as_index=False)
            .agg(
                ช่อง=("cell_id", "count"),
                LSTแล้ง=("lst_dry_day_c", "mean"),
                UHI=("uhi_intensity_c", "mean"),
                VegGEEI=("veg_geei_score", "mean"),
                ลดร้อนจำลอง=("sim_delta_lst_park_c", "mean"),
                Priority=("investment_priority_score", "mean"),
                Tier1=("priority_tier", lambda s: int((s == "Tier 1: Critical Priority").sum())),
            )
            .round(2)
            .sort_values("Priority", ascending=False)
        )
        prov_tbl.columns = [
            "จังหวัด", "ภูมิภาค", "ช่อง 5 กม.", "LST แล้ง (°C)",
            "UHI (°C)", "Veg-GEEI", "จำลอง ΔLST (°C)", "Priority", "Tier 1"
        ]
        st.dataframe(prov_tbl, width="stretch", hide_index=True, height=540)


# ---------------------------------------------------------------------------
# VIEW 02 — High-Resolution 500x500m Map (Eastern BKK + Any of 77 Provinces)
# ---------------------------------------------------------------------------
def _render_generic_500m_grid(
    df: pd.DataFrame, summary: Dict[str, Any], title_place: str, is_eastern_bkk: bool = False
) -> None:
    cand_g = df[df["is_candidate_underutilized"].astype(bool)] if "is_candidate_underutilized" in df.columns else df
    geei_col = "geei_score" if "geei_score" in df.columns else "veg_geei_score"
    unc_col = "behavioral_uncertainty" if "behavioral_uncertainty" in df.columns else "model_uncertainty_c"

    if is_eastern_bkk:
        ext_val = summary.get("external_wall_to_wall_thermal_validation", {})
        p500_sum = summary.get("prioritization_500m_summary", {})
        mae_val = ext_val.get("mae_c", 0.0)
        r2_val = ext_val.get("r2", 0.0)
        k4_lbl = "ความคุ้มค่าเทียบการสุ่ม (Top 20%)"
        k4_val = f"+{p500_sum.get('efficiency_gain_vs_random_pct', 0):.1f}%"
        k4_sub = f"+{p500_sum.get('efficiency_gain_vs_highest_lst_pct', 0):.1f}% เทียบเลือกจุดร้อนสุด"
    else:
        mae_val = summary.get("spatial_cv_mae_c", 0.0)
        r2_val = summary.get("spatial_cv_r2", 0.0)
        k4_lbl = "ความสัมพันธ์ Veg-GEEI vs LST"
        k4_val = f"ρ = {summary.get('veg_geei_spearman_rho', 0):.2f}"
        k4_sub = f"Sentinel-2 {summary.get('s2_scenes_used', 0)} ภาพ • Landsat {summary.get('landsat_scenes_used', 0)} ภาพ"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"กริด 500×500 ม. ({title_place})", f"{len(df):,} ช่อง", f"{len(df) * 0.25:,.1f} ตร.กม.")
    k2.metric("ช่องศักยภาพฟื้นฟู", f"{len(cand_g):,} ช่อง", f"Tier 1 เร่งด่วน {int(df['priority_tier'].astype(str).str.startswith('Tier 1').sum())} ช่อง")
    k3.metric("ความแม่นยำอุณหภูมิ (Spatial CV)", f"MAE {mae_val:.2f} °C", f"R² = {r2_val:.2f}")
    k4.metric(k4_lbl, k4_val, k4_sub)

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    layer_defs: Dict[str, Tuple[str, str, str]] = {
        "คะแนนจัดลำดับลงทุน (Investment Priority 0–100) [Decision]": ("investment_priority_score", "YlOrRd", "คะแนน"),
        "อุณหภูมิพื้นผิวดินจริง (Landsat LST °C) [Observed]": ("lst_mean_c", "YlOrRd", "°C"),
        "อุณหภูมิที่โมเดลทำนาย (Predicted LST °C) [Predicted]": ("pred_lst_c", "YlOrRd", "°C"),
        "ศักยภาพลดอุณหภูมิเมื่อทำสวน (ΔLST °C) [Simulated]": ("sim_delta_lst_urban_park_c", "GnBu_r", "°C"),
        "ดัชนีประสิทธิภาพสิ่งแวดล้อม (GEEI 0–100) [Observed]": (geei_col, "YlGn", "GEEI"),
        "ความไม่แน่นอนของโมเดล [Predicted]": (unc_col, "Greys", "unc"),
    }
    if "pred_underutilized_prob" in df.columns:
        layer_defs["โอกาสเป็นที่ดินรกร้าง/ว่างเปล่า (0–1) [Predicted]"] = ("pred_underutilized_prob", "YlOrRd", "prob")

    c1, c2, c3 = st.columns([3, 1.3, 1.2])
    chosen_label = c1.selectbox("เลือกชั้นข้อมูลบนแผนที่ 500×500 ม.", list(layer_defs.keys()), key="clean_g500_layer")
    only_cand = c2.checkbox("แสดงเฉพาะช่องศักยภาพฟื้นฟู", value=False, key="clean_g500_cand")
    min_prio = c3.slider("กรอง Priority ขั้นต่ำ", 0, 80, 0, 5, key="clean_g500_prio")

    col_key, color_scale, unit = layer_defs[chosen_label]
    plot_df = cand_g.copy() if only_cand else df.copy()
    if min_prio > 0:
        plot_df = plot_df[plot_df["investment_priority_score"] >= min_prio]

    if plot_df.empty:
        st.info("ไม่มีช่องที่ตรงกับเงื่อนไขตัวกรอง ลองลดค่า Priority ขั้นต่ำลง")
    else:
        hover_cols: Dict[str, Any] = {
            "lst_mean_c": ":.1f",
            "pred_lst_c": ":.1f",
            geei_col: ":.1f",
            "sim_delta_lst_urban_park_c": ":.2f",
            "investment_priority_score": ":.1f",
            "pop_within_500m": ":,",
            "lat": False,
            "lon": False,
        }
        if "district" in plot_df.columns:
            plot_df["เขต"] = plot_df["district"].map(lambda d: DISTRICT_TH.get(d, d))
            hover_cols["เขต"] = True
        if "pred_land_cover" in plot_df.columns:
            plot_df["ประเภททำนาย"] = plot_df["pred_land_cover"].map(lambda c: LAND_COVER_TH.get(c, c))
            hover_cols["ประเภททำนาย"] = True

        fig_map = px.scatter_map(
            plot_df,
            lat="lat",
            lon="lon",
            color=col_key,
            color_continuous_scale=color_scale,
            zoom=11.0 if len(plot_df) < 1200 else 10.6,
            center={"lat": float(plot_df["lat"].mean()), "lon": float(plot_df["lon"].mean())},
            hover_name="cell_id",
            hover_data=hover_cols,
            labels={
                col_key: unit,
                "lst_mean_c": "LST จริง (°C)",
                "pred_lst_c": "LST ทำนาย (°C)",
                geei_col: "GEEI",
                "sim_delta_lst_urban_park_c": "จำลอง ΔLST (°C)",
                "investment_priority_score": "Priority",
                "pop_within_500m": "ประชากร 500 ม.",
            },
            map_style="carto-positron",
        )
        fig_map.update_traces(marker=dict(size=10 if len(plot_df) < 1200 else 9, opacity=0.85))
        fig_map.update_layout(
            height=540,
            margin=dict(l=0, r=0, t=8, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Sans Thai, sans-serif", color=INK),
        )
        st.plotly_chart(fig_map, width="stretch")

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    col_d, col_t = st.columns([1.0, 2.0])

    with col_d:
        st.subheader("สรุปและส่งออกข้อมูล 500×500 ม.")
        if is_eastern_bkk and "district" in df.columns:
            by_d = (
                df.groupby("district")
                .agg(
                    จำนวนช่อง=("cell_id", "count"),
                    ศักยภาพ=("is_candidate_underutilized", "sum"),
                    LSTเฉลี่ย=("lst_mean_c", "mean"),
                    GEEIเฉลี่ย=(geei_col, "mean"),
                    จำลองลดร้อน=("sim_delta_lst_urban_park_c", "mean"),
                )
                .round(2)
                .reset_index()
            )
            by_d["district"] = by_d["district"].map(lambda d: DISTRICT_TH.get(d, d))
            by_d.columns = ["เขต", "ช่อง", "ศักยภาพ", "LST (°C)", "GEEI", "ΔLST (°C)"]
            st.dataframe(by_d, width="stretch", hide_index=True)
        else:
            st.markdown(
                f"""
                <div class="editorial-card-muted">
                    <strong>พื้นที่:</strong> {title_place}<br>
                    <strong>ระบบพิกัด:</strong> <code>{summary.get('utm_crs', 'UTM')}</code> (500×500 ม. จริง)<br>
                    <strong>LST เฉลี่ย:</strong> {df['lst_mean_c'].mean():.2f} °C<br>
                    <strong>คาดการณ์ลดร้อนเฉลี่ย:</strong> {df['sim_delta_lst_urban_park_c'].mean():.2f} °C
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.download_button(
            f"ดาวน์โหลดผลทำนาย 500×500 ม. ({len(df):,} ช่อง, CSV)",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{title_place}_500m_predictions.csv",
            mime="text/csv",
            width="stretch",
        )

    with col_t:
        st.subheader(f"20 พิกัดเร่งด่วนระดับ 500×500 ม. ({title_place})")
        short_cols = [
            "cell_id", "lat", "lon", "lst_mean_c", geei_col,
            "sim_delta_lst_urban_park_c", "pop_within_500m", "investment_priority_score"
        ]
        if "district" in cand_g.columns:
            short_cols.insert(1, "district")
        top20 = cand_g.sort_values("investment_priority_score", ascending=False)[short_cols].head(20).copy()
        if "district" in top20.columns:
            top20["district"] = top20["district"].map(lambda d: DISTRICT_TH.get(d, d))
            top20.columns = ["รหัสช่อง", "เขต", "Lat", "Lon", "LST (°C)", "GEEI", "จำลอง ΔLST (°C)", "ประชากร 500 ม.", "Priority"]
        else:
            top20.columns = ["รหัสช่อง", "Lat", "Lon", "LST (°C)", "GEEI", "จำลอง ΔLST (°C)", "ประชากร 500 ม.", "Priority"]
        st.dataframe(top20, width="stretch", hide_index=True, height=340)


def render_view_500m_map(selected_districts: List[str], target_scope: str) -> None:
    _, _, _, _, grid500_df, grid500_sum, _, _ = load_v6_artifacts()

    render_page_header(
        eyebrow="02 / HIGH-RESOLUTION 500M × 500M • ALL 77 PROVINCES SUPPORTED",
        title="เจาะลึกแผนที่ทำนายระดับ 500×500 เมตร (เลือกจังหวัดใดก็ได้ทั่วไทย)",
        lead=(
            "คำนวณทุกช่อง 0.25 ตร.กม. จาก Sentinel-2 L2A, Landsat 8/9 Thermal LST, ESA WorldCover 10 ม. และ Copernicus DEM "
            "รองรับทั้งพื้นที่ศึกษากรุงเทพฯ ตะวันออก (2,150 ช่อง) และสแกนสดสำหรับทุกจังหวัดทั้ง 77 จังหวัด"
        ),
        show_epistemic_pills=True,
    )

    if target_scope == "กรุงเทพฯ ตะวันออก (ชุดวิจัยหลัก 2,150 ช่อง)":
        if grid500_df.empty:
            _missing_data_notice()
            return
        gf = grid500_df[grid500_df["district"].isin(selected_districts)].copy()
        if gf.empty:
            st.info("กรุณาเลือกอย่างน้อย 1 เขตจากแถบด้านซ้าย")
            return
        _render_generic_500m_grid(gf, grid500_sum, "กรุงเทพฯ ตะวันออก", is_eastern_bkk=True)
        return

    # Any of the 77 provinces
    cached_df, cached_sum = get_cached_province_500m(target_scope)
    if cached_df is not None and not cached_df.empty:
        col_info, col_btn = st.columns([3.5, 1.2])
        col_info.caption(f"โหลดผลสแกนดาวเทียมจริง 500×500 ม. ของจังหวัด{target_scope} จากแคช ({len(cached_df):,} ช่อง)")
        if col_btn.button("สแกนอัปเดตใหม่จากดาวเทียม", key="rescan_prov_btn"):
            with st.status(f"กำลังดึงภาพดาวเทียมจริง 500×500 ม. สำหรับจังหวัด{target_scope}...", expanded=True) as status:
                try:
                    cached_df, cached_sum = run_province_500m_scan(
                        target_scope, force_refresh=True, progress_cb=lambda m: st.write(m)
                    )
                    status.update(label=f"สแกนจังหวัด{target_scope} เสร็จสมบูรณ์!", state="complete")
                except Exception as exc:
                    status.update(label="เกิดข้อผิดพลาดระหว่างดึงข้อมูลดาวเทียม", state="error")
                    st.error(str(exc))
                    return
        _render_generic_500m_grid(cached_df, cached_sum or {}, f"จ.{target_scope}", is_eastern_bkk=False)
    else:
        cached_list = list_cached_500m_provinces()
        cached_note = f" (จังหวัดที่สแกนเก็บไว้แล้ว: {', '.join(cached_list)})" if cached_list else ""
        st.markdown(
            f"""
            <div class="editorial-card">
                <div class="eyebrow">ON-DEMAND 500M × 500M REAL SATELLITE SCAN</div>
                <h4 style="margin: 0.2rem 0 0.5rem 0;">ยังไม่มีแคช 500×500 ม. สำหรับจังหวัด{target_scope}</h4>
                <p style="font-size: 0.88rem; color: #52525B; margin-bottom: 0.4rem;">
                    กดปุ่มด้านล่างเพื่อดึงภาพจริงจาก ESA WorldCover 10m, Sentinel-2 L2A, Landsat 8/9 LST และ Copernicus DEM
                    รอบเขตเมืองจังหวัด{target_scope} (~13×13 กม. ≈ 676 ช่อง) พร้อมรัน Spatial GroupKFold ใช้เวลาประมาณ 25–40 วินาที
                    และบันทึกแคชไว้เปิดดูได้ทันทีในครั้งถัดไป{cached_note}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"สแกนดาวเทียมจริง 500×500 ม. สำหรับจังหวัด{target_scope}", type="primary", key="scan_new_prov_btn"):
            with st.status(f"กำลังดึงข้อมูลดาวเทียมจริง 500×500 ม. จังหวัด{target_scope}...", expanded=True) as status:
                try:
                    new_df, new_sum = run_province_500m_scan(
                        target_scope, progress_cb=lambda m: st.write(m)
                    )
                    status.update(label=f"สแกนจังหวัด{target_scope} เสร็จสมบูรณ์ ({len(new_df):,} ช่อง)", state="complete")
                    st.rerun()
                except Exception as exc:
                    status.update(label="ไม่สามารถดึงข้อมูลได้", state="error")
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# VIEW 03 — Module E: Prescriptive Planting Optimizer (Cooling Spillover + Carbon)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="กำลังคำนวณเครือข่ายจุดปลูกที่คุ้มค่าสูงสุด (Submodular Spatial Optimizer)...")
def _run_cached_optimizer(area_key: str, k_sites: int, carbon_weight: float):
    if area_key == "กรุงเทพฯ ตะวันออก (500×500 ม.)":
        df = pd.read_csv(ROOT / "data" / "eastern_bangkok_500m_predictions.csv")
        return optimize_planting_network(df, k_sites=k_sites, carbon_weight=carbon_weight, scale="500m", run_benchmarks=True)
    if area_key == "ทั่วประเทศไทย 77 จังหวัด (5×5 กม.)":
        df = pd.read_csv(ROOT / "data" / "thailand_v6_national_predictions.csv")
        return optimize_planting_network(df, k_sites=k_sites, carbon_weight=carbon_weight, scale="5km", run_benchmarks=True)
    # Cached 500m province
    cdf, _ = get_cached_province_500m(area_key.replace("จ.", "").replace(" (500×500 ม.)", "").strip())
    if cdf is None or cdf.empty:
        return pd.DataFrame(), [], {}
    return optimize_planting_network(cdf, k_sites=k_sites, carbon_weight=carbon_weight, scale="500m", run_benchmarks=True)


def render_view_planting_optimizer() -> None:
    render_page_header(
        eyebrow="03 / MODULE E • PRESCRIPTIVE SPATIAL PLANTING OPTIMIZER (SUBMODULAR AI)",
        title="แนะนำพิกัดเหมาะสมทางกายภาพเพื่อลดร้อนวงกว้างและกักเก็บคาร์บอนสูงสุด",
        lead=(
            "คัดกรองความเหมาะสมทางกายภาพจาก ESA WorldCover 10 ม. + ความชื้น NDMI + ความลาดชัน DEM "
            "แล้วจัดเครือข่ายจุดปลูกด้วย Submodular Lazy-Greedy Optimizer เพื่อลดการซ้อนทับของรัศมีความเย็นและเพิ่มคาร์บอน (IPCC / อบก. T-VER) "
            "— ทั้งนี้ยังไม่รวมการตรวจกรรมสิทธิ์ที่ดินและสภาพดินภาคสนาม"
        ),
        show_epistemic_pills=True,
    )

    cached_provs = list_cached_500m_provinces()
    area_opts = ["กรุงเทพฯ ตะวันออก (500×500 ม.)"] + [f"จ.{p} (500×500 ม.)" for p in cached_provs] + ["ทั่วประเทศไทย 77 จังหวัด (5×5 กม.)"]

    c1, c2, c3 = st.columns([2.0, 1.2, 1.8])
    area_key = c1.selectbox("เลือกพื้นที่เป้าหมายในการวางแผนปลูก", area_opts, index=0, key="opt_area_key")
    is_nat = area_key.startswith("ทั่วประเทศไทย")
    k_sites = c2.slider("จำนวนจุดปลูก (K จุด)", min_value=5, max_value=50 if is_nat else 35, value=30 if is_nat else 20, step=5, key="opt_k_sites")
    lam_c = c3.slider(
        "น้ำหนักเป้าหมาย (0 = ลดร้อนวงกว้างสูงสุด ↔ 1 = กักเก็บคาร์บอนสูงสุด)",
        min_value=0.0,
        max_value=1.0,
        value=0.35,
        step=0.05,
        key="opt_lam_c",
    )

    enr_df, sel_idx, opt_sum = _run_cached_optimizer(area_key, int(k_sites), float(lam_c))
    if enr_df.empty or not opt_sum:
        st.info("ไม่พบข้อมูลพื้นที่ที่เลือก กรุณาสแกน 500×500 ม. จากหน้า 02 ก่อน")
        return

    op = opt_sum["optimal_portfolio"]
    gains = opt_sum.get("gains_pct", {})
    area_unit_km2 = op["total_cooled_cells"] * (25.0 if is_nat else 0.25)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "ผ่านเกณฑ์กายภาพดาวเทียม 100%",
        f"{op['n_actually_plantable']} จุด ({opt_sum['total_plantable_area_ha'] * 6.25:,.0f} ไร่)",
        f"~{opt_sum['total_est_trees']:,} ต้น • รอตรวจสิทธิ์/หน้างาน",
    )
    k2.metric(
        "รัศมีลดร้อนแผ่วงกว้าง (≥0.1°C)",
        f"{area_unit_km2:,.1f} ตร.กม.",
        f"ประชากรโดยประมาณ ~{op['total_cooled_residents']:,} คน (ไม่นับซ้ำกริด)",
    )
    k3.metric(
        "กักเก็บคาร์บอน (IPCC/อบก.)",
        f"{op['total_carbon_tco2_yr']:,.1f} tCO₂e/ปี",
        f"สะสม 20 ปี ~{op['total_carbon_20yr_tco2']:,.0f} tCO₂e",
    )
    k4.metric(
        "เหนือกว่าวิธีเลือกจุดร้อนสุด",
        f"{gains.get('cooling_vs_highest_lst_pct', 0):+.1f}%",
        f"{gains.get('cooling_vs_naive_topk_pct', 0):+.1f}% เทียบ Naive Top-K",
    )

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    # Map: Cooling Spillover Plume + Selected Optimal Planting Sites
    plume_df = enr_df[enr_df["network_cooling_plume_c"] >= 0.05].copy()
    sites_df = enr_df[enr_df["is_optimal_planting_site"]].sort_values("optimal_plant_rank").copy()

    col_map, col_bench = st.columns([1.45, 1.0])
    with col_map:
        st.subheader("แผนที่จุดปลูกที่แนะนำและรัศมีความเย็นแผ่ออกรอบข้าง [Simulated]")
        fig_m = go.Figure()
        if not plume_df.empty:
            fig_m.add_trace(
                go.Scattermap(
                    lat=plume_df["lat"],
                    lon=plume_df["lon"],
                    mode="markers",
                    name="รัศมีความเย็นแผ่รอบข้าง (°C)",
                    marker=dict(
                        size=7 if is_nat else 11,
                        color=plume_df["network_cooling_plume_c"],
                        colorscale="GnBu",
                        cmin=0.05,
                        cmax=max(1.5, float(plume_df["network_cooling_plume_c"].max())),
                        opacity=0.68,
                        colorbar=dict(title="ΔT แผ่ (°C)", thickness=12, len=0.72),
                    ),
                    text=[
                        f"{r.cell_id}<br>รัศมีความเย็น: -{r.network_cooling_plume_c:.2f} °C<br>ปลูกได้จริง: {r.plantable_area_rai:.1f} ไร่"
                        for r in plume_df.itertuples(index=False)
                    ],
                    hoverinfo="text",
                )
            )
        fig_m.add_trace(
            go.Scattermap(
                lat=sites_df["lat"],
                lon=sites_df["lon"],
                mode="markers+text",
                name=f"พิกัดแนะนำให้ปลูก (#1–#{len(sites_df)})",
                marker=dict(size=13, color=PINE, opacity=0.98),
                text=[f"#{r.optimal_plant_rank}" for r in sites_df.itertuples(index=False)],
                textposition="top center",
                textfont=dict(size=10, color=INK),
                hovertext=[
                    f"<b>อันดับ #{r.optimal_plant_rank} — {r.cell_id}</b><br>"
                    f"รูปแบบปลูก: {r.planting_typology_th}<br>"
                    f"พื้นที่ปลูกได้จริง: {r.plantable_area_rai:,.1f} ไร่ (~{r.est_trees_capacity:,} ต้น)<br>"
                    f"ลดร้อนในจุด: -{r.effective_local_cooling_c:.2f} °C (รัศมี L={r.cooling_decay_length_m:,.0f} ม.)<br>"
                    f"คาร์บอน: {r.carbon_seq_tco2_yr:,.1f} tCO₂e/ปี<br>"
                    f"ประชากรในรัศมี: {r.spillover_beneficiary_pop:,} คน"
                    for r in sites_df.itertuples(index=False)
                ],
                hoverinfo="text",
            )
        )
        fig_m.update_layout(
            map=dict(
                style="carto-positron",
                center=dict(lat=float(sites_df["lat"].mean()), lon=float(sites_df["lon"].mean())),
                zoom=5.2 if is_nat else 10.7,
            ),
            height=500,
            margin=dict(l=0, r=0, t=8, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Sans Thai, sans-serif", color=INK),
        )
        st.plotly_chart(fig_m, width="stretch")

    with col_bench:
        st.subheader("เทียบประสิทธิภาพเครือข่ายกับ 4 วิธีเดิม")
        bdf = pd.DataFrame(opt_sum.get("benchmark_comparison", []))
        if not bdf.empty:
            short_lbl = {
                "Module E: Submodular Spatial Optimizer (Proposed)": "Module E (Submodular AI)",
                "Naive Top-K Independent (No Overlap Penalty)": "Naive Top-K (ไม่กันซ้อนทับ)",
                "Highest-LST First (No Plantability Check)": "เลือกจุดร้อนสุด (ไม่เช็กปลูกได้)",
                "Lowest-NDVI First (No Plantability Check)": "เลือก NDVI ต่ำสุด (ไม่เช็กปลูกได้)",
                "Random Plantable Sites (30-seed mean)": "สุ่มจุดปลูกได้ (Random)",
            }
            bdf["วิธี"] = bdf["Strategy"].map(lambda s: short_lbl.get(s, s))
            bdf_s = bdf.sort_values("network_cooling_impact_uhi_weighted", ascending=True)
            bar_cols = [PINE if "Module E" in s else "#9CA3AF" for s in bdf_s["วิธี"]]
            fig_b = go.Figure(
                go.Bar(
                    x=bdf_s["network_cooling_impact_uhi_weighted"],
                    y=bdf_s["วิธี"],
                    orientation="h",
                    marker_color=bar_cols,
                    text=[f"{v:,.0f} ({p:.0f}% ปลูกได้)" for v, p in zip(bdf_s["network_cooling_impact_uhi_weighted"], bdf_s["plantable_compliance_pct"])],
                    textposition="outside",
                )
            )
            fig_b.update_layout(
                title="ผลลดร้อนวงกว้างรวมทั้งเครือข่าย (UHI-Weighted Spillover)",
                xaxis_title="Network Cooling Impact (ยิ่งสูงยิ่งลดร้อนวงกว้าง)",
            )
            apply_editorial_plotly(fig_b, height=300)
            st.plotly_chart(fig_b, width="stretch")

            comp_tbl = bdf[["วิธี", "plantable_compliance_pct", "total_cooled_cells", "total_carbon_tco2_yr"]].copy()
            comp_tbl.columns = ["กลยุทธ์", "ผ่านเกณฑ์กายภาพ (%)", "ช่องที่เย็นลง", "คาร์บอน (tCO₂e/ปี)"]
            st.dataframe(comp_tbl, width="stretch", hide_index=True)

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    st.subheader(f"รายการพิกัดแนะนำ อันดับ #1 – #{len(sites_df)} (ผ่านเกณฑ์กายภาพจากดาวเทียม 100% • รอตรวจสิทธิ์/หน้างาน)")
    disp_cols = [
        "optimal_plant_rank", "cell_id", "lat", "lon", "planting_typology_th",
        "plantable_area_rai", "est_trees_capacity", "effective_local_cooling_c",
        "cooling_decay_length_m", "spillover_beneficiary_pop", "carbon_seq_tco2_yr", "plantability_score"
    ]
    if "province_th" in sites_df.columns:
        disp_cols.insert(2, "province_th")
    elif "district" in sites_df.columns:
        sites_df["เขต"] = sites_df["district"].map(lambda d: DISTRICT_TH.get(d, d))
        disp_cols.insert(2, "เขต")

    show_s = sites_df[disp_cols].copy()
    rename_map = {
        "optimal_plant_rank": "อันดับ",
        "cell_id": "รหัสช่อง",
        "province_th": "จังหวัด",
        "lat": "Lat",
        "lon": "Lon",
        "planting_typology_th": "รูปแบบการปลูกที่เหมาะสม",
        "plantable_area_rai": "พื้นที่เหมาะสม (ไร่)",
        "est_trees_capacity": "ต้นไม้ (~ต้น)",
        "effective_local_cooling_c": "ลดร้อนจุดปลูก (°C)",
        "cooling_decay_length_m": "รัศมีเย็น L (ม.)",
        "spillover_beneficiary_pop": "ประชากรในรัศมี (ไม่ซ้ำกริด)",
        "carbon_seq_tco2_yr": "คาร์บอน (tCO₂e/ปี)",
        "plantability_score": "คะแนนความเหมาะสม",
    }
    show_s = show_s.rename(columns=rename_map)
    st.dataframe(show_s, width="stretch", hide_index=True, height=340)

    c_dl, c_math = st.columns([1.2, 2.5])
    c_dl.download_button(
        f"ดาวน์โหลดแผนจุดปลูก {len(sites_df)} พิกัด (CSV)",
        data=sites_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"optimal_planting_plan_K{len(sites_df)}.csv",
        mime="text/csv",
        width="stretch",
    )
    with c_math.expander("ดูสูตรคณิตศาสตร์และทฤษฎีเบื้องหลัง (Plantability + Doick 2014 + TGO Carbon + Nemhauser 1978)"):
        st.latex(r"A_{\text{plant}, i} = A_{\text{cell}} \cdot \text{clip}\!\left(0.85\,\text{Grass}_i + 0.25\,\text{Crop}^{\text{fringe}}_i + 0.08\,\text{Built}_{<85\%, i}\right) \cdot \mathbb{I}(\text{Water}_i < 35\% \wedge \text{Tree}_i < 60\%)")
        st.latex(r"\Delta T_{i \to j} = \Delta T_{0,i}\,\eta_{\text{plant},i}\,\exp\!\left(-\frac{d_{ij}}{L_i}\right), \qquad \Delta T_j(S) = \Delta T_{\max}\left(1 - \prod_{i \in S}\left(1 - \frac{\Delta T_{i \to j}}{\Delta T_{\max}}\right)\right)")
        st.latex(r"\Delta C_i = 0.85 \cdot A_{\text{plant}, i} \cdot s_i \cdot r_{\text{CO}_2,\text{type}} \quad [\text{tCO}_2\text{e/yr}], \qquad \max_{|S|=K} F(S) = (1-\lambda_C)\,\widehat{\text{CoolNet}}(S) + \lambda_C\,\widehat{C}(S)")
        st.caption(
            "อ้างอิง: Doick, Peace & Hutchings (2014), Science of the Total Environment (DOI: 10.1016/j.scitotenv.2014.06.048); "
            "IPCC AFOLU & TGO T-VER-S-TOOL-01-01 (3.5–13.0 tCO₂e/ha/yr); "
            "Nemhauser, Wolsey & Fisher (1978), Mathematical Programming (DOI: 10.1007/BF01588971) — รับประกัน (1 - 1/e) ≈ 63.2% optimality bound."
        )


# ---------------------------------------------------------------------------
# VIEW 04 — Module F: All-Thailand Forest Encroachment Early-Warning (77 Prov.)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="กำลังโหลดข้อมูลตรวจจับการรุกพื้นที่ป่าทั่วประเทศไทย...")
def _load_forest_encroachment_data() -> Tuple[pd.DataFrame, Dict]:
    csv_p = ROOT / "data" / "thailand_forest_encroachment_national.csv"
    json_p = ROOT / "data" / "thailand_forest_encroachment_summary.json"
    df = pd.read_csv(csv_p) if csv_p.exists() else pd.DataFrame()
    sm = json.loads(json_p.read_text(encoding="utf-8")) if json_p.exists() else {}
    return df, sm


def render_view_forest_encroachment(
    selected_regions: List[str], selected_provinces: List[str]
) -> None:
    fdf_all, fsum = _load_forest_encroachment_data()

    render_page_header(
        eyebrow="04 / MODULE F • ALL-THAILAND FOREST ENCROACHMENT SCREENING (2020–2025)",
        title="ระบบตรวจจับและแจ้งเตือนความเสี่ยงรุกพื้นที่ป่าทั่วประเทศไทย (77 จังหวัด)",
        lead=(
            "วิเคราะห์การเปลี่ยนแปลงเรือนยอดป่าจริง 4–5 ปี (ฐาน 2020–2021 เทียบ 2024–2025) จาก MODIS 500 ม. ฤดูฝน "
            "(ตัดผลป่าผลัดใบหน้าแล้ง) + การพุ่งขึ้นของอุณหภูมิหลังหักสภาพอากาศ + MODIS Burned Area / Active Fire + Isolation Forest"
        ),
        show_epistemic_pills=True,
    )

    if fdf_all.empty:
        st.markdown(
            '<div class="editorial-card-muted">ยังไม่มีไฟล์ผลตรวจจับการรุกป่า กรุณารัน '
            '<code>scripts/detect_forest_encroachment_thailand.py</code> ก่อน</div>',
            unsafe_allow_html=True,
        )
        return

    ff = fdf_all[fdf_all["is_monitored_forest"].astype(bool)].copy()
    ff = ff[ff["region_th"].isin(selected_regions)]
    if selected_provinces:
        ff = ff[ff["province_th"].isin(selected_provinces)]

    if ff.empty:
        st.info("ไม่พบพื้นที่ป่าที่เข้าเกณฑ์ติดตาม (≥25% Tree Cover) ในภูมิภาค/จังหวัดที่เลือก")
        return

    crit_cnt = int((ff["encroachment_tier"] == "Critical Alert").sum())
    high_cnt = int((ff["encroachment_tier"] == "High Watch").sum())
    burn_cnt = int((ff["burn_months_23_25"] > 0).sum())
    fire_cnt = int((ff["fire_detections_24_25"] > 0).sum())
    alert_sub = ff[ff["encroachment_risk_score"] >= 50.0]
    dist_rai = int(alert_sub["est_disturbed_forest_rai"].sum())
    carb_risk = int(alert_sub["est_carbon_at_risk_tco2"].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("พื้นที่ป่าที่ติดตาม (≥25% Tree)", f"{len(ff):,} ช่อง", f"~{len(ff) * 25:,} ตร.กม. • {ff['province_th'].nunique()} จังหวัด")
    k2.metric("จุดแจ้งเตือนเร่งด่วน (Critical / High)", f"{crit_cnt:,} / {high_cnt:,}", "Critical ≥70 • High Watch 50–69")
    k3.metric("ป่ารบกวน/เสี่ยงถูกถาง (Crit+High)", f"{dist_rai:,} ไร่", f"คาร์บอนเสี่ยง ~{carb_risk:,} tCO₂e")
    k4.metric("ป่าพบร่องรอยเผา/ไฟป่า (2023–25)", f"{burn_cnt:,} ช่องเผา", f"จุดความร้อน Active Fire {fire_cnt:,} ช่อง")

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    layer_defs = {
        "คะแนนความเสี่ยงรุกพื้นที่ป่า (Encroachment Risk 0–100) [Multi-Sensor]": ("encroachment_risk_score", "YlOrRd", "Risk"),
        "การลดลงของเรือนยอดฤดูฝน (ΔNDVI Wet 2020→2024) [Observed]": ("delta_ndvi_wet", "RdYlGn", "ΔNDVI"),
        "อุณหภูมิพุ่งขึ้นหลังหักอากาศรายภาค (Detrended ΔLST °C) [Observed]": ("delta_lst_detrended_c", "RdBu_r", "ΔLST °C"),
        "จำนวนเดือนที่พบร่องรอยเผาไหม้ (MODIS Burned Area 23–25) [Observed]": ("burn_months_23_25", "YlOrRd", "เดือน"),
    }

    c1, c2, c3 = st.columns([3.0, 1.4, 1.2])
    chosen_layer = c1.selectbox("เลือกชั้นข้อมูลตรวจจับรุกพื้นที่ป่า", list(layer_defs.keys()), key="for_layer_pick")
    only_alert = c2.checkbox("แสดงเฉพาะจุดแจ้งเตือน (Risk ≥ 50)", value=False, key="for_only_alert")
    min_risk = c3.slider("กรองคะแนนความเสี่ยงขั้นต่ำ", 0, 80, 30, 5, key="for_min_risk")

    col_key, cscale, unit = layer_defs[chosen_layer]
    plot_f = ff.copy()
    if only_alert:
        plot_f = plot_f[plot_f["encroachment_risk_score"] >= 50.0]
    elif min_risk > 0:
        plot_f = plot_f[plot_f["encroachment_risk_score"] >= min_risk]

    if plot_f.empty:
        st.info("ไม่พบจุดเสี่ยงตามระดับตัวกรองที่เลือก ลองลดคะแนนความเสี่ยงขั้นต่ำลง")
    else:
        n_pts = len(plot_f)
        msz = 5 if n_pts > 5000 else (7 if n_pts > 1500 else 9)
        zlvl = 5.1 if n_pts > 4000 else (6.2 if n_pts > 1000 else 7.4)
        fig_f = px.scatter_map(
            plot_f,
            lat="lat",
            lon="lon",
            color=col_key,
            color_continuous_scale=cscale,
            zoom=zlvl,
            center={"lat": float(plot_f["lat"].mean()), "lon": float(plot_f["lon"].mean())},
            hover_name="cell_id",
            hover_data={
                "province_th": True,
                "forest_complex_th": True,
                "encroachment_risk_score": ":.1f",
                "delta_ndvi_wet": ":+.3f",
                "delta_lst_detrended_c": ":+.2f",
                "burn_months_23_25": True,
                "fire_detections_24_25": True,
                "est_disturbed_forest_rai": ":,.0f",
                "primary_driver_th": True,
                "lat": False,
                "lon": False,
            },
            labels={
                col_key: unit,
                "province_th": "จังหวัด",
                "forest_complex_th": "กลุ่มป่า/ลุ่มน้ำ",
                "encroachment_risk_score": "Risk (0–100)",
                "delta_ndvi_wet": "ΔNDVI ฤดูฝน",
                "delta_lst_detrended_c": "ΔLST ปรับอากาศ (°C)",
                "burn_months_23_25": "เดือนเผา (23–25)",
                "fire_detections_24_25": "จุดไฟป่า",
                "est_disturbed_forest_rai": "พื้นที่รบกวน (ไร่)",
                "primary_driver_th": "สัญญาณหลัก",
            },
            map_style="carto-positron",
        )
        fig_f.update_traces(marker=dict(size=msz, opacity=0.84))
        fig_f.update_layout(
            height=580,
            margin=dict(l=0, r=0, t=8, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Sans Thai, sans-serif", color=INK),
        )
        st.plotly_chart(fig_f, width="stretch")

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    col_p, col_h = st.columns([1.05, 1.95])

    with col_p:
        st.subheader("อันดับจังหวัดเสี่ยงรุกพื้นที่ป่า")
        ptbl = (
            ff.groupby(["province_th", "region_th"], as_index=False)
            .agg(
                ช่องป่า=("cell_id", "count"),
                Critical=("encroachment_tier", lambda s: int((s == "Critical Alert").sum())),
                High=("encroachment_tier", lambda s: int((s == "High Watch").sum())),
                เผา=("burn_months_23_25", lambda s: int((s > 0).sum())),
                รบกวนไร่=("est_disturbed_forest_rai", "sum"),
            )
            .sort_values(["Critical", "High", "รบกวนไร่"], ascending=False)
        )
        ptbl.columns = ["จังหวัด", "ภูมิภาค", "ช่องป่า", "Critical", "High", "ช่องเผา", "รบกวน (~ไร่)"]
        st.dataframe(ptbl, width="stretch", hide_index=True, height=380)

        st.download_button(
            "ดาวน์โหลดฐานข้อมูลตรวจจับรุกป่าทั่วไทย (CSV)",
            data=ff.to_csv(index=False).encode("utf-8-sig"),
            file_name="thailand_forest_encroachment_alerts.csv",
            mime="text/csv",
            width="stretch",
        )

    with col_h:
        st.subheader("25 พิกัดแจ้งเตือนเร่งด่วนสูงสุด (Ranger Patrol Shortlist)")
        top_h = ff.sort_values("encroachment_risk_score", ascending=False).head(25).copy()
        show_h = top_h[
            [
                "cell_id", "province_th", "forest_complex_th", "lat", "lon",
                "encroachment_risk_score", "delta_ndvi_wet", "delta_lst_detrended_c",
                "burn_months_23_25", "est_disturbed_forest_rai", "primary_driver_th"
            ]
        ].copy()
        show_h.columns = [
            "รหัสช่อง", "จังหวัด", "กลุ่มป่า", "Lat", "Lon",
            "Risk", "ΔNDVI ฝน", "ΔLST (°C)", "เดือนเผา", "รบกวน (ไร่)", "สัญญาณตรวจพบ"
        ]
        st.dataframe(show_h, width="stretch", hide_index=True, height=430)

    # On-demand 20m Sentinel-2 Same-Season Before/After Verifier
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    st.subheader("ซูมตรวจพิกัดแจ้งเตือนด้วย Sentinel-2 ก่อน–หลังแบบล็อกฤดูกาลเดียวกัน (Same-Season Match)")
    top_opts = ff.sort_values("encroachment_risk_score", ascending=False).head(40)
    col_pk, col_ss = st.columns([2.2, 1.3])
    pick_cell = col_pk.selectbox(
        "เลือกพิกัดแจ้งเตือนเพื่อดึงภาพ Sentinel-2 จริง (กรอบ 2×2 กม. ความละเอียด 20 ม.)",
        options=top_opts["cell_id"].tolist(),
        format_func=lambda cid: (
            f"{cid} — จ.{top_opts.loc[top_opts['cell_id']==cid, 'province_th'].iloc[0]} "
            f"| {top_opts.loc[top_opts['cell_id']==cid, 'forest_complex_th'].iloc[0]} "
            f"| Risk {top_opts.loc[top_opts['cell_id']==cid, 'encroachment_risk_score'].iloc[0]:.1f}"
        ),
        key="for_verify_pick",
    )
    season_opts = {
        "อัตโนมัติ (ล็อก พ.ย.–ธ.ค. / ภาคใต้ ก.พ.–เม.ย.)": "auto",
        "ปลายฝน–ต้นหนาว (พ.ย.–ธ.ค.)": "nov_dec",
        "ปลายฤดูฝน (ก.ย.–พ.ย.)": "sep_nov",
        "ฤดูแล้ง (ม.ค.–มี.ค.)": "jan_mar",
    }
    season_lbl = col_ss.selectbox("ล็อกเดือน/ฤดูกาลที่เปรียบเทียบ", list(season_opts.keys()), index=0, key="for_season_mode")
    sel_row = top_opts[top_opts["cell_id"] == pick_cell].iloc[0]

    if st.button("ดึงภาพ Sentinel-2 ล็อกฤดูเดียวกัน (2020–2021 vs 2025–2026) เพื่อยืนยันการถางป่า", type="primary", key="for_verify_btn"):
        with st.spinner(f"กำลังจับคู่ภาพ Sentinel-2 L2A ฤดูกาลเดียวกัน ณ ({sel_row['lat']:.4f}, {sel_row['lon']:.4f})..."):
            vres = verify_forest_hotspot_10m(
                float(sel_row["lat"]),
                float(sel_row["lon"]),
                half_m=1000.0,
                season_mode=season_opts[season_lbl],
            )
        if not vres.get("ok"):
            st.warning(vres.get("error", "ไม่สามารถดึงภาพ Sentinel-2 ได้"))
        else:
            cb = vres.get("class_breakdown_pct", {})
            st.markdown(
                f'<div class="editorial-card-muted"><strong>Same-Season Match:</strong> {vres.get("matched_season_label", "")} '
                f'&nbsp;•&nbsp; <strong>ความต่างวันในรอบปีเฉลี่ย (|ΔDOY|):</strong> {vres.get("mean_doy_gap_days", 0):.1f} วัน '
                f'&nbsp;•&nbsp; <strong>ค่ากลาง ΔNDVI ทั้งผืนป่า:</strong> <code>{vres.get("median_delta_ndvi", 0):+.3f}</code> '
                f'(ขาว/ครีม = ป่าคงที่, แดงเข้ม = จุดถูกเผา/แผ้วถางจริง, เขียว = ป่าฟื้นตัว)<br/>'
                f'<strong>สัดส่วนการเปลี่ยนแปลงในกรอบ 2×2 กม.:</strong> '
                f'ไฟป่า/เผารุนแรง <code>{cb.get("severe_burn_pct", 0):.1f}%</code> • '
                f'แผ้วถางเรือนยอด <code>{cb.get("canopy_clearing_pct", 0):.1f}%</code> • '
                f'เสื่อมโทรมปานกลาง <code>{cb.get("moderate_loss_pct", 0):.1f}%</code> • '
                f'ป่าคงที่ <code>{cb.get("stable_forest_pct", 0):.1f}%</code> • '
                f'ป่าฟื้นตัว <code>{cb.get("regrowth_pct", 0):.1f}%</code></div>',
                unsafe_allow_html=True,
            )
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("NDVI เฉลี่ย 2020–2021", f"{vres['mean_ndvi_base']:.3f}", f"{len(vres['baseline_scenes'])} ภาพฐาน")
            v2.metric("NDVI เฉลี่ย 2025–2026", f"{vres['mean_ndvi_recent']:.3f}", f"ΔNDVI {vres['mean_delta_ndvi']:+.3f}")
            v3.metric("dNBR (ตัวบ่งชี้ไฟป่า/เผาไหม้)", f"{vres.get('mean_dnbr', -vres['mean_delta_nbr']):+.3f}", f"P95 = {vres.get('p95_dnbr', 0):+.3f} • เผารุนแรง {vres.get('burn_rai', 0):,.1f} ไร่")
            v4.metric("พื้นที่เรือนยอดลด/เผารุนแรง", f"{vres['cleared_rai']:,.1f} ไร่", f"{vres['cleared_ha']:.2f} ha ({vres['cleared_pct_of_window']:.1f}%)")

            patches = vres.get("changed_patches", [])
            lons_ax = vres.get("grid_lons")
            lats_ax = vres.get("grid_lats")

            p1, p2, p3, p4 = st.columns(4)
            with p1:
                f1 = px.imshow(vres["ndvi_base"], x=lons_ax, y=lats_ax, color_continuous_scale="YlGn", zmin=0.0, zmax=0.9, title="1. Baseline NDVI (2020–2021)")
                f1.update_layout(height=300, margin=dict(l=4, r=4, t=34, b=4))
                st.plotly_chart(f1, width="stretch")
            with p2:
                f2 = px.imshow(vres["ndvi_recent"], x=lons_ax, y=lats_ax, color_continuous_scale="YlGn", zmin=0.0, zmax=0.9, title="2. Recent NDVI (2025–2026)")
                f2.update_layout(height=300, margin=dict(l=4, r=4, t=34, b=4))
                st.plotly_chart(f2, width="stretch")
            with p3:
                f3 = px.imshow(
                    vres["delta_ndvi"],
                    x=lons_ax,
                    y=lats_ax,
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0.0,
                    zmin=-0.45,
                    zmax=0.45,
                    title="3. ΔNDVI (ครีม=คงที่, แดง=ถาง/เผา)",
                )
                if patches:
                    f3.add_trace(go.Scatter(
                        x=[p["lon"] for p in patches],
                        y=[p["lat"] for p in patches],
                        mode="markers+text",
                        text=[f"#{p['patch_id']}" for p in patches],
                        textposition="top center",
                        marker=dict(size=9, color="#18181B", line=dict(width=1.5, color="#FFFFFF")),
                        textfont=dict(size=10, color="#18181B"),
                        hovertext=[f"#{p['patch_id']}: {p['change_type_th']}<br>{p['area_rai']} ไร่ | {p['summary_th']}" for p in patches],
                        hoverinfo="text",
                        showlegend=False,
                    ))
                f3.update_layout(height=300, margin=dict(l=4, r=4, t=34, b=4))
                st.plotly_chart(f3, width="stretch")
            with p4:
                f4 = px.imshow(
                    vres.get("dnbr", -vres["delta_nbr"]),
                    x=lons_ax,
                    y=lats_ax,
                    color_continuous_scale="RdYlBu_r",
                    color_continuous_midpoint=0.0,
                    zmin=-0.30,
                    zmax=0.55,
                    title="4. dNBR ไฟป่า/รอยเผา (แดง=เผาไหม้)",
                )
                if patches:
                    f4.add_trace(go.Scatter(
                        x=[p["lon"] for p in patches],
                        y=[p["lat"] for p in patches],
                        mode="markers+text",
                        text=[f"#{p['patch_id']}" for p in patches],
                        textposition="top center",
                        marker=dict(size=9, color="#18181B", line=dict(width=1.5, color="#FFFFFF")),
                        textfont=dict(size=10, color="#18181B"),
                        hovertext=[f"#{p['patch_id']}: {p['change_type_th']}<br>{p['area_rai']} ไร่ | {p['summary_th']}" for p in patches],
                        hoverinfo="text",
                        showlegend=False,
                    ))
                f4.update_layout(height=300, margin=dict(l=4, r=4, t=34, b=4))
                st.plotly_chart(f4, width="stretch")

            if patches:
                st.markdown("**สรุปจุดย่อยที่เปลี่ยนแปลงชัดเจนภายในกรอบ 2×2 กม. (จุดไหนเปลี่ยนแปลงไปยังไง)**")
                p_df = pd.DataFrame([
                    {
                        "จุดที่": f"#{p['patch_id']}",
                        "ประเภทการเปลี่ยนแปลง": p["change_type_th"],
                        "พิกัด (Lat, Lon)": f"{p['lat']:.5f}, {p['lon']:.5f}",
                        "ขนาดพื้นที่ (ไร่)": p["area_rai"],
                        "NDVI ก่อน": p["ndvi_base"],
                        "NDVI หลัง": p["ndvi_recent"],
                        "ΔNDVI": f"{p['delta_ndvi']:+.3f}",
                        "dNBR (ไฟป่า)": f"{p['dnbr']:+.3f}",
                        "รายละเอียดการเปลี่ยนแปลง": p["summary_th"],
                    }
                    for p in patches
                ])
                st.dataframe(p_df, width="stretch", hide_index=True)

            st.caption(
                f"ภาพฐาน: {', '.join(vres['baseline_scenes'])} | ภาพล่าสุด: {', '.join(vres['recent_scenes'])} "
                f"(ระบบพิกัด {vres['utm_crs']})"
            )

    st.markdown(
        '<div class="editorial-card-muted"><strong>หมายเหตุด้านกฎหมายและวิชาการ:</strong> ผลลัพธ์นี้เป็นระบบคัดกรองเตือนภัยล่วงหน้าจากดาวเทียม '
        'เพื่อช่วยเจ้าหน้าที่กรมป่าไม้และกรมอุทยานฯ จัดลำดับการลงตรวจพื้นที่ การเปลี่ยนแปลงของเรือนยอดอาจเกิดได้ทั้งจากการรุกพื้นที่ป่า ไฟป่าธรรมชาติ '
        'ดินถล่ม หรือการตัดรอบสวนไม้เศรษฐกิจที่ได้รับอนุญาต ต้องซ้อนทับแนวเขตป่าตามกฎหมายและตรวจสอบภาคสนามก่อนดำเนินการทางกฎหมายเสมอ</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# VIEW 05 — Site Inspector & Multi-Temporal Time Series (141 Real Sites)
# ---------------------------------------------------------------------------
def render_view_parcel_inspector(selected_districts: List[str]) -> None:
    scored_df, ts_df, _, _, _, _, _, _ = load_v6_artifacts()

    render_page_header(
        eyebrow="05 / MULTI-TEMPORAL SITE DIAGNOSTICS (2023–2026)",
        title="เจาะลึกพฤติกรรมรายแปลงและอนุกรมเวลาดาวเทียม",
        lead="เปรียบเทียบความเขียวที่มองเห็น (NDVI/EVI) กับอุณหภูมิพื้นผิวที่วัดได้จริง (Landsat LST) จากจุดศึกษาจริง 141 จุด",
        show_epistemic_pills=True,
    )

    if scored_df.empty:
        _missing_data_notice()
        return

    fdf = scored_df[scored_df["district"].isin(selected_districts)].copy()
    if fdf.empty:
        st.info("กรุณาเลือกอย่างน้อย 1 เขตจากแถบด้านซ้าย")
        return

    nw = fdf[fdf["land_cover_group"] != "water_wetland"].copy()
    nw["ประเภทพื้นผิว"] = nw["land_cover_group"].map(lambda c: LAND_COVER_TH.get(c, c))

    color_map = {
        "เรือนยอดไม้ยืนต้น": PINE,
        "เกษตรกรรมชานเมือง": "#52796F",
        "หญ้า/พุ่มไม้รกร้าง": "#C99A2E",
        "ดินโล่ง/รกร้าง": HEAT,
        "สิ่งปลูกสร้าง/เมือง": "#52525B",
    }

    fig_sc = px.scatter(
        nw,
        x="ndvi_mean",
        y="lst_mean_c",
        color="ประเภทพื้นผิว",
        color_discrete_map=color_map,
        size="surrounding_built_500m_pct",
        size_max=16,
        hover_name="site_id",
        hover_data={"district": True, "geei_score": ":.1f", "thermal_residual_c": ":.2f", "sim_delta_lst_urban_park_c": ":.2f"},
        labels={
            "ndvi_mean": "ค่าเฉลี่ยความเขียว NDVI (Sentinel-2, 2023–2026)",
            "lst_mean_c": "อุณหภูมิพื้นผิวดินเฉลี่ย LST (°C, Landsat 8/9)",
        },
        title="ความสัมพันธ์ระหว่างความเขียว (NDVI) กับอุณหภูมิพื้นผิวจริง (ขนาดจุด = ความหนาแน่นเมืองรอบ 500 ม.)",
    )
    apply_editorial_plotly(fig_sc, height=380)
    st.plotly_chart(fig_sc, width="stretch")

    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    site_ids = fdf.sort_values("investment_priority_score", ascending=False)["site_id"].tolist()
    chosen_id = st.selectbox(
        "เลือกจุดศึกษาเพื่อดูประวัติย้อนหลัง 4 ปี (เรียงตาม Priority จากสูงไปต่ำ)",
        site_ids,
        format_func=lambda sid: (
            f"{sid} — เขต{DISTRICT_TH.get(fdf.loc[fdf['site_id']==sid, 'district'].iloc[0], '')} "
            f"| {LAND_COVER_TH.get(fdf.loc[fdf['site_id']==sid, 'land_cover_group'].iloc[0], '')} "
            f"| Priority {fdf.loc[fdf['site_id']==sid, 'investment_priority_score'].iloc[0]:.1f}"
        ),
        key="clean_site_pick",
    )
    row = fdf[fdf["site_id"] == chosen_id].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("อุณหภูมิเฉลี่ย / ฤดูแล้ง [Observed]", f"{row['lst_mean_c']:.1f} °C", f"ส่วนต่างบริบทเมือง {row['thermal_residual_c']:+.2f} °C")
    m2.metric("ประสิทธิภาพสิ่งแวดล้อม GEEI", f"{row['geei_score']:.1f} / 100", f"NDVI {row['ndvi_mean']:.2f} • NDMI {row['ndmi_mean']:.2f}")
    m3.metric("คาดการณ์ลดร้อน [Simulated]", f"{row['sim_delta_lst_urban_park_c']:.2f} °C", f"90% PI [{row['sim_park_ci_low_c']:.2f}, {row['sim_park_ci_high_c']:.2f}]")
    m4.metric("ความไม่แน่นอนของโมเดล", f"{row['behavioral_uncertainty']:.2f}", f"Priority {row['investment_priority_score']:.1f}/100")

    st.markdown(
        f"""
        <div class="editorial-card-muted">
            <strong>พฤติกรรมที่ดิน:</strong> {row['behavioral_trajectory']} &nbsp;•&nbsp;
            <strong>พิกัด:</strong> <code>{row['lat']:.5f}, {row['lon']:.5f}</code> &nbsp;•&nbsp;
            <strong>ข้อจำกัดกรรมสิทธิ์:</strong> {row['ownership_constraint_note']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    sts = ts_df[ts_df["site_id"] == chosen_id].copy()
    if not sts.empty:
        sts["date"] = pd.to_datetime(sts["date"])
        col_a, col_b = st.columns(2)
        with col_a:
            s2_s = sts[sts["sensor"] == "Sentinel-2-L2A"].sort_values("date")
            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(x=s2_s["date"], y=s2_s["ndvi"], mode="lines+markers", name="NDVI", line=dict(color=PINE, width=2)))
            fig_v.add_trace(go.Scatter(x=s2_s["date"], y=s2_s["evi"], mode="lines+markers", name="EVI", line=dict(color=SLATE_BLUE, width=1.8)))
            fig_v.add_trace(go.Scatter(x=s2_s["date"], y=s2_s["ndmi"], mode="lines+markers", name="NDMI (ความชื้น)", line=dict(color="#A16207", width=1.6, dash="dot")))
            fig_v.update_layout(title="อนุกรมเวลาพืชพรรณและความชื้น (Sentinel-2 L2A)", yaxis_title="ค่าดัชนี")
            apply_editorial_plotly(fig_v, height=340)
            st.plotly_chart(fig_v, width="stretch")

        with col_b:
            l8_s = sts[sts["sensor"] != "Sentinel-2-L2A"].sort_values("date")
            fig_l = go.Figure()
            fig_l.add_trace(go.Scatter(x=l8_s["date"], y=l8_s["lst_c"], mode="lines+markers", name="Landsat LST จริง", line=dict(color=HEAT, width=2)))
            fig_l.add_hline(
                y=float(row["context_expected_lst_c"]),
                line_dash="dash",
                line_color=MUTED,
                annotation_text=f"ค่าเฉลี่ยตามบริบทเมือง ({row['context_expected_lst_c']:.1f}°C)",
            )
            fig_l.update_layout(title="อนุกรมเวลาอุณหภูมิพื้นผิวดิน (Landsat 8/9)", yaxis_title="อุณหภูมิ (°C)")
            apply_editorial_plotly(fig_l, height=340)
            st.plotly_chart(fig_l, width="stretch")


# ---------------------------------------------------------------------------
# VIEW 04 — Scenarios & Prioritization Benchmarks (National + 500m + 141-Site)
# ---------------------------------------------------------------------------
def render_view_scenarios_prioritization() -> None:
    _, _, exp_report, _, _, grid500_sum, _, nat_sum = load_v6_artifacts()

    render_page_header(
        eyebrow="06 / COUNTERFACTUAL SCENARIOS & DECISION SUPPORT",
        title="จำลองผลลดความร้อนและเปรียบเทียบกลยุทธ์การจัดลำดับลงทุน",
        lead="ประเมินผลต่างอุณหภูมิพื้นผิวภายใต้แนวทางจัดการที่ดิน และเปรียบเทียบประสิทธิภาพกับวิธีดั้งเดิมทั้งระดับประเทศและระดับเมือง",
        show_epistemic_pills=True,
    )

    if not exp_report and not nat_sum:
        _missing_data_notice()
        return

    scen_dict = exp_report.get("counterfactual_scenarios", {}).get("scenarios", {}) if exp_report else {}
    col1, col2 = st.columns([1, 1.3])

    with col1:
        st.subheader("ผลจำลองการเปลี่ยนแปลงอุณหภูมิ (ΔLST °C)")
        if scen_dict:
            s_rows = [{"สถานการณ์": k, "Mean_Delta": v["mean_delta_lst_c"]} for k, v in scen_dict.items()]
            sdf = pd.DataFrame(s_rows)
            colors = [HEAT if v > 0 else PINE_MID for v in sdf["Mean_Delta"]]
            fig_s = go.Figure(
                go.Bar(
                    x=sdf["Mean_Delta"],
                    y=sdf["สถานการณ์"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.2f} °C" for v in sdf["Mean_Delta"]],
                    textposition="outside",
                )
            )
            fig_s.add_vline(x=0, line_color=INK, line_width=1)
            fig_s.update_layout(title="ค่าเฉลี่ย ΔLST บนแปลงศักยภาพฟื้นฟู [Simulated]", xaxis_title="ΔLST (°C)")
            apply_editorial_plotly(fig_s, height=340)
            st.plotly_chart(fig_s, width="stretch")

        st.markdown(
            '<div class="editorial-card-muted"><strong>ข้อควรระวังในการตีความ:</strong> ตัวเลข ΔLST เป็นสถานการณ์จำลองเชิงสถิติ '
            'พร้อมช่วงความเชื่อมั่น 90% ไม่ใช่ผลทดลองเชิงเหตุผลหลังปลูกจริง '
            'และระบบไม่ได้สันนิษฐานว่าที่ดินเอกชนพร้อมพัฒนาเป็นสวนสาธารณะโดยอัตโนมัติ</div>',
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("เปรียบเทียบการจัดลำดับลงทุนกับวิธีพื้นฐาน (Top 20%)")
        scale_opts = [
            "ระดับทั้งประเทศ (21,201 ช่อง • 77 จังหวัด)",
            "ระดับเมือง 500×500 ม. (กรุงเทพฯ ตะวันออก • 2,150 ช่อง)",
            "ชุดวิจัยรายแปลง (141 จุดศึกษาจริง • 100 ม.)",
        ]
        scale_pick = st.radio("ระดับข้อมูลที่ใช้เปรียบเทียบ", scale_opts, horizontal=False, key="clean_prio_scale")

        if scale_pick.startswith("ระดับทั้งประเทศ") and nat_sum:
            nb = nat_sum.get("prioritization_benchmark", {})
            comp_df = pd.DataFrame(
                [
                    {"กลยุทธ์": "ILM 6.0 National Priority", "ดัชนีผลกระทบเฉลี่ย (Top 20%)": nb.get("v6_priority_mean_impact", 0)},
                    {"กลยุทธ์": "เลือกจุดร้อนสุด (Highest LST)", "ดัชนีผลกระทบเฉลี่ย (Top 20%)": nb.get("highest_lst_mean_impact", 0)},
                    {"กลยุทธ์": "เลือกความเขียวต่ำสุด (Lowest NDVI)", "ดัชนีผลกระทบเฉลี่ย (Top 20%)": nb.get("lowest_ndvi_mean_impact", 0)},
                    {"กลยุทธ์": "เลือกประชากรหนาแน่นสุด (Pop First)", "ดัชนีผลกระทบเฉลี่ย (Top 20%)": nb.get("population_first_mean_impact", 0)},
                    {"กลยุทธ์": "สุ่มเลือก (Random Baseline)", "ดัชนีผลกระทบเฉลี่ย (Top 20%)": nb.get("random_mean_impact", 0)},
                ]
            ).sort_values("ดัชนีผลกระทบเฉลี่ย (Top 20%)", ascending=True)
            bar_cols = [PINE if "ILM 6.0" in s else "#9CA3AF" for s in comp_df["กลยุทธ์"]]
            fig_nb = go.Figure(
                go.Bar(
                    x=comp_df["ดัชนีผลกระทบเฉลี่ย (Top 20%)"],
                    y=comp_df["กลยุทธ์"],
                    orientation="h",
                    marker_color=bar_cols,
                    text=[f"{v:,.2f}" for v in comp_df["ดัชนีผลกระทบเฉลี่ย (Top 20%)"]],
                    textposition="outside",
                )
            )
            fig_nb.update_layout(
                title=f"ประสิทธิภาพคัดเลือก Top 20% ทั่วประเทศ ({nb.get('top_k_cells', 0):,} ช่อง)",
                xaxis_title="Composite Impact (Cooling × log(Pop) × UHI)",
            )
            apply_editorial_plotly(fig_nb, height=340)
            st.plotly_chart(fig_nb, width="stretch")
        else:
            raw_tbl = (
                exp_report.get("exp17_prioritization_benchmark", {}).get("table", [])
                if "141" in scale_pick
                else grid500_sum.get("prioritization_500m_benchmark", [])
            )
            if raw_tbl:
                pdf = pd.DataFrame(raw_tbl)
                t20 = pdf[pdf["Budget_Tier"].str.startswith("Top 20%")].sort_values("Person_DegC_per_MTHB", ascending=True)
                bar_cols = [PINE if "ILM 6.0" in s else "#9CA3AF" for s in t20["Strategy"]]
                fig_p = go.Figure(
                    go.Bar(
                        x=t20["Person_DegC_per_MTHB"],
                        y=t20["Strategy"],
                        orientation="h",
                        marker_color=bar_cols,
                        text=[f"{v:,.1f}" for v in t20["Person_DegC_per_MTHB"]],
                        textposition="outside",
                    )
                )
                fig_p.update_layout(
                    title="ผลลดความร้อนต่อประชากรต่อเงินลงทุน 1 ล้านบาท (Person-°C / M THB)",
                    xaxis_title="Person-°C ต่อ 1 ล้านบาท (ยิ่งสูงยิ่งคุ้มค่า)",
                )
                apply_editorial_plotly(fig_p, height=340)
                st.plotly_chart(fig_p, width="stretch")

    if not scale_pick.startswith("ระดับทั้งประเทศ"):
        raw_tbl = (
            exp_report.get("exp17_prioritization_benchmark", {}).get("table", [])
            if "141" in scale_pick
            else grid500_sum.get("prioritization_500m_benchmark", [])
        )
        if raw_tbl:
            st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
            st.subheader("ตารางเปรียบเทียบครบทุกเกณฑ์ (Top 20% และ Top 30%)")
            show_p = pd.DataFrame(raw_tbl).copy()
            show_p.columns = [
                "งบประมาณ", "กลยุทธ์", "รวม Person-°C", "Person-°C / ลบ.",
                "ลดร้อนเฉลี่ย (°C)", "งบประมาณ (ลบ.)", "ความเป็นไปได้กรรมสิทธิ์", "ความไม่แน่นอน"
            ]
            st.dataframe(show_p, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# VIEW 05 — 18 Scientific Experiments, National Spatial CV & Provenance
# ---------------------------------------------------------------------------
def render_view_validation_provenance() -> None:
    scored_df, _, exp_report, prov_reg, _, _, _, nat_sum = load_v6_artifacts()

    render_page_header(
        eyebrow="07 / SCIENTIFIC VALIDATION & PROVENANCE (NATIONAL + 18 EXPERIMENTS)",
        title="ผลการตรวจสอบความถูกต้องทางวิทยาศาสตร์และแหล่งที่มาข้อมูล",
        lead="รายงานผลทั้งระดับประเทศ (6 ภูมิภาค / 77 จังหวัด) และชุดทดลอง 18 การทดลอง พร้อมข้อค้นพบเชิงลบอย่างโปร่งใส",
        show_epistemic_pills=False,
    )

    if not exp_report:
        _missing_data_notice()
        return

    ens = exp_report["exp01_real_world_validation"]
    th = exp_report["exp16_environmental_prediction_validation"]
    gv = exp_report["geei_validation"]
    nat_cv = nat_sum.get("spatial_cv_thermal_metrics", {}) if nat_sum else {}

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ทั่วไทย Spatial CV (21,201 ช่อง)", f"MAE {nat_cv.get('mae_c', 0):.2f} °C", f"R² = {nat_cv.get('r2', 0):.3f} (บล็อก 55 กม.)")
    k2.metric("กรุงเทพฯ ตะวันออก Macro-F1", f"{ens['macro_f1']:.3f}", f"ECE {ens['ece']:.3f}")
    k3.metric("Thermal LST (141 จุดศึกษา)", f"MAE {th['mae_c']:.2f} °C", f"R² {th['r2']:.2f} • Moran's I {th['spatial_residual_morans_i']:.2f}")
    k4.metric("GEEI External Validity", f"ρ = {gv['external_validity_non_circular_veg_geei']['vs_mean_lst_spearman_rho']:.3f}", f"ทั่วไทย ρ = {nat_sum.get('external_validity_veg_geei', {}).get('spearman_rho_vs_observed_modis_lst', 0):.3f}")

    neg_items = exp_report.get("negative_findings_and_limitations", [])
    if neg_items:
        bullets = "".join(f"<li>{item}</li>" for item in neg_items)
        st.markdown(
            f"""
            <div class="editorial-card" style="border-left: 4px solid {HEAT};">
                <div class="eyebrow" style="color: {HEAT};">HONEST NEGATIVE FINDINGS &amp; LIMITATIONS</div>
                <ul style="margin: 0.4rem 0 0 1.1rem; font-size: 0.88rem; color: #27272A; line-height: 1.65;">
                    {bullets}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if nat_sum and nat_sum.get("region_metrics"):
        with st.expander("0. ความแม่นยำการทำนายอุณหภูมิระดับประเทศ แยกรายภูมิภาค (Spatial GroupKFold 55 กม.)", expanded=True):
            reg_m = nat_sum["region_metrics"]
            rm_df = pd.DataFrame(
                [
                    {
                        "ภูมิภาค": r,
                        "จำนวนช่อง 5 กม.": v["n_cells"],
                        "พื้นที่ (ตร.กม.)": v["area_km2"],
                        "Spatial CV MAE (°C)": v["mae_c"],
                        "RMSE (°C)": v["rmse_c"],
                        "R²": v["r2"],
                        "LST แล้งเฉลี่ย (°C)": v["mean_dry_lst_c"],
                    }
                    for r, v in reg_m.items()
                ]
            )
            st.dataframe(rm_df, width="stretch", hide_index=True)

    with st.expander("1. เปรียบเทียบโมเดลจำแนกพื้นผิวภายใต้ Spatial GroupKFold (Exp 1, 3, 4, 5, 7)"):
        bench = exp_report.get("exp03_04_05_07_model_benchmark_spatial_cv", {})
        bdf = pd.DataFrame([{"Model": k, **v} for k, v in bench.items()]).sort_values("macro_f1", ascending=False)
        st.dataframe(bdf, width="stretch", hide_index=True)

    with st.expander("2. Feature Ablation (Exp 6), Missing Data (Exp 9) และ Cloud/SAR Resilience (Exp 10)"):
        c1, c2 = st.columns(2)
        with c1:
            ab = exp_report.get("exp06_feature_ablation", {})
            st.markdown("**Feature Ablation Study**")
            st.dataframe(
                pd.DataFrame([{"ชุดฟีเจอร์": k, "Macro-F1": v["macro_f1"], "Bal Acc": v["balanced_accuracy"], "PR-AUC": v["pr_auc_macro"]} for k, v in ab.items()]),
                width="stretch",
                hide_index=True,
            )
        with c2:
            cl = exp_report.get("exp10_cloud_contamination_sensitivity", {})
            st.markdown("**ความทนทานต่อเมฆ/หมอกควัน (Multi-Modal + SAR vs Optical-Only)**")
            st.dataframe(
                pd.DataFrame([{"ระดับเมฆรบกวน": k, "Multi-Modal (+SAR) F1": v["multimodal_with_sar_macro_f1"], "Optical-Only F1": v["optical_only_macro_f1"]} for k, v in cl.items()]),
                width="stretch",
                hide_index=True,
            )

    with st.expander("3. การขยายผลข้ามเขต (Exp 11), ข้ามปี (Exp 8) และข้ามฤดู (Exp 12)"):
        geo = exp_report.get("exp11_geographic_generalization_lodo", {})
        st.dataframe(
            pd.DataFrame([{"เขตทดสอบ (Unseen District)": DISTRICT_TH.get(k, k), "จำนวนจุด": v["n_test_sites"], "Macro-F1": v["macro_f1"], "Balanced Acc": v["balanced_accuracy"]} for k, v in geo.items()]),
            width="stretch",
            hide_index=True,
        )
        t8 = exp_report.get("exp08_temporal_holdout_23_24_to_25_26", {})
        s12 = exp_report.get("exp12_seasonal_generalization", {})
        st.caption(
            f"Temporal Holdout (2023–2024 → 2025–2026): MAE {t8.get('mae_c')}°C, R² {t8.get('r2')}, Inter-annual shift {t8.get('mean_lst_shift_23_24_to_25_26_c'):+.2f}°C | "
            f"Seasonal Shift (Dry−Wet): {s12.get('mean_dry_minus_wet_lst_c'):+.2f}°C"
        )

    with st.expander("4. แหล่งที่มาข้อมูลดาวเทียมจริง (Data Provenance Registry) และดาวน์โหลด"):
        ds_list = list(prov_reg.get("datasets", []))
        prov_rows = [
            {
                "แหล่งข้อมูล": d.get("source", ""),
                "ความละเอียด": str(d.get("spatial_resolution_m", "—")),
                "ช่วงเวลา": str(d.get("temporal_coverage", "—")),
                "สัญญาอนุญาต": str(d.get("license", "Open")),
                "จำนวนฉาก/รหัส": str(d.get("scenes_used", d.get("item_id", "—"))),
            }
            for d in ds_list
        ]
        if nat_sum:
            hp = nat_sum.get("harvest_provenance", {})
            prov_rows.append(
                {
                    "แหล่งข้อมูล": "NASA MODIS 11A2 (LST 1km) + 13A1 (NDVI/EVI 500m) + Copernicus DEM 90m (ทั่วไทย)",
                    "ความละเอียด": "500 m / 1 km / 90 m -> 5 km",
                    "ช่วงเวลา": "Aug–Oct 2024 & Feb–Apr 2025",
                    "สัญญาอนุญาต": "NASA LP DAAC / ESA Open",
                    "จำนวนฉาก/รหัส": f"LST {hp.get('modis_11a2_dry_scenes', 0)}+{hp.get('modis_11a2_wet_scenes', 0)}, VI {hp.get('modis_13a1_dry_scenes', 0)}+{hp.get('modis_13a1_wet_scenes', 0)}, DEM {hp.get('cop_dem_glo90_tiles', 0)}",
                }
            )
        st.dataframe(pd.DataFrame(prov_rows), width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "ดาวน์โหลดข้อมูลจุดศึกษาจริง 141 จุด (CSV)",
            data=scored_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="eastern_bangkok_v6_scored.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "ดาวน์โหลดผล 18 การทดลองฉบับเต็ม (JSON)",
            data=json.dumps(exp_report, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="v6_experiment_results.json",
            mime="application/json",
            width="stretch",
        )
