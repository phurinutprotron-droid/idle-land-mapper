"""Preserved Idle Land Mapper v5.3 Tools (National 5x5 km Grid, Live 10m STAC Point Inspector, Section 40 Tax Demo).

Kept intact with clean editorial formatting so zero v5.3 infrastructure is lost while keeping the
v6.0 research interface uncluttered.
"""

from __future__ import annotations

from pathlib import Path
import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from .anomaly import LEGAL_DISCLAIMER_TH, annotate_anomaly_scores, compute_parcel_anomaly_breakdown
from .config import CLASS_LABELS, DISTRICTS, LIVE_PRESET_LOCATIONS
from .demo_data import generate_demo_dataset
from .features import extract_parcel_features
from .model import train_and_score
from .multi_satellite import (
    fetch_copernicus_dem_point,
    fetch_esa_worldcover_point,
    fetch_landsat_thermal_point,
    fetch_sentinel1_sar_point,
    predict_live_real_pure36,
)
from .parcel_boundary import detect_parcel_boundary_sentinel2
from .reasoning import explain_parcel_decision, summarize_reason_short
from .stac_live import (
    estimate_live_class_probabilities,
    fetch_live_sentinel2_point,
    scan_live_sentinel2_subgrid,
)
from .tax_gap import annotate_tax_gap
from .ui_theme import HEAT, PINE, SLATE_BLUE, apply_editorial_plotly, render_page_header


@st.cache_data(show_spinner="กำลังประมวลผลชุดจำลอง v5.3 (Demo)...")
def _load_v53_demo(n_parcels: int = 360, seed: int = 42):
    parcels_df, ts_df = generate_demo_dataset(n_parcels=n_parcels, seed=seed)
    feat_df = extract_parcel_features(parcels_df, ts_df)
    model_res = train_and_score(feat_df, random_state=seed, run_full_benchmark=False)
    scored_df = annotate_tax_gap(model_res.scored_df, pred_col="predicted_class")
    scored_df = annotate_anomaly_scores(scored_df)
    scored_df["class_th"] = scored_df["predicted_class"].map(lambda c: CLASS_LABELS[c]["th"])
    scored_df["reasoning_short"] = scored_df.apply(summarize_reason_short, axis=1)
    return scored_df, ts_df, model_res


def _fmt_thb(val: float) -> str:
    return f"{val / 1_000_000:,.2f} ลบ." if val >= 1_000_000 else f"{val:,.0f} บาท"


def render_legacy_v53_workspace() -> None:
    render_page_header(
        eyebrow="08 / LEGACY v5.3 INFRASTRUCTURE (PRESERVED)",
        title="เครื่องมือชุดเดิม v5.3 — ตรวจพิกัดจริง 10 ม., กริดทั่วไทย และภาษีที่ดินมาตรา 40",
        lead="เก็บรักษาโครงสร้างการทำงานเดิมทั้งหมดไว้ในหน้าเดียวเพื่อใช้งานต่อเนื่องควบคู่กับแพลตฟอร์มวิจัย v6.0",
        show_epistemic_pills=False,
    )

    tool_pick = st.radio(
        "เลือกเครื่องมือ v5.3",
        [
            "ตรวจพิกัดจริง Multi-Satellite (10 ม. + ขอบแปลง)",
            "กริด 5×5 กม. ทั่วประเทศไทย (21,201 ช่องจริง)",
            "จำลองภาษีที่ดินมาตรา 40 และ Anomaly (Demo)",
        ],
        horizontal=True,
        key="v53_tool_pick",
    )

    if tool_pick.startswith("ตรวจพิกัดจริง"):
        preset_name = st.selectbox("เลือกพิกัดตัวอย่างทั่วไทย", options=list(LIVE_PRESET_LOCATIONS.keys()))
        d_lat, d_lon = LIVE_PRESET_LOCATIONS[preset_name]
        c1, c2, c3, c4 = st.columns([2, 2, 1, 2])
        lat_in = c1.number_input("Latitude", value=float(d_lat), format="%.5f")
        lon_in = c2.number_input("Longitude", value=float(d_lon), format="%.5f")
        max_sc = c3.slider("ภาพ S2", 6, 20, 10)
        res_opt = c4.selectbox("กริด 5×5", ["10 ม./จุด (50×50 ม.)", "20 ม./จุด (100×100 ม.)", "30 ม./จุด (150×150 ม.)"])
        step_px = 1 if res_opt.startswith("10") else (2 if res_opt.startswith("20") else 3)

        if st.button("ดึงข้อมูลดาวเทียมจริงและตรวจขอบแปลง", type="primary"):
            with st.spinner("กำลังดึง Sentinel-2, Sentinel-1 SAR, Landsat LST, DEM และ ESA WorldCover..."):
                live_df = fetch_live_sentinel2_point(float(lat_in), float(lon_in), max_scenes=int(max_sc))
                parcel_res = detect_parcel_boundary_sentinel2(float(lat_in), float(lon_in), window_px=25)
                grid_df, grid_date = scan_live_sentinel2_subgrid(float(lat_in), float(lon_in), grid_size=5, step_px=step_px)
                s1_df = fetch_sentinel1_sar_point(float(lat_in), float(lon_in), max_scenes=4)
                l8_df = fetch_landsat_thermal_point(float(lat_in), float(lon_in), max_scenes=4)
                dem_info = fetch_copernicus_dem_point(float(lat_in), float(lon_in))
                wc_info = fetch_esa_worldcover_point(float(lat_in), float(lon_in))

            if live_df.empty:
                st.warning("ไม่พบภาพดาวเทียมปลอดเมฆที่พิกัดนี้ ลองขยับพิกัดเล็กน้อย")
                return

            eval_grid = parcel_res["interior_df"] if (parcel_res and not parcel_res["interior_df"].empty) else grid_df
            scores, sig = estimate_live_class_probabilities(live_df, grid_df=eval_grid)
            real_ml = predict_live_real_pure36(live_df, grid_df, s1_df, l8_df, dem_info)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("NDVI / EVI เฉลี่ย", f"{live_df['ndvi'].mean():.3f}", f"EVI {live_df['evi'].mean():.3f}" if "evi" in live_df.columns else "")
            m2.metric("Landsat LST", f"{l8_df['lst_celsius'].mean():.1f} °C" if not l8_df.empty else "—", f"{len(l8_df)} ภาพ")
            m3.metric("Sentinel-1 SAR VH/VV", f"{s1_df['vh_vv_ratio_db'].mean():.2f} dB" if not s1_df.empty else "—", f"DEM {dem_info.get('elevation_m') or '—'} ม.")
            m4.metric("ESA WorldCover 10m", wc_info.get("label") or "—", f"Code {wc_info.get('code') or '—'}")

            if real_ml:
                st.caption("โมเดล 4 ดาวเทียมจริง (Leak-Free): " + " | ".join(f"{k}: {v:.1f}%" for k, v in sorted(real_ml.items(), key=lambda x: -x[1])))

            fig_l = go.Figure()
            fig_l.add_trace(go.Scatter(x=live_df["date"], y=live_df["ndvi"], mode="lines+markers", name="NDVI", line=dict(color=PINE)))
            if "evi" in live_df.columns:
                fig_l.add_trace(go.Scatter(x=live_df["date"], y=live_df["evi"], mode="lines+markers", name="EVI", line=dict(color=SLATE_BLUE)))
            if "ndmi" in live_df.columns:
                fig_l.add_trace(go.Scatter(x=live_df["date"], y=live_df["ndmi"], mode="lines", name="NDMI", line=dict(color=HEAT, dash="dot")))
            fig_l.update_layout(title=f"ข้อมูล Sentinel-2 L2A จริง ณ ({lat_in:.5f}, {lon_in:.5f}) — อัปเดต {grid_date}", yaxis_title="Index")
            apply_editorial_plotly(fig_l, height=340)
            st.plotly_chart(fig_l, width="stretch")

            if not grid_df.empty:
                gmap = folium.Map(location=[float(lat_in), float(lon_in)], zoom_start=17, tiles="CartoDB positron")
                folium.TileLayer(
                    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                    attr="Esri World Imagery",
                    name="Satellite",
                ).add_to(gmap)
                if parcel_res and parcel_res.get("polygon_latlon"):
                    folium.Polygon(locations=parcel_res["polygon_latlon"], color="#B84A27", weight=3, fill_opacity=0.15).add_to(gmap)
                folium.LayerControl().add_to(gmap)
                st_folium(gmap, width=None, height=340, returned_objects=[])

    elif tool_pick.startswith("กริด 5×5"):
        nat_csv = Path(__file__).resolve().parent.parent / "data" / "thailand_5x5km_real_grid.csv"
        if not nat_csv.exists():
            st.warning("ไม่พบไฟล์ data/thailand_5x5km_real_grid.csv")
            return
        nat_df = pd.read_csv(nat_csv)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("จำนวนช่อง 5×5 กม.", f"{len(nat_df):,} ช่อง")
        c2.metric("พื้นที่สแกนจริง", f"~{len(nat_df) * 25:,} ตร.กม.")
        c3.metric("รอยต่อเมืองเสี่ยงสูง (≥70)", f"{int((nat_df['fringe_risk_score'] >= 70).sum()):,} ช่อง")
        c4.metric("ควรติดตาม (45–69)", f"{int(((nat_df['fringe_risk_score'] >= 45) & (nat_df['fringe_risk_score'] < 70)).sum()):,} ช่อง")

        min_f = st.slider("กรองคะแนนความเสี่ยงรอยต่อเมืองขั้นต่ำ", 0, 90, 50, 5, key="v53_nat_min")
        nat_filt = nat_df[nat_df["fringe_risk_score"] >= min_f].sort_values("fringe_risk_score", ascending=False)
        fig_nat = px.scatter_map(
            nat_filt.head(2000),
            lat="lat",
            lon="lon",
            color="fringe_risk_score",
            color_continuous_scale="YlOrRd",
            zoom=5.2,
            center={"lat": 13.5, "lon": 100.8},
            hover_name="cell_id",
            hover_data=["region", "built_pct", "crop_pct", "grass_idle_pct"],
            map_style="carto-positron",
        )
        fig_nat.update_layout(height=520, margin=dict(l=0, r=0, t=8, b=0))
        st.plotly_chart(fig_nat, width="stretch")

    else:
        st.markdown(f'<div class="editorial-card-muted"><strong>โหมดข้อมูลจำลอง (Synthetic Demo):</strong> ใช้สาธิตสูตรภาษีมาตรา 40 และ Anomaly Score เท่านั้น — {LEGAL_DISCLAIMER_TH}</div>', unsafe_allow_html=True)
        scored_df, _, model_res = _load_v53_demo()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("แปลงจำลอง (Demo)", f"{len(scored_df):,}")
        k2.metric("เสี่ยงเกษตรบังหน้า (Demo)", f"{int((scored_df['predicted_class'] == 'suspected_tax_farming').sum()):,}")
        k3.metric("ประมาณการ Tax Gap/ปี (Demo)", _fmt_thb(float(scored_df["est_tax_gap_thb"].sum())))
        k4.metric("Spatial CV Macro-F1 (Demo)", f"{model_res.macro_f1:.3f}")

        pick_p = st.selectbox("เลือกแปลงจำลองเพื่อดูเหตุผลอธิบายผล", scored_df.sort_values("anomaly_score", ascending=False)["parcel_id"].head(30).tolist())
        pr = scored_df[scored_df["parcel_id"] == pick_p].iloc[0]
        _, _, ind_dict = compute_parcel_anomaly_breakdown(pr)
        c_l, c_r = st.columns(2)
        with c_l:
            for b in explain_parcel_decision(pr):
                st.markdown(f"- {b}")
        with c_r:
            st.dataframe(pd.DataFrame({"ตัวชี้วัด": list(ind_dict.keys()), "คะแนน (0–100)": list(ind_dict.values())}), width="stretch", hide_index=True)
