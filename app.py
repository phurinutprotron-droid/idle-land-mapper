"""Idle Land Mapper — Streamlit Interactive Dashboard (Ensemble ML + Live Sentinel-2 STAC)."""

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from src.anomaly import (
    LEGAL_DISCLAIMER_TH,
    annotate_anomaly_scores,
    compute_parcel_anomaly_breakdown,
)
from src.config import CLASS_LABELS, DISTRICTS, LIVE_PRESET_LOCATIONS, STATUTORY_CROP_MINIMUMS
from src.demo_data import generate_demo_dataset
from src.features import extract_parcel_features, fit_harmonic_regression
from src.model import train_and_score
from src.multi_satellite import (
    fetch_copernicus_dem_point,
    fetch_esa_worldcover_point,
    fetch_landsat_thermal_point,
    fetch_sentinel1_sar_point,
    predict_live_5sat_ensemble,
    predict_live_real_pure36,
)
from src.parcel_boundary import detect_parcel_boundary_sentinel2
from src.reasoning import explain_parcel_decision, summarize_reason_short
from src.stac_live import (
    estimate_live_class_probabilities,
    fetch_live_sentinel2_point,
    scan_live_sentinel2_subgrid,
)
from src.tax_gap import annotate_tax_gap

st.set_page_config(
    page_title="Idle Land Mapper — ตรวจจับที่ดินรกร้างและการปลูกบังหน้า",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_data(show_spinner="กำลังประมวลผลอนุกรมเวลาดาวเทียม 5 ปี + Harmonic Regression + Ensemble ML...")
def load_demo_pipeline(n_parcels: int, seed: int, _cache_version: str = "v4_5sat"):
    parcels_df, ts_df = generate_demo_dataset(n_parcels=n_parcels, seed=seed)
    feat_df = extract_parcel_features(parcels_df, ts_df)
    model_res = train_and_score(feat_df, random_state=seed, run_full_benchmark=False)
    scored_df = annotate_tax_gap(model_res.scored_df, pred_col="predicted_class")
    scored_df = annotate_anomaly_scores(scored_df)
    scored_df["class_th"] = scored_df["predicted_class"].map(lambda c: CLASS_LABELS[c]["th"])
    scored_df["reasoning_short"] = scored_df.apply(summarize_reason_short, axis=1)
    return scored_df, ts_df, model_res


def format_thb(val: float) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:,.2f} ล้านบาท"
    return f"{val:,.0f} บาท"


def main() -> None:
    st.title("🛰️ Idle Land Mapper — Agricultural Anomaly Detection (ทั่วประเทศไทย 6 ภูมิภาค / 24 โซน)")
    st.caption(
        "ต้นแบบระบบคัดกรองที่ดินรกร้างและความผิดปกติของการใช้ประโยชน์ที่ดิน (Screening Prototype)"
    )
    st.warning(
        "🧪 **โหมดข้อมูลจำลอง (Synthetic Demo Data):** ตัวเลขจำนวนแปลง, Tax Gap และค่า Macro-F1 บนหน้าแรก "
        "คำนวณจากชุดข้อมูลจำลองที่ระบบสร้างขึ้นเพื่อสาธิตการทำงานเท่านั้น (ไม่ใช่สถิติแปลงโฉนดจริง) "
        "— หากต้องการดูสัญญาณภาพถ่ายดาวเทียมจริงให้ไปที่แท็บ **🛰️ ตรวจพิกัดจริงจาก Sentinel-2 (Live)**",
        icon="⚠️",
    )
    st.info(LEGAL_DISCLAIMER_TH, icon="⚖️")

    with st.sidebar:
        st.header("⚙️ ตั้งค่าและตัวกรอง (ทั่วประเทศไทย)")
        n_parcels = st.slider("จำนวนแปลงตัวอย่าง (ทั่วไทย)", min_value=240, max_value=1440, value=480, step=120)
        seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

        all_subregions = sorted({cfg.subregion for cfg in DISTRICTS.values()})
        selected_subregions = st.multiselect(
            "กรองตามภูมิภาค (6 ภูมิภาค)",
            options=all_subregions,
            default=all_subregions,
        )
        avail_districts = [k for k, v in DISTRICTS.items() if v.subregion in selected_subregions]

        selected_districts = st.multiselect(
            "เลือกจังหวัด / โซน (24 โซนทั่วไทย)",
            options=avail_districts,
            default=avail_districts,
            format_func=lambda k: DISTRICTS[k].name_th,
        )

        selected_classes = st.multiselect(
            "กรองประเภทที่โมเดลจำแนก",
            options=list(CLASS_LABELS.keys()),
            default=list(CLASS_LABELS.keys()),
            format_func=lambda k: CLASS_LABELS[k]["th"],
        )

        min_risk = st.slider("คะแนนความเสี่ยงขั้นต่ำ (0–100)", min_value=0, max_value=100, value=0, step=5)

        st.divider()
        st.subheader("📌 สรุปกฎหมายที่เกี่ยวข้อง (อ้างอิง)")
        st.markdown(
            "- **ประกาศ กค./มท. (ฉบับที่ 3):** พิจารณาตามชนิดพืชและลักษณะการทำเกษตรจริงในบัญชีแนบท้าย รวมถึงรองรับช่วงพักแปลง\n"
            "- **พ.ร.บ. ภาษีที่ดินฯ มาตรา 40:** การยกเว้น 50 ล้านบาทสำหรับบุคคลธรรมดา ให้ **รวมมูลค่าทรัพย์สินเกษตรทั้งหมดของเจ้าของรายเดียวกันในเขต อปท. เดียวกัน** ก่อนคำนวณภาษี\n"
            "- **ตัวอย่างอัตราขั้นต่ำในบัญชีแนบท้าย:**"
        )
        for crop, minimum in STATUTORY_CROP_MINIMUMS.items():
            st.write(f"  - {crop}: ≥ **{minimum}** ต้น/ไร่")

    scored_df, ts_df, model_res = load_demo_pipeline(n_parcels=n_parcels, seed=int(seed))

    filtered_df = scored_df[
        (scored_df["district_code"].isin(selected_districts))
        & (scored_df["predicted_class"].isin(selected_classes))
        & (scored_df["inspection_risk_score"] >= min_risk)
    ].copy()

    # KPI Row
    high_risk_df = filtered_df[
        filtered_df["predicted_class"].isin(["idle_abandoned", "suspected_tax_farming"])
    ]
    tax_farm_count = int((filtered_df["predicted_class"] == "suspected_tax_farming").sum())
    total_risk_rai = float(high_risk_df["area_rai"].sum())
    total_tax_gap = float(filtered_df["est_tax_gap_thb"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("แปลงที่แสดงผล (Demo)", f"{len(filtered_df):,} แปลง")
    k2.metric("เสี่ยงทำเกษตรบังหน้า (Demo)", f"{tax_farm_count:,} แปลง")
    k3.metric("พื้นที่เสี่ยง/รกร้างรวม (Demo)", f"{total_risk_rai:,.1f} ไร่")
    k4.metric("ประมาณการ Tax Gap/ปี (Demo)", format_thb(total_tax_gap))
    k5.metric("Spatial CV Macro-F1 (Demo)", f"{model_res.macro_f1:.3f}")

    tab_map, tab_nat5k, tab_live, tab_inspect, tab_model, tab_list = st.tabs(
        [
            "🗺️ แผนที่ความเสี่ยงและ Tax Gap (Demo)",
            "🇹🇭 กริด 5×5 กม. ทั่วไทย (ดาวเทียมจริง)",
            "🛰️ ตรวจพิกัดจริง Multi-Satellite (5×5 ย่อย)",
            "📈 วิเคราะห์อนุกรมเวลารายแปลง",
            "🤖 ประสิทธิภาพโมเดล Ensemble",
            "📋 บัญชีลำดับลงพื้นที่ตรวจสอบ (CSV)",
        ]
    )

    with tab_map:
        col_map, col_chart = st.columns([3, 2])
        with col_map:
            center_lat = float(filtered_df["lat"].mean()) if not filtered_df.empty else 13.75
            center_lon = float(filtered_df["lon"].mean()) if not filtered_df.empty else 100.80
            zoom = 6 if len(selected_subregions) > 1 else (8 if len(selected_districts) > 3 else 11)
            fmap = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles="OpenStreetMap")
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri World Imagery",
                name="ภาพถ่ายดาวเทียม (Esri Satellite)",
                overlay=False,
                control=True,
            ).add_to(fmap)

            for _, row in filtered_df.iterrows():
                cls = row["predicted_class"]
                color = CLASS_LABELS[cls]["color"]
                popup_html = (
                    f"<b>{row['parcel_id']}</b> ({row['district_name']})<br>"
                    f"ประเภท: <b>{row['class_th']}</b><br>"
                    f"ขนาด: {row['area_rai']} ไร่ | Risk Score: <b>{row['inspection_risk_score']}</b><br>"
                    f"ราคาประเมินโซน: {row['est_price_per_sqw']:,} บ./ตร.ว.<br>"
                    f"Tax Gap/ปี: <b>{format_thb(row['est_tax_gap_thb'])}</b>"
                )
                folium.CircleMarker(
                    location=[row["lat"], row["lon"]],
                    radius=max(5, min(14, row["area_rai"] * 0.45)),
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.72,
                    popup=folium.Popup(popup_html, max_width=280),
                    tooltip=f"{row['parcel_id']} — {row['class_th']} (Risk {row['inspection_risk_score']})",
                ).add_to(fmap)

            folium.LayerControl(collapsed=False).add_to(fmap)
            st_folium(fmap, width=None, height=500, returned_objects=[])

        with col_chart:
            st.subheader("ช่องว่างภาษีจำแนกรายภูมิภาค (ประมาณการต่อปี)")
            if not filtered_df.empty:
                group_col = "subregion" if len(selected_subregions) > 1 else "district_name"
                by_dist = (
                    filtered_df.groupby([group_col, "class_th"], as_index=False)["est_tax_gap_thb"]
                    .sum()
                )
                fig_dist = px.bar(
                    by_dist,
                    x=group_col,
                    y="est_tax_gap_thb",
                    color="class_th",
                    labels={group_col: "ภูมิภาค/โซน", "est_tax_gap_thb": "Tax Gap (บาท/ปี)", "class_th": "ประเภท"},
                )
                fig_dist.update_layout(height=240, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_dist, width="stretch")

                st.subheader("สัดส่วนจำนวนแปลงแต่ละประเภท")
                counts = filtered_df["class_th"].value_counts().reset_index()
                counts.columns = ["ประเภท", "จำนวนแปลง"]
                fig_pie = px.pie(counts, names="ประเภท", values="จำนวนแปลง", hole=0.45)
                fig_pie.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_pie, width="stretch")
            else:
                st.warning("ไม่มีข้อมูลตามเงื่อนไขที่เลือก")

    with tab_nat5k:
        st.subheader("🇹🇭 สแกนกริด 5×5 กม. ทั่วประเทศไทยจากภาพดาวเทียมจริง (ESA WorldCover 10m)")
        from pathlib import Path as _Path
        nat_csv = _Path("data/thailand_5x5km_real_grid.csv")
        if not nat_csv.exists():
            st.warning("ยังไม่มีไฟล์ `data/thailand_5x5km_real_grid.csv` — รัน `uv run python scripts/scan_thailand_5x5km.py` ก่อนครับ")
        else:
            nat_df = pd.read_csv(nat_csv)
            c_n1, c_n2, c_n3, c_n4 = st.columns(4)
            c_n1.metric("จำนวนช่อง 5×5 กม. ทั่วไทย", f"{len(nat_df):,} ช่อง")
            c_n2.metric("พื้นที่สแกนจริงรวม", f"~{len(nat_df) * 25:,} ตร.กม.")
            c_n3.metric("โซนรอยต่อเมืองเสี่ยงสูง (≥70)", f"{int((nat_df['fringe_risk_score'] >= 70).sum()):,} ช่อง")
            c_n4.metric("โซนควรติดตาม (45–69)", f"{int(((nat_df['fringe_risk_score'] >= 45) & (nat_df['fringe_risk_score'] < 70)).sum()):,} ช่อง")

            min_f = st.slider("กรองคะแนนความเสี่ยงรอยต่อเมืองขั้นต่ำ (5×5 กม.)", 0, 90, 45, 5, key="nat5k_slider")
            nat_filt = nat_df[
                (nat_df["region"].isin(selected_subregions))
                & (nat_df["fringe_risk_score"] >= min_f)
            ].sort_values("fringe_risk_score", ascending=False)

            fig_nat = px.scatter_map(
                nat_filt.head(2500),
                lat="lat",
                lon="lon",
                color="fringe_risk_score",
                size="built_pct",
                size_max=14,
                color_continuous_scale="YlOrRd",
                range_color=[30, 90],
                zoom=5,
                center={"lat": 13.5, "lon": 100.8},
                hover_name="cell_id",
                hover_data=["region", "built_pct", "crop_pct", "grass_idle_pct", "fringe_risk_score"],
                map_style="open-street-map",
                title=f"แผนที่กริด 5×5 กม. ทั่วไทยที่คะแนน ≥ {min_f} (แสดง {min(len(nat_filt), 2500):,} ช่อง — ข้อมูลดาวเทียมจริง)",
            )
            fig_nat.update_layout(height=540, margin=dict(l=0, r=0, t=35, b=0))
            st.plotly_chart(fig_nat, width="stretch")

            st.markdown("#### ตาราง Top ช่อง 5×5 กม. เป้าหมาย (ก๊อปพิกัดไปตรวจละเอียด 10ม. ในแท็บ Live ได้ทันที)")
            st.dataframe(nat_filt.head(100), width="stretch", height=320, hide_index=True)
            st.download_button(
                "⬇️ ดาวน์โหลดผลกริด 5×5 กม. ทั่วไทย (CSV)",
                data=nat_filt.to_csv(index=False).encode("utf-8-sig"),
                file_name="thailand_5x5km_high_risk_cells.csv",
                mime="text/csv",
            )

    with tab_live:
        st.subheader("🛰️ ดึงข้อมูลดาวเทียมจริง 4 ดวงพร้อมกัน (Multi-Satellite Live — ฟรี ไม่ต้องใช้ API Key)")
        st.caption(
            "รวม 4 ดาวเทียมจริง: **Sentinel-2 L2A** (10ม. แสง/NDVI/SAVI/NDBI) + **Sentinel-1 RTC** (10ม. เรดาร์ SAR ทะลุเมฆ) + "
            "**Landsat 8/9** (30ม. อุณหภูมิพื้นผิวดิน °C) + **Copernicus DEM** (30ม. ความสูง/ความชัน)"
        )
        preset_name = st.selectbox("เลือกพิกัดตัวอย่างทั่วประเทศไทย (6 ภูมิภาค) หรือพิมพ์พิกัดเองด้านล่าง", options=list(LIVE_PRESET_LOCATIONS.keys()))
        default_lat, default_lon = LIVE_PRESET_LOCATIONS[preset_name]
        c_lat, c_lon, c_scenes, c_res = st.columns([2, 2, 1, 2])
        lat_in = c_lat.number_input("Latitude (ละติจูด)", value=float(default_lat), format="%.5f")
        lon_in = c_lon.number_input("Longitude (ลองจิจูด)", value=float(default_lon), format="%.5f")
        max_sc = c_scenes.slider("จำนวนภาพ S2", 6, 24, 10)
        grid_res_label = c_res.selectbox(
            "ความละเอียดกริด 5×5",
            options=["10 ม./จุด (ละเอียดสุด 50×50 ม.)", "20 ม./จุด (กรอบ 100×100 ม.)", "30 ม./จุด (กรอบ 150×150 ม.)"],
            index=0,
        )
        step_px_val = {
            "10 ม./จุด (ละเอียดสุด 50×50 ม.)": 1,
            "20 ม./จุด (กรอบ 100×100 ม.)": 2,
            "30 ม./จุด (กรอบ 150×150 ม.)": 3,
        }[grid_res_label]
        grid_span_m = step_px_val * 50
        use_multi_sat = st.checkbox("ดึงข้อมูลเสริมจาก Sentinel-1 SAR (เรดาร์) + Landsat 8/9 (อุณหภูมิ °C) + Copernicus DEM + ESA WorldCover", value=True)

        if st.button("🔍 ดึงข้อมูลดาวเทียมจริง + ตรวจจับเส้นขอบแปลงจริง (Edge-Aware) + 5×5", type="primary"):
            with st.spinner(f"กำลังตรวจจับเส้นขอบแปลงจริงจาก Sentinel-2 10ม. + อ่านข้อมูลละเอียด {step_px_val * 10} ม./จุด และดาวเทียมเสริม..."):
                live_df = fetch_live_sentinel2_point(
                    lat=float(lat_in),
                    lon=float(lon_in),
                    start_date="2023-01-01",
                    end_date="2026-12-09",
                    max_cloud=25,
                    max_scenes=int(max_sc),
                )
                parcel_res = detect_parcel_boundary_sentinel2(lat=float(lat_in), lon=float(lon_in), window_px=25)
                grid_df, grid_date = scan_live_sentinel2_subgrid(lat=float(lat_in), lon=float(lon_in), grid_size=5, step_px=step_px_val)
                s1_df = fetch_sentinel1_sar_point(float(lat_in), float(lon_in), max_scenes=4) if use_multi_sat else pd.DataFrame()
                l8_df = fetch_landsat_thermal_point(float(lat_in), float(lon_in), max_scenes=4) if use_multi_sat else pd.DataFrame()
                dem_info = fetch_copernicus_dem_point(float(lat_in), float(lon_in)) if use_multi_sat else {"elevation_m": None, "slope_deg": None}
                wc_info = fetch_esa_worldcover_point(float(lat_in), float(lon_in)) if use_multi_sat else {"code": None, "label": None}

            if live_df.empty:
                st.warning("ไม่พบภาพดาวเทียมปลอดเมฆในช่วงเวลาดังกล่าว ลองขยับพิกัดหรือลองใหม่อีกครั้ง")
            else:
                st.success(f"ดึงข้อมูลจริงสำเร็จ {len(live_df)} ช่วงเวลา! (ภาพขอบแปลง/กริดล่าสุดวันที่ {parcel_res['scene_date'] if parcel_res else grid_date})")
                # Prefer interior-only pixels inside detected parcel boundary (zero spillover into roads/neighbors!)
                eval_grid_df = parcel_res["interior_df"] if (parcel_res and not parcel_res["interior_df"].empty) else grid_df
                scores, signal_summary = estimate_live_class_probabilities(live_df, grid_df=eval_grid_df)
                score_labels = {
                    "suspected_tax_farming": "สัญญาณคล้ายเกษตรบาง/เปลี่ยนฉับพลัน",
                    "idle_abandoned": "สัญญาณคล้ายที่ดินว่าง/หญ้ารก",
                    "active_agriculture": "สัญญาณคล้ายพืชพรรณ/เกษตรต่อเนื่อง",
                    "built_up": "สัญญาณคล้ายสิ่งปลูกสร้าง/คอนกรีต",
                    "water": "สัญญาณคล้ายแหล่งน้ำ",
                }
                score_df = pd.DataFrame(
                    [{"กลุ่มสัญญาณ": score_labels[k], "คะแนนคัดกรอง (0–100)": v} for k, v in scores.items()]
                ).sort_values("คะแนนคัดกรอง (0–100)", ascending=False)

                top_label = score_df.iloc[0]["กลุ่มสัญญาณ"]
                top_score = score_df.iloc[0]["คะแนนคัดกรอง (0–100)"]

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("กลุ่มสัญญาณเด่นสุด (คัดกรอง)", f"{top_label}", f"คะแนน {top_score:.1f}/100")
                if signal_summary["has_grid"] and signal_summary["veg_coverage_pct"] is not None:
                    m2.metric("จุดสีเขียวในกรอบ 150×150 ม.", f"{signal_summary['veg_coverage_pct']:.1f}%", "ไม่มีขอบเขตแปลงโฉนด")
                else:
                    m2.metric("จุดสีเขียวในกรอบ 150×150 ม.", "ไม่มีข้อมูลกริด", "ไม่ได้ดึงข้อมูลกริด 5×5")
                m3.metric("สัดส่วนภาพที่ NDVI ≥ 0.35", f"{signal_summary['continuity_ratio']:.1f}%", "ความสม่ำเสมอเชิงเวลา")
                m4.metric("ความหนาแน่นพุ่มใบ (SAVI)", f"{float(live_df['savi'].mean()):.3f}", "พุ่มใบหนาแน่น" if signal_summary["dense_canopy"] else "พุ่มบาง/เห็นดิน")

                st.warning(
                    "**หมายเหตุการตีความ:** คะแนนด้านบนเป็น **ดัชนีคัดกรองเบื้องต้นจากสูตรสัญญาณดาวเทียม (Heuristic Screening Score)** "
                    "ในกรอบกริด 150×150 ม. โดยไม่มีขอบเขตแปลงโฉนด — **ไม่ใช่ความน่าจะเป็นที่ผ่านการคาลิเบรตบนแปลงจริง และไม่ใช่ผลการตัดสินตามประกาศ กค./มท.** "
                    "(ซึ่งพิจารณาตามชนิดพืช ลักษณะการทำเกษตรจริง และช่วงพักแปลง) "
                    f"| NDVI−SAVI: `{signal_summary['soil_gap']}` | Recent Jump: `{signal_summary['recent_jump']:+.3f}`",
                    icon="ℹ️",
                )

                if parcel_res:
                    st.markdown("#### 📐 ผลตรวจจับขอบเขตแปลงอัตโนมัติ (Edge-Aware Boundary — หยุดที่ขอบถนน/รั้ว/คลอง)")
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("เนื้อที่ที่ตรวจจับได้ตามขอบ", f"{parcel_res['est_area_rai']} ไร่", f"{parcel_res['est_area_sqm']:,} ตร.ม. ({parcel_res['n_pixels']} พิกเซล)")
                    b2.metric("NDVI เฉพาะภายในขอบแปลง", f"{parcel_res['interior_ndvi']:.3f}", f"SAVI {parcel_res['interior_savi']:.3f}")
                    b3.metric("พืชคลุมเฉพาะภายในขอบแปลง", f"{parcel_res['interior_veg_pct']:.1f}%", "ไม่ปนถนน/ตึกข้างเคียง")
                    b4.metric("Soil Gap ภายในขอบแปลง", f"{parcel_res['interior_soil_gap']:.3f}", f"NDBI {parcel_res['interior_ndbi']:+.3f}")

                col_p, col_g = st.columns([1, 1])
                with col_p:
                    fig_prob = px.bar(
                        score_df.iloc[::-1],
                        x="คะแนนคัดกรอง (0–100)",
                        y="กลุ่มสัญญาณ",
                        orientation="h",
                        text="คะแนนคัดกรอง (0–100)",
                        title="คะแนนคัดกรองเชิงสัญญาณดาวเทียม (Heuristic Score — ไม่ใช่ความน่าจะเป็นจริง)",
                    )
                    fig_prob.update_layout(height=340, xaxis=dict(range=[0, 100]))
                    st.plotly_chart(fig_prob, width="stretch")

                with col_g:
                    st.markdown(f"**แผนที่กริด 5×5 ละเอียด {step_px_val * 10} ม./จุด (กรอบ {grid_span_m}×{grid_span_m} ม.) ณ วันที่ {grid_date}**")
                    if not grid_df.empty:
                        g_zoom = 18 if step_px_val == 1 else 17
                        gmap = folium.Map(
                            location=[float(lat_in), float(lon_in)],
                            zoom_start=g_zoom,
                            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                            attr="Esri World Imagery",
                        )
                        folium.TileLayer("OpenStreetMap", name="แผนที่ถนน (OSM)").add_to(gmap)
                        if parcel_res and parcel_res.get("polygon_latlon"):
                            folium.Polygon(
                                locations=parcel_res["polygon_latlon"],
                                color="#f1c40f",
                                weight=3.5,
                                fill=True,
                                fill_color="#f1c40f",
                                fill_opacity=0.18,
                                tooltip=f"เส้นขอบแปลงที่ตรวจจับได้ (~{parcel_res['est_area_rai']} ไร่, NDVI ภายใน {parcel_res['interior_ndvi']})",
                            ).add_to(gmap)
                        half_deg = (step_px_val * 5.0) / 111_320.0
                        for _, gr in grid_df.iterrows():
                            popup_5x5 = (
                                f"<b>{gr['spot_id']}</b> — {gr['spot_type']}<br>"
                                f"NDVI: <b>{gr['ndvi']}</b> | SAVI: <b>{gr['savi']}</b> | NDBI: <b>{gr['ndbi']}</b><br>"
                                f"Soil Gap: {gr['soil_gap']} | SCL: {gr['scl_label']}<br>"
                                f"พิกัด: {gr['lat']}, {gr['lon']}"
                            )
                            folium.Rectangle(
                                bounds=[
                                    [gr["lat"] - half_deg, gr["lon"] - half_deg],
                                    [gr["lat"] + half_deg, gr["lon"] + half_deg],
                                ],
                                color=gr["color"],
                                weight=1.5,
                                fill=True,
                                fill_color=gr["color"],
                                fill_opacity=0.45,
                                popup=folium.Popup(popup_5x5, max_width=260),
                                tooltip=f"{gr['spot_id']}: {gr['spot_type']} (NDVI {gr['ndvi']}, NDBI {gr['ndbi']})",
                            ).add_to(gmap)
                        folium.LayerControl(collapsed=True).add_to(gmap)
                        st_folium(gmap, width=None, height=320, returned_objects=[])
                        st.caption("สัดส่วน 25 จุด: " + " | ".join(f"{k}: {v} จุด" for k, v in grid_df["spot_type"].value_counts().items()))

                if not grid_df.empty:
                    st.markdown(f"#### 🔬 เมทริกซ์ 5×5 รายละเอียดทุกช่อง ({step_px_val * 10} ม./ช่อง — Red + NIR + SWIR16 + SCL)")
                    col_hm, col_tbl = st.columns([1, 1.5])
                    with col_hm:
                        ndvi_mat = grid_df.pivot(index="row", columns="col", values="ndvi")
                        fig_hm = px.imshow(
                            ndvi_mat,
                            text_auto=".2f",
                            color_continuous_scale="RdYlGn",
                            zmin=-0.2,
                            zmax=0.85,
                            labels=dict(x="คอลัมน์ (ตะวันตก → ตะวันออก)", y="แถว (เหนือ → ใต้)", color="NDVI"),
                            title="NDVI Heatmap 5×5 (ละเอียดรายช่อง)",
                        )
                        fig_hm.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                        st.plotly_chart(fig_hm, width="stretch")
                    with col_tbl:
                        show_cols = ["spot_id", "lat", "lon", "ndvi", "savi", "ndbi", "soil_gap", "scl_label", "spot_type"]
                        st.dataframe(grid_df[show_cols], width="stretch", height=300, hide_index=True)
                        st.download_button(
                            "⬇️ ดาวน์โหลดตารางละเอียด 25 จุด (5×5 CSV)",
                            data=grid_df[show_cols].to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"sentinel2_5x5_detail_{grid_date}.csv",
                            mime="text/csv",
                        )

                if use_multi_sat:
                    st.markdown("#### 📡 ข้อมูลเสริมจากดาวเทียมและแผนที่โลกอีก 4 ชุด (Sentinel-1 SAR + Landsat Thermal + Copernicus DEM + ESA WorldCover 10ม.)")
                    ms1, ms2, ms3, ms4 = st.columns(4)
                    if not s1_df.empty:
                        ms1.metric("Sentinel-1 SAR (VH/VV เฉลี่ย)", f"{float(s1_df['vh_vv_ratio_db'].mean()):.2f} dB", f"{len(s1_df)} ภาพเรดาร์ทะลุเมฆ")
                    else:
                        ms1.metric("Sentinel-1 SAR", "ไม่มีข้อมูล", "")
                    if not l8_df.empty:
                        ms2.metric("Landsat 8/9 อุณหภูมิพื้นผิว (LST)", f"{float(l8_df['lst_celsius'].mean()):.1f} °C", f"{len(l8_df)} ภาพความร้อน")
                    else:
                        ms2.metric("Landsat 8/9 Thermal", "ไม่มีข้อมูล", "")
                    if dem_info["elevation_m"] is not None:
                        ms3.metric("Copernicus DEM (ความสูง/ความชัน)", f"{dem_info['elevation_m']} ม.", f"ความชัน {dem_info['slope_deg']}°")
                    else:
                        ms3.metric("Copernicus DEM", "ไม่มีข้อมูล", "")
                    if wc_info["label"]:
                        ms4.metric("ESA WorldCover (10ม.)", wc_info["label"], f"Code {wc_info['code']}")
                    else:
                        ms4.metric("ESA WorldCover", "ไม่มีข้อมูล", "")

                    real_ml = predict_live_real_pure36(live_df, grid_df, s1_df, l8_df, dem_info)
                    if real_ml:
                        real_labels = {
                            "active_agriculture": "พื้นที่เกษตรกรรม",
                            "idle_abandoned": "ทุ่งหญ้า/ที่ดินเปิดโล่ง",
                            "built_up": "สิ่งปลูกสร้าง/คอนกรีต",
                            "water": "แหล่งน้ำ",
                        }
                        real_str = " | ".join(
                            f"**{real_labels.get(k, k)}:** `{v:.1f}%`"
                            for k, v in sorted(real_ml.items(), key=lambda x: -x[1])
                        )
                        st.success(
                            f"🛰️ **ผลจากโมเดลที่เทรนบนข้อมูลดาวเทียมจริง 36 พิกัด (4 ดาวเทียม Leak-Free | 5-Fold CV 86.1%, Spatial CV 83.3%):** {real_str}"
                        )

                    ml_5sat = predict_live_5sat_ensemble(live_df, grid_df, s1_df, l8_df, dem_info, wc_info)
                    if ml_5sat:
                        ml_labels = {
                            "active_agriculture": "เกษตรกรรมจริง",
                            "short_term_fallow": "พักดินชั่วคราว",
                            "idle_abandoned": "ที่ดินรกร้างว่างเปล่า",
                            "suspected_tax_farming": "เสี่ยงทำเกษตรบังหน้า",
                        }
                        ml_str = " | ".join(f"**{ml_labels.get(k, k)}:** `{v:.1f}%`" for k, v in sorted(ml_5sat.items(), key=lambda x: -x[1]))
                        st.info(
                            f"🤖 **ผลคัดกรองจากโมเดล 5-Satellite Stacking Ensemble (42 ฟีเจอร์):** {ml_str} "
                            "*(โมเดลฝึกจากชุดจำลอง 5 ดาวเทียม — ใช้เทียบประกอบกับคะแนนคัดกรองด้านบน)*"
                        )

                fig_live = go.Figure()
                fig_live.add_trace(go.Scatter(x=live_df["date"], y=live_df["ndvi"], mode="lines+markers", name="NDVI"))
                fig_live.add_trace(go.Scatter(x=live_df["date"], y=live_df["savi"], mode="lines+markers", name="SAVI"))
                fig_live.add_trace(go.Scatter(x=live_df["date"], y=live_df["ndbi"], mode="lines", name="NDBI", line=dict(dash="dot")))
                fig_live.update_layout(
                    title=f"ข้อมูลดาวเทียม Sentinel-2 L2A จริง ณ ({lat_in:.5f}, {lon_in:.5f})",
                    yaxis_title="Index Value",
                    height=340,
                )
                st.plotly_chart(fig_live, width="stretch")
                st.dataframe(live_df, width="stretch")

    with tab_inspect:
        st.subheader("ตรวจสอบสัญญาณดาวเทียม 5 ปีย้อนหลังรายแปลง")
        if filtered_df.empty:
            st.warning("ไม่มีแปลงตามตัวกรองปัจจุบัน")
        else:
            sorted_ids = (
                filtered_df.sort_values("inspection_risk_score", ascending=False)["parcel_id"].tolist()
            )
            chosen_id = st.selectbox("เลือกแปลง (เรียงจากความเสี่ยงสูงสุด)", options=sorted_ids)
            p_row = filtered_df[filtered_df["parcel_id"] == chosen_id].iloc[0]
            p_ts = ts_df[ts_df["parcel_id"] == chosen_id].sort_values("date")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Agricultural Anomaly Score", f"{p_row['anomaly_score']} / 100", p_row["anomaly_band"])
            c2.metric("ประเภทที่ทำนาย", p_row["class_th"])
            c3.metric("สัดส่วนผลผลิต/มูลค่าที่ดิน", f"{p_row['yield_to_land_pct']:.3f}% / ปี")
            c4.metric("ส่วนต่างภาษี/ปี (Tax Gap)", format_thb(p_row["est_tax_gap_thb"]))

            col_reason, col_8ind = st.columns([1, 1])
            with col_reason:
                st.markdown("#### 🧠 เหตุผลที่โมเดลตัดสินใจ (Explainable AI + เกณฑ์กฎหมาย)")
                for bullet in explain_parcel_decision(p_row):
                    st.markdown(f"- {bullet}")
            with col_8ind:
                _, _, ind_dict = compute_parcel_anomaly_breakdown(p_row)
                ind_df = pd.DataFrame({"พฤติกรรม 8 มิติ": list(ind_dict.keys()), "คะแนนความผิดปกติ (0–100)": list(ind_dict.values())})
                fig_ind = px.bar(
                    ind_df.iloc[::-1],
                    x="คะแนนความผิดปกติ (0–100)",
                    y="พฤติกรรม 8 มิติ",
                    orientation="h",
                    title="8 ตัวชี้วัดพฤติกรรมเกษตรกรรมผิดปกติ (0–100)",
                )
                fig_ind.update_layout(height=300, xaxis=dict(range=[0, 100]), margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig_ind, width="stretch")

            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(x=p_ts["date"], y=p_ts["ndvi"], mode="lines+markers", name="Sentinel-2 NDVI", line=dict(color="#2ecc71", width=2.5))
            )
            fig_ts.add_trace(
                go.Scatter(x=p_ts["date"], y=p_ts["savi"], mode="lines", name="Sentinel-2 SAVI (Soil-Adjusted)", line=dict(color="#16a085", dash="dashdot"))
            )
            fig_ts.add_trace(
                go.Scatter(x=p_ts["date"], y=p_ts["dw_crops"], mode="lines", name="Dynamic World: Crops Prob", line=dict(color="#3498db", dash="dot"))
            )
            fig_ts.add_trace(
                go.Scatter(x=p_ts["date"], y=p_ts["dw_grass_shrub"], mode="lines", name="Dynamic World: Grass/Shrub Prob", line=dict(color="#e67e22", dash="dash"))
            )
            fig_ts.update_layout(
                title=f"อนุกรมเวลา 5 ปีของแปลง {chosen_id} ({p_row['district_name']}, {p_row['area_rai']} ไร่)",
                xaxis_title="ช่วงเวลา (รายเดือน)",
                yaxis_title="ค่าดัชนี / ความน่าจะเป็น (0–1)",
                yaxis=dict(range=[0, 1]),
                height=400,
            )
            st.plotly_chart(fig_ts, width="stretch")

            st.caption(
                f"Harmonic Amp1: {p_row['harmonic_amp1']} | Harmonic RMSE: {p_row['harmonic_rmse']} | "
                f"Soil Exposure Gap (NDVI-SAVI): {p_row['soil_exposure_gap']} | "
                f"Recent Green-up Jump (18m): {p_row['recent_greenup_jump']:+.3f} | "
                f"Urban Surround: {p_row['urban_surround_ratio'] * 100:.0f}%"
            )

    with tab_model:
        st.subheader("ผลการประเมิน 5-Model Ensemble (RF + ExtraTrees + XGBoost + LightGBM + HistGBM)")
        st.caption(
            f"Spatial GroupKFold CV | ROC-AUC (OVR): {model_res.roc_auc_ovr:.4f} | "
            f"Log-Loss: {model_res.logloss:.4f} | "
            f"FP Guard (Precision ≥ 95%): Threshold = {model_res.high_precision_threshold} "
            f"(Precision {model_res.precision_at_threshold:.1%}, Recall {model_res.recall_at_threshold:.1%})"
        )

        # Load saved 7-model benchmark report if available
        import json
        from pathlib import Path
        report_path = Path("models/training_report.json")
        if report_path.exists():
            saved_rep = json.loads(report_path.read_text(encoding="utf-8"))
            st.markdown("#### ตารางเปรียบเทียบ 7 โมเดล (600 แปลง + เคสยาก + เมฆบังหน้าฝน)")
            st.dataframe(pd.DataFrame(saved_rep["benchmark"]), width="stretch", hide_index=True)

        col_rep, col_fi = st.columns([1, 1])
        with col_rep:
            st.markdown("#### Classification Report")
            st.dataframe(model_res.report_df, width="stretch")
            st.markdown("#### Confusion Matrix")
            st.dataframe(model_res.confusion_df, width="stretch")
        with col_fi:
            fig_fi = px.bar(
                model_res.feature_importance_df.head(12).iloc[::-1],
                x="importance",
                y="feature",
                orientation="h",
                title="Top 12 Feature Importance (Ensemble)",
            )
            fig_fi.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_fi, width="stretch")

    with tab_list:
        st.subheader("บัญชีลำดับแปลงที่ควรลงพื้นที่ตรวจสอบ (Priority Inspection List)")
        export_cols = [
            "parcel_id",
            "district_name",
            "lat",
            "lon",
            "area_rai",
            "est_price_per_sqw",
            "class_th",
            "anomaly_score",
            "anomaly_band",
            "veg_coverage_pct",
            "yield_to_land_pct",
            "reasoning_short",
            "agri_tax_thb",
            "idle_tax_thb",
            "est_tax_gap_thb",
        ]
        priority_df = filtered_df.sort_values(
            ["anomaly_score", "est_tax_gap_thb"], ascending=False
        )[export_cols]
        st.dataframe(priority_df, width="stretch", height=420)

        csv_bytes = priority_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ ดาวน์โหลดบัญชีตรวจสอบ (CSV)",
            data=csv_bytes,
            file_name="idle_land_priority_inspection_list.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
