"""Idle Land Mapper 6.0 — All-Thailand Urban Cooling, Carbon Planting AI & Forest Encroachment System.

Clean, Swiss-editorial geospatial research interface with flat left-sidebar navigation:
- 01: Nationwide 77-Province Wall-to-Wall Heat & Priority Prediction (21,201 Real 5x5 km Cells)
- 02: High-Resolution 500x500m Drill-Down (Eastern Bangkok + On-Demand Any of 77 Provinces)
- 03: Module E Prescriptive Planting Optimizer (Physical Plantability + Cooling Spillover + Carbon Co-Benefit)
- 04: Module F All-Thailand Forest Encroachment Early-Warning (77 Provinces + On-Demand Sentinel-2 Verifier)
- 05: 141-Site Multi-Temporal Diagnostics (2023–2026)
- 06: Counterfactual Scenarios & Investment Prioritization
- 07: 18 Scientific Experiments, National Spatial CV & Provenance
"""

from __future__ import annotations

import streamlit as st

from src.dashboard_v6 import (
    DISTRICT_TH,
    render_view_500m_map,
    render_view_forest_encroachment,
    render_view_parcel_inspector,
    render_view_planting_optimizer,
    render_view_scenarios_prioritization,
    render_view_thailand_national,
    render_view_validation_provenance,
)
from src.thailand_provinces import PROVINCES_DF, REGIONS_ORDER
from src.ui_theme import inject_editorial_theme

st.set_page_config(
    page_title="Idle Land Mapper 6.0 — All-Thailand Cooling, Planting & Forest Watch",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_editorial_theme()

    with st.sidebar:
        st.markdown('<div class="eyebrow">ALL-THAILAND GEOSPATIAL AI RESEARCH</div>', unsafe_allow_html=True)
        st.markdown("### Idle Land Mapper 6.0")
        st.caption("All-Thailand Heat, Planting AI & Forest Encroachment Watch")
        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

        views = [
            "01  แผนที่ทำนายทั่วไทย (77 จังหวัด)",
            "02  เจาะลึก 500×500 ม. (เลือกจังหวัดได้)",
            "03  แนะนำจุดปลูกจริง (ลดร้อน + คาร์บอน)",
            "04  ตรวจจับรุกพื้นที่ป่าทั่วไทย (77 จว.)",
            "05  ตรวจรายแปลง & อนุกรมเวลา",
            "06  จำลองลดร้อน & จัดลำดับลงทุน",
            "07  ผลวิจัย 18 การทดลอง & แหล่งข้อมูล",
        ]
        active_view = st.radio("เมนูงานวิจัย", views, index=0, label_visibility="collapsed")

        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

        all_districts = ["Bang Na", "Prawet", "Min Buri", "Lat Krabang"]
        selected_regions = list(REGIONS_ORDER)
        selected_provinces: list[str] = []
        selected_districts = list(all_districts)
        target_500m_scope = "กรุงเทพฯ ตะวันออก (ชุดวิจัยหลัก 2,150 ช่อง)"

        if active_view.startswith("01") or active_view.startswith("04"):
            st.markdown('<div class="eyebrow">THAILAND REGION & PROVINCE FILTER</div>', unsafe_allow_html=True)
            selected_regions = st.multiselect(
                "ภูมิภาค",
                options=REGIONS_ORDER,
                default=REGIONS_ORDER,
                label_visibility="collapsed",
            )
            if not selected_regions:
                selected_regions = list(REGIONS_ORDER)
            avail_provs = PROVINCES_DF[PROVINCES_DF["region_th"].isin(selected_regions)]["province_th"].tolist()
            selected_provinces = st.multiselect(
                "เลือกเฉพาะจังหวัด (ว่าง = แสดงทุกจังหวัดในภูมิภาค)",
                options=avail_provs,
                default=[],
                placeholder="ทุกจังหวัดในภูมิภาคที่เลือก",
            )

        elif active_view.startswith("02"):
            st.markdown('<div class="eyebrow">500M × 500M TARGET AREA</div>', unsafe_allow_html=True)
            all_prov_names = PROVINCES_DF["province_th"].tolist()
            scope_options = ["กรุงเทพฯ ตะวันออก (ชุดวิจัยหลัก 2,150 ช่อง)"] + all_prov_names
            target_500m_scope = st.selectbox(
                "เลือกพื้นที่สแกน 500×500 ม.",
                options=scope_options,
                index=0,
                label_visibility="collapsed",
            )
            if target_500m_scope.startswith("กรุงเทพฯ ตะวันออก"):
                selected_districts = st.multiselect(
                    "กรองเขตรายพื้นที่ (กรุงเทพฯ ตะวันออก)",
                    options=all_districts,
                    default=all_districts,
                    format_func=lambda d: f"{DISTRICT_TH[d]} ({d})",
                )
                if not selected_districts:
                    selected_districts = list(all_districts)

        elif active_view.startswith("05"):
            st.markdown('<div class="eyebrow">EASTERN BANGKOK STUDY FILTER</div>', unsafe_allow_html=True)
            selected_districts = st.multiselect(
                "เขตพื้นที่ศึกษากรุงเทพฯ ตะวันออก",
                options=all_districts,
                default=all_districts,
                format_func=lambda d: f"{DISTRICT_TH[d]} ({d})",
                label_visibility="collapsed",
            )
            if not selected_districts:
                selected_districts = list(all_districts)

        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-size: 0.75rem; color: #52525B; line-height: 1.55;">
                <strong>ขอบเขตจริยธรรมและกฎหมาย</strong><br>
                แสดงผลเป็นตัวชี้วัดคัดกรองเชิงสถิติจากดาวเทียมเปิดเพื่อการฟื้นฟูสิ่งแวดล้อมและเตือนภัยป่าไม้
                ไม่ระบุเจ้าของที่ดิน (PDPA) และไม่กล่าวหาการกระทำผิดกฎหมายโดยอัตโนมัติ
            </div>
            """,
            unsafe_allow_html=True,
        )

    if active_view.startswith("01"):
        render_view_thailand_national(selected_regions, selected_provinces)
    elif active_view.startswith("02"):
        render_view_500m_map(selected_districts, target_500m_scope)
    elif active_view.startswith("03"):
        render_view_planting_optimizer()
    elif active_view.startswith("04"):
        render_view_forest_encroachment(selected_regions, selected_provinces)
    elif active_view.startswith("05"):
        render_view_parcel_inspector(selected_districts)
    elif active_view.startswith("06"):
        render_view_scenarios_prioritization()
    else:
        render_view_validation_provenance()


if __name__ == "__main__":
    main()
