# Idle Land Mapper 6.0 — All-Thailand Environmental Opportunity, Planting AI & Forest Watch

แพลตฟอร์มวิจัยเชิงพื้นที่ (Geospatial AI Research Platform) สำหรับประเมินประสิทธิภาพสิ่งแวดล้อม, จำลองศักยภาพลดเกาะความร้อนเมือง (Urban Heat Island: UHI), แนะนำพิกัดที่ปลูกได้จริงเพื่อลดร้อนวงกว้างและกักเก็บคาร์บอนสูงสุด และตรวจจับความเสี่ยงการรุกพื้นที่ป่าจากข้อมูลดาวเทียมเปิดฟรี **100% Real Multi-Satellite Observations** ครอบคลุม **ทั่วประเทศไทย 77 จังหวัด (6 ภูมิภาค)**

> **ขอบเขตทางวิทยาศาสตร์และกฎหมาย:** แสดงผลเป็นตัวชี้วัดคัดกรองเชิงสถิติเพื่อสนับสนุนการวางแผนฟื้นฟูสิ่งแวดล้อมและเตือนภัยป่าไม้ **ไม่กล่าวหาการกระทำผิดกฎหมายโดยอัตโนมัติ** **ไม่ระบุข้อมูลส่วนบุคคลเจ้าของที่ดิน (PDPA)** และ **แยกแยะอย่างชัดเจนระหว่าง Observed / Predicted / Simulated**

---

## ภาพรวมผลลัพธ์จริง 3 ระดับสเกล (100% Real Satellite Data)

| ระดับสเกล | พื้นที่ครอบคลุม | จำนวนช่อง / จุด | พื้นที่จริง | Thermal Spatial CV MAE | Thermal Spatial CV R² | Veg-GEEI vs LST (ρ) | Top-20% ดีกว่าสุ่ม |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 1: ทั่วประเทศ (5×5 กม.)** | ครบ **77 จังหวัด** (6 ภูมิภาค) | 21,201 ช่อง | ~530,025 ตร.กม. | **0.777 °C** | **0.8893** | **-0.7861** | **+227.0%** |
| **Tier 2A: เมือง 500×500 ม.** | กรุงเทพฯ ตะวันออก (4 เขต, UTM 47N) | 2,150 ช่อง | 537.5 ตร.กม. | **1.118 °C** | **0.6258** | **-0.698** | **+161.4%** |
| **Tier 2B: เมือง 500×500 ม.** | เชียงใหม่ (ภาคเหนือ, UTM 47N) | 728 ช่อง | 182.0 ตร.กม. | **0.676 °C** | **0.8972** | **-0.785** | สแกนสด/แคช |
| **Tier 2C: เมือง 500×500 ม.** | ขอนแก่น (ภาคอีสาน, UTM 48N) | 756 ช่อง | 189.0 ตร.กม. | **1.650 °C** | **0.5642** | **-0.625** | สแกนสด/แคช |
| **Tier 3: รายแปลง (100 ม.)** | กทม. ตะวันออก 4 ปี (2023–2026) | 141 จุด (2,729 obs) | 18 การทดลอง | **1.501 °C** | **0.4523** | **-0.4932** | **+230.7%** |

![All-Thailand Observed Dry LST and Priority](docs/v6/figures/fig01_thailand_national_lst_priority.png)

---

## สถาปัตยกรรมวิจัย 6 โมดูล (Modules A–F)

1. **Module A — Land Behavioral Intelligence (`src/behavior.py`):** วิเคราะห์พฤติกรรมที่ดินหลายช่วงเวลา (Harmonic Seasonality, Temporal Consistency) และประเมินความไม่แน่นอนระดับแปลง (`0–1`)
2. **Module B — Environmental Performance Intelligence (`src/environmental.py`):** แยกความเขียวที่มองเห็น (`NDVI/EVI`) ออกจากประสิทธิภาพลดความร้อนจริง (`Landsat/MODIS LST`) ด้วย **Non-Circular Veg-GEEI** เพื่อตรวจจับแปลง "เขียวแต่ร้อน"
3. **Module C — Environmental Opportunity Simulation (`src/simulation.py`):** จำลองผลต่างอุณหภูมิ (`ΔLST °C`) พร้อมช่วงความเชื่อมั่น 90% PI จาก Thermal Ensemble ผสมการจับคู่แปลงไม้ยืนต้นจริงในบริบทเมืองเดียวกัน
4. **Module D — Environmental Investment Prioritization (`src/prioritization.py`):** จัดลำดับความคุ้มค่าการลงทุนโดยคำนึงถึงประชากรรับความร้อน ข้อจำกัดกรรมสิทธิ์เอกชน และความไม่แน่นอนของโมเดล พร้อมเปรียบเทียบกับ 5 Baselines
5. **Module E — Prescriptive Plantability, Cooling Spillover & Submodular Carbon-Cooling Optimizer (`src/planting_optimizer.py`):** คัดกรองพื้นที่ที่ปลูกได้จริงจาก ESA WorldCover 10 ม. + NDMI + DEM, คำนวณรัศมีความเย็นแผ่วงกว้าง (Doick et al., 2014), ประเมินคาร์บอนตามกรอบ IPCC/อบก. (`T-VER-S-TOOL-01-01`), และใช้ **Submodular Lazy-Greedy Optimizer** (Nemhauser et al., 1978) จัดเครือข่ายจุดปลูกไม่ให้ซ้อนทับกัน — ลดร้อนวงกว้างเหนือกว่า Highest-LST **`+137.1%`** และเหนือกว่า Naive Top-K **`+80.0%`** พร้อมกักเก็บคาร์บอน **`1,159.2 tCO₂e/ปี`** (กทม. ตะวันออก `K=25`)
6. **Module F — All-Thailand Forest Encroachment Early-Warning System (`src/forest_encroachment.py`):** ตรวจจับความเสี่ยงการรุกพื้นที่ป่าทั่วประเทศ 77 จังหวัด (`14,367` ช่องป่า, ฐานปี 2020–2021 เทียบ 2024–2025) ด้วย ΔNDVI ฤดูฝน (ตัดผลป่าผลัดใบหน้าแล้ง) + ΔLST ปรับอากาศ + NASA MODIS Burned Area (`64A1`) & Active Fire (`14A2`) + Isolation Forest + ปุ่มซูมตรวจ Sentinel-2 ก่อน–หลัง 20 ม.

![Module E Submodular Optimizer](docs/v6/figures/fig06_module_e_submodular_optimizer.png)

---

## หน้าเว็บ Swiss-Editorial Dashboard (7 หน้าชั้นเดียว)

- **01 แผนที่ทำนายทั่วไทย (77 จังหวัด):** กรองได้ตาม 6 ภูมิภาคและ 77 จังหวัด พร้อมตารางจัดอันดับทุกจังหวัดและดาวน์โหลด CSV
- **02 เจาะลึก 500×500 ม. (เลือกจังหวัดได้):** เปิดดูกทม. ตะวันออก เชียงใหม่ ขอนแก่น ได้ทันที และกดสแกนสดจากดาวเทียมสำหรับอีก 74 จังหวัดได้โดยตรง
- **03 แนะนำจุดปลูกจริง (ลดร้อน + คาร์บอน):** ปรับจำนวนจุด $K$ และสัดส่วนลดร้อน–คาร์บอน $\lambda_C$ พร้อมแผนที่รัศมีความเย็นและสูตรคณิตศาสตร์
- **04 ตรวจจับรุกพื้นที่ป่าทั่วไทย (77 จว.):** ติดตามพื้นที่ป่า 14,367 ช่อง พร้อมพิกัดลาดตระเวนและปุ่มซูมตรวจภาพ Sentinel-2 ก่อน–หลัง 20 ม.
- **05 ตรวจรายแปลง & อนุกรมเวลา:** วิเคราะห์ 141 จุดศึกษาย้อนหลัง 4 ปี (2023–2026)
- **06 จำลองลดร้อน & จัดลำดับลงทุน:** เปรียบเทียบฉากทัศน์ลดร้อนและ Benchmark 5 Baselines ทั้งระดับประเทศและระดับเมือง
- **07 ผลวิจัย 18 การทดลอง & แหล่งข้อมูล:** แสดงผล Spatial CV 6 ภูมิภาค, ข้อค้นพบเชิงลบ (Negative Findings), และ Data Provenance Registry

---

## วิธีติดตั้งและรัน (Quickstart)

**วิธีที่ 1 (Windows ง่ายที่สุด):** ดับเบิลคลิกไฟล์ `RUN_DASHBOARD.bat`

**วิธีที่ 2 (PowerShell / Terminal ทั่วไป):**
```powershell
cd idle-land-mapper
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

**รันชุดทดสอบอัตโนมัติ (Unit Tests):**
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## เอกสารวิชาการและรูปกราฟ 300 DPI
- [HOW_TO_RUN_FOR_ADVISOR.md](HOW_TO_RUN_FOR_ADVISOR.md) — คู่มือสำหรับอาจารย์ผู้ตรวจสอบ
- [docs/v6/RESEARCH_PROPOSAL.md](docs/v6/RESEARCH_PROPOSAL.md) — เค้าโครงและคำถามวิจัย
- [docs/v6/METHODOLOGY.md](docs/v6/METHODOLOGY.md) — ระเบียบวิธีวิจัย 3 ระดับสเกล
- [docs/v6/EXPERIMENT_RESULTS.md](docs/v6/EXPERIMENT_RESULTS.md) — ผลทดลองครบทั้ง 3 สเกลและ 18 การทดลอง
- [docs/v6/DATA_PROVENANCE.md](docs/v6/DATA_PROVENANCE.md) & [docs/v6/LIMITATIONS.md](docs/v6/LIMITATIONS.md) — แหล่งที่มาข้อมูลดาวเทียมจริงและข้อจำกัดทางวิทยาศาสตร์
- `docs/v6/figures/` — รูปกราฟความละเอียดสูง 300 DPI ทั้ง 7 รูป (`fig01`–`fig07`)
