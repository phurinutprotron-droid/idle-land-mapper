# Idle Land Mapper 5.3 → 6.0 (All-Thailand) — รายงานตรวจสอบความครบถ้วนและสรุปสิ่งที่เปลี่ยนแปลง

> **วันที่ตรวจสอบ:** 29 ธันวาคม 2569  
> **โปรเจกต์:** Idle Land Mapper 6.0 — Environmental Opportunity Mapping & Urban Heat Mitigation  
> **เป้าหมาย:** แพลตฟอร์มวิจัยเชิงพื้นที่ระดับประเทศเพื่อส่งประกวด **GENIUS Olympiad Thailand 2027** และใช้งานวางแผนฟื้นฟูสิ่งแวดล้อมเมือง

---

## 1. ตารางเปรียบเทียบ Before vs After (v5.3 → v6.0 All-Thailand)

| มิติ | เวอร์ชันเดิม (v5.3) | เวอร์ชันใหม่ (v6.0 All-Thailand) | ดีขึ้นอย่างไร |
|---|---|---|---|
| **โจทย์หลัก (Research Focus)** | คัดกรองที่ดินรกร้าง/เกษตรบังหน้าและส่วนต่างภาษีมาตรา 40 | ประเมินประสิทธิภาพสิ่งแวดล้อม, จำลองการลดเกาะความร้อนเมือง (UHI), และจัดลำดับความคุ้มค่าการลงทุนฟื้นฟูพื้นที่สีเขียว | เปลี่ยนจากเครื่องมือคัดกรองภาษีทั่วไป เป็นกรอบวิจัยสิ่งแวดล้อมที่มีตัวชี้วัดเชิงฟิสิกส์ (`LST °C`, `GEEI`, `ΔLST`) และตอบโจทย์ GENIUS Olympiad ตรงจุด |
| **ขอบเขตพื้นที่จริง** | กริด 5×5 กม. ทั่วไทยเฉพาะ Land Cover (ESA WorldCover อย่างเดียว) + หน้าแรกเป็น Demo จำลอง | **3 ระดับข้อมูลดาวเทียมจริง 100%:**<br>1) **ทั่วไทย 77 จังหวัด** (21,201 ช่อง 5×5 กม., ~530,025 ตร.กม.)<br>2) **ระดับเมือง 500×500 ม.** (กทม. ตะวันออก 2,150 ช่อง + เชียงใหม่ 728 ช่อง + ขอนแก่น 756 ช่อง + **สแกนสดได้ครบทุกจังหวัด**)<br>3) **ระดับแปลง 100 ม.** (141 จุดศึกษาจริง 4 ปี, 2,729 observations) | หน้าแรกใช้ข้อมูลดาวเทียมจริงทั่วประเทศทันที ไม่มีข้อมูลสังเคราะห์ปนในผลวิจัย และรองรับทั้ง UTM 47N (`EPSG:32647`) และ 48N (`EPSG:32648`) อัตโนมัติ |
| **แหล่งข้อมูลดาวเทียม** | 5 แหล่ง (S2, S1 SAR, Landsat, DEM 30m, WorldCover) เน้นตรวจทีละพิกัด | เพิ่ม **NASA MODIS 11A2 (LST 1 กม. กลางวัน/กลางคืน 2 ฤดู)**, **NASA MODIS 13A1 (NDVI/EVI/NIR/MIR 500 ม. 2 ฤดู)**, **Copernicus DEM GLO-90 (122 ไทล์ทั่วไทย)** และเพิ่มดัชนี **EVI, NDMI** ใน `stac_live.py` | ครอบคลุมทั้งฤดูฝน 2024 และฤดูแล้ง 2025 ทั่วประเทศ 98.2%–100% แยกผลความสูงภูมิประเทศออกจากเกาะความร้อนเมืองได้จริง |
| **สถาปัตยกรรมโมเดล** | จำแนกประเภทที่ดิน + คะแนน Anomaly + สูตรภาษีมาตรา 40 | **Modules A–D ครบชุด:**<br>• **Module A:** Land Behavioral Intelligence + Entropy Uncertainty<br>• **Module B:** Non-Circular `Veg-GEEI` + แยก "เขียวแต่ร้อน"<br>• **Module C:** Counterfactual Cooling Simulation (`ΔLST` + 90% PI)<br>• **Module D:** Investment Prioritization + เปรียบเทียบ 5 Baselines | เก็บรักษาโค้ด v5.3 เดิมไว้ครบ (ไม่ทำพัง) พร้อมเพิ่มระบบจำลองและตัดสินใจลงทุนที่วัดผลได้เชิงปริมาณ |
| **การตรวจสอบทางวิทยาศาสตร์** | 5-Fold / LORO บนชุด 36–80 จุด | **18 การทดลองแบบ Leakage-Free** (Spatial GroupKFold, Temporal Holdout 23–24→25–26, LODO ข้ามเขต, Ablation, Cloud/SAR resilience, Calibration ECE, Uncertainty, Moran's I, Weight Sensitivity 200 รอบ) + **Spatial GroupKFold ระดับประเทศ 235 บล็อก (55×55 กม.)** | ปิดช่องโหว่ Data Leakage ทั้งเชิงพื้นที่และเวลา พร้อมรายงาน **ข้อค้นพบเชิงลบ (Negative Findings)** อย่างตรงไปตรงมา |
| **หน้าตาเว็บ (UI/UX)** | แท็บซ้อนแท็บ, แบนเนอร์เตือนซ้อน 3 ชั้น, อีโมจิเยอะ, แสดง `st.json()` ดิบ | **Swiss-Editorial / Scientific Report UI:** พื้นหลังกระดาษนวล `#F7F6F2`, การ์ดเส้นบาง, ฟอนต์ `IBM Plex Sans Thai` + `IBM Plex Mono`, คู่สี Forest Pine (`#1B4332`) & Terracotta (`#B84A27`), เมนูซ้ายชั้นเดียว 6 หน้า, ป้ายสถานะ `Observed / Predicted / Simulated` | อ่านง่ายขึ้นมาก สบายตา ตัดอาการ "AI slop" ออกทั้งหมด และไม่สับสนระหว่างค่าที่วัดจริง ค่าทำนาย และค่าจำลอง |
| **เอกสารประกวดและทดสอบ** | เอกสาร v5.3 + Unit Tests 9 ข้อ | เอกสารประกวด **15 ฉบับ** ใน `docs/v6/`, ทะเบียน `data_provenance_registry.json`, **Unit Tests 12/12 ผ่าน**, และ **Streamlit `AppTest` 6/6 หน้า (0 exceptions)** | พร้อมต่อยอดส่งประกวดและรันซ้ำได้ 100% |

---

## 2. ตรวจสอบความครบถ้วนเทียบกับข้อกำหนด (Compliance Audit)

### ส่วนที่ทำครบและตรวจสอบผ่านแล้ว (PASS)

| ข้อกำหนด | สถานะ | หลักฐานยืนยันในระบบ |
|---|---|---|
| **รักษาโครงสร้างเดิม v5.3** (มาตรา 40, Harmonic, 5-Sat STAC, Tests เดิม 9 ข้อ) | **ครบ** | ย้ายเข้า `src/legacy_v53_view.py` (หน้า 06) และรัน `tests/test_core.py` ผ่าน 9/9 ข้อ |
| **Module A — Land Behavioral Intelligence** | **ครบ** | `src/behavior.py` คำนวณ trajectory, seasonal consistency, temporal change, และ uncertainty 0–1 โดยไม่กล่าวหาเลี่ยงภาษีอัตโนมัติ |
| **Module B — Environmental Performance & Non-Circular GEEI** | **ครบ** | `src/environmental.py` คำนวณ LST, NDVI, EVI, SAVI, NDBI, NDMI, canopy, surrounding built-up และแยก `Veg-GEEI` (ไม่ใส่ LST เป็นอินพุต) เพื่อตรวจความเที่ยงตรงภายนอกกับ LST จริง |
| **Module C — Environmental Opportunity Simulation** | **ครบ** | `src/simulation.py` จำลองฉากทัศน์พร้อม 90% PI แยกชัดเจนว่าเป็น **Predicted/Simulated** ไม่ใช่การยืนยันเชิงเหตุผลหลังปลูกจริง |
| **Module D — Investment Prioritization & Baseline Comparison** | **ครบ** | `src/prioritization.py` เทียบกับ Random, Highest-LST, Lowest-NDVI, Largest-Parcel, Population-First และใส่ข้อจำกัดกรรมสิทธิ์ (ไม่สมมติว่าที่เอกชนสร้างสวนสาธารณะได้ทันที) |
| **18 Scientific Validation Experiments (Leakage-Free)** | **ครบ** | `src/experiments.py` + `models/v6_experiment_results.json` รันครบ 18 การทดลองพร้อมรายงานข้อค้นพบเชิงลบ |
| **ระบบทำนายทุก 500×500 ม. (Wall-to-Wall)** | **ครบ** | `scripts/predict_grid_500m.py` (กทม. ตะวันออก 2,150 ช่อง) + `src/grid_500m_engine.py` (สแกนได้ทุกจังหวัด 77 จังหวัด พร้อมแคชเชียงใหม่ 728 ช่อง และขอนแก่น 756 ช่อง) |
| **ระบบทำนายทั่วประเทศไทย (77 จังหวัด / 6 ภูมิภาค)** | **ครบ** | `scripts/predict_thailand_national.py` + `src/thailand_provinces.py` ครบ 21,201 ช่องจริง (~530,025 ตร.กม.) พร้อม Spatial GroupKFold แยกรายภูมิภาค |
| **UI ใหม่อ่านง่าย ไม่เป็น AI Slop** | **ครบ** | `.streamlit/config.toml`, `src/ui_theme.py`, `src/dashboard_v6.py`, `app.py` ผ่าน Streamlit `AppTest` 6/6 หน้า + สลับจังหวัดเชียงใหม่ 500 ม. (0 exceptions) |
| **เอกสารประกวด GENIUS Olympiad 15 ฉบับ** | **มีครบ 15 ไฟล์** | อยู่ใน `docs/v6/` ครบทั้ง 15 ไฟล์ (ดูหมายเหตุด้านล่างเรื่องการอัปเดตตัวเลขทั่วไทยเข้าเอกสาร) |

---

### ส่วนที่ยังมีช่องว่างหรือข้อจำกัดตามจริง (Honest Gaps & Pending Polish)

1. **เอกสาร `docs/v6/*.md` และ `README.md` ยังไม่ได้ซิงก์ตัวเลขรอบล่าสุด (แนะนำให้ทำต่อ):**
   - ไฟล์ 15 ฉบับใน `docs/v6/` ถูกสร้างตอนจบชุดศึกษา 141 จุด (กทม. ตะวันออก) ยังไม่ได้ใส่ผลลัพธ์ชุดใหม่ล่าสุดที่เพิ่งสร้างเสร็จ ได้แก่:
     - ผลระดับประเทศ 21,201 ช่อง 77 จังหวัด (`MAE = 0.777 °C`, `R² = 0.8893`, `Veg-GEEI ρ = -0.7861`)
     - ผลระดับเมือง 500×500 ม. (กทม. ตะวันออก `R² = 0.6258`, เชียงใหม่ `R² = 0.8972`, ขอนแก่น `R² = 0.5642`)
   - `README.md` หน้าแรกของ repo ยังเป็นเนื้อหาเวอร์ชัน v5.3 เดิม
2. **ข้อจำกัดด้านข้อมูลภาครัฐและภาคสนามจริง (Real-World Blockers — ห้ามปลอมข้อมูล):**
   - **โฉนดรายแปลง (กรมที่ดิน) และราคาประเมินรายแปลง (กรมธนารักษ์):** ไม่เปิดให้ดึงอัตโนมัติผ่าน API สาธารณะ (ติด PDPA/สิทธิ์เข้าถึง) ระบบจึงใช้ความหนาแน่นประชากรระดับเขต/จังหวัด (DOPA/NSO) ถ่วงน้ำหนักด้วย ESA WorldCover 10 ม. และระบุข้อจำกัดอย่างชัดเจน
   - **Independent Field Ground-Truth (ลงพื้นที่จริง):** มีแบบฟอร์ม `data/pilot_bkk_18_field_validation.csv` และสคริปต์ประเมินแล้ว แต่ยังต้องให้ผู้วิจัยลงสำรวจพื้นที่จริง (วัดอุณหภูมิ/ถ่ายภาพยืนยัน) เพื่อเพิ่มน้ำหนักความน่าเชื่อถือก่อนวันส่งประกวดจริง
   - **กติกา GENIUS Olympiad Thailand 2027 ฉบับทางการ:** ต้องตรวจเช็กประกาศทางการปี 2027 อีกครั้ง (จำนวนหน้า, รูปแบบโปสเตอร์, กำหนดส่ง) ก่อนจัดรูปเล่มส่งจริง
3. **ข้อค้นพบเชิงลบทางวิทยาศาสตร์ที่ระบบรายงานตรงไปตรงมา (Negative Findings):**
   - การจำแนก 5 คลาสที่ความละเอียด 100 ม. (141 จุด) ได้ Spatial CV Macro-F1 = `0.5803` เพราะคลาส `หญ้า/พุ่มไม้รกร้าง` กับ `เกษตรกรรมชานเมือง` มีสเปกตรัมซ้อนทับกันในหลายฤดู
   - Residual ของโมเดลอุณหภูมิระดับ 100 ม. ยังมี Spatial Autocorrelation ปานกลาง (Moran's I = `0.2235`) และโมเดล 5 กม. ในเขต กทม.–ปริมณฑลมี `R² = 0.4405` เนื่องจากความละเอียดหยาบเกินกว่าความหลากหลายในเมือง ซึ่งเป็นเหตุผลทางวิทยาศาสตร์ที่ยืนยันความจำเป็นของโหมด **500×500 ม.** (ซึ่งเพิ่ม `R²` เป็น `0.6258` ใน กทม. และ `0.8972` ในเชียงใหม่)

---

## 3. สรุปตัวเลขผลลัพธ์จริงที่ตรวจสอบแล้ว (Verified Metrics)

### ก. ระดับทั่วประเทศไทย (21,201 ช่อง 5×5 กม. • 77 จังหวัด • ~530,025 ตร.กม.)
- **Spatial GroupKFold (55×55 กม., 235 บล็อก):** `MAE = 0.777 °C` | `RMSE = 1.007 °C` | **`R² = 0.8893`** | `MBE = +0.003 °C`
- **ความแม่นยำแยกรายภูมิภาค:**
  - ภาคกลาง: `MAE 0.84 °C`, `R² 0.9041`
  - ภาคเหนือ: `MAE 0.72 °C`, `R² 0.8811`
  - ภาคตะวันออกเฉียงเหนือ: `MAE 0.70 °C`, `R² 0.7769` (ร้อนสุดในฤดูแล้ง เฉลี่ย `36.57 °C`)
  - ภาคตะวันออก: `MAE 0.94 °C`, `R² 0.7024`
  - ภาคใต้: `MAE 0.83 °C`, `R² 0.6964` (เย็นสุด เฉลี่ย `28.42 °C`)
  - กรุงเทพฯ และปริมณฑล: `MAE 1.07 °C`, `R² 0.4405`
- **External Validity (Non-Circular Veg-GEEI vs MODIS LST):** `Spearman ρ = -0.7861` (`p ≈ 0`)
- **Top-20% Investment Prioritization (4,240 ช่อง):** ดีกว่า Random **`+227.0%`**, ดีกว่า Pop-First **`+81.1%`**, ดีกว่า Lowest-NDVI **`+63.7%`**, ดีกว่า Highest-LST **`+6.7%`**

### ข. ระดับเมือง 500×500 ม. (Sentinel-2 + Landsat 8/9 + ESA WorldCover + DEM)
| พื้นที่ | จำนวนช่อง | พื้นที่จริง | Spatial CV MAE | Spatial CV R² | Veg-GEEI vs LST (ρ) | LST เฉลี่ย |
|---|---:|---:|---:|---:|---:|---:|
| **กรุงเทพฯ ตะวันออก** (บางนา ประเวศ มีนบุรี ลาดกระบัง) | 2,150 | 537.5 ตร.กม. | 1.118 °C | 0.6258 | -0.698 | 36.7 °C |
| **เชียงใหม่** (เขตเมืองและรอบนอก, UTM 47N) | 728 | 182.0 ตร.กม. | 0.676 °C | 0.8972 | -0.785 | 36.23 °C |
| **ขอนแก่น** (เขตเมืองและรอบนอก, UTM 48N) | 756 | 189.0 ตร.กม. | 1.650 °C | 0.5642 | -0.625 | 40.94 °C |
| **อีก 74 จังหวัดทั่วไทย** | ~650–780/จว. | ~160–195 ตร.กม. | สแกนสดพร้อมแคชจากหน้า 02 | ตรวจสดอัตโนมัติ | ตรวจสดอัตโนมัติ | ข้อมูลจริง |

### ค. ระดับรายแปลง 100 ม. (141 จุดศึกษาจริง กรุงเทพฯ ตะวันออก, 2023–2026)
- **Land Classification (Spatial GroupKFold):** Macro-F1 = `0.5803` (95% CI `[0.4756, 0.6648]`), Balanced Accuracy = `0.5914`, ECE = `0.0642`
- **GEEI Validation:** Weight sensitivity 200 รอบ `ρ = 0.9884`, Non-circular vs Landsat LST `ρ = -0.4932` (`p = 1.88e-09`), พบแปลง "เขียวแต่ร้อน" (Apparent-green-but-hot) `48` จุด
- **Thermal Prediction & Simulation:** Spatial CV `MAE = 1.501 °C`, `R² = 0.4523`, PI90 Coverage = `89.4%`, จำลอง Pocket Park เฉลี่ย `ΔLST = -1.00 °C` (90% PI `[-2.58, -0.20] °C`)
- **Prioritization Benchmark (Top-20%):** ดีกว่า Random **`+230.7%`** และดีกว่า Highest-LST **`+10.9%`**

---

## 4. รายการไฟล์สำคัญที่เพิ่มและปรับปรุงใน v6.0

- **Core Research Modules:** `src/behavior.py`, `src/environmental.py`, `src/simulation.py`, `src/prioritization.py`, `src/experiments.py`
- **All-Thailand & 500m Engines:** `src/thailand_provinces.py`, `src/grid_500m_engine.py`, `scripts/predict_thailand_national.py`, `scripts/predict_grid_500m.py`, `scripts/scan_province_500m.py`
- **Swiss-Editorial UI:** `.streamlit/config.toml`, `src/ui_theme.py`, `src/dashboard_v6.py`, `src/legacy_v53_view.py`, `app.py`
- **Verified Outputs:** `data/thailand_v6_national_predictions.csv`, `data/thailand_v6_national_summary.json`, `data/eastern_bangkok_500m_predictions.csv`, `data/city_500m_cache/`, `models/v6_experiment_results.json`, `data/data_provenance_registry.json`
- **Competition Deliverables & Tests:** `docs/v6/*.md` (15 ไฟล์), `tests/test_v6_modules.py`

---

## 5. สิ่งที่แนะนำให้ทำต่อเป็นลำดับถัดไป (Next Steps)

1. **อัปเดต `README.md` และ `scripts/generate_v6_deliverables.py`** ให้ดึงตัวเลขระดับประเทศ 77 จังหวัด (21,201 ช่อง) และ 500×500 ม. (กทม. + เชียงใหม่ + ขอนแก่น) เข้าไปในรายงาน 15 ฉบับใน `docs/v6/` โดยอัตโนมัติ
2. **พรีสแกน 500×500 ม. เพิ่มอีก 2–3 เมืองหลักต่างภูมิภาค** เช่น ภูเก็ต / สงขลา (ภาคใต้) และ ชลบุรี (ภาคตะวันออก) เพื่อใช้โชว์กรรมการตอนนำเสนอสดโดยไม่ต้องรอโหลด
3. **ลงตรวจภาคสนามจริง (Field Ground-Truth)** อย่างน้อย 15–20 พิกัดจากกลุ่ม Tier 1 และกลุ่ม "เขียวแต่ร้อน" เพื่อนำมาปิดช่องว่างด้าน Ground-Truth Validation ก่อนส่งประกวด **GENIUS Olympiad Thailand 2027**

---

## 6. คำสั่งรันและตรวจสอบระบบซ้ำ (Reproducibility Commands)

```powershell
Set-Location 'D:\Projects\idle-land-mapper'

# 1. รัน Unit Tests ทั้งหมด (12 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. รันโมเดลระดับประเทศจากแคช (ใช้เวลา ~15 วินาที) หรือดึงดาวเทียมใหม่ทั้งหมด
.\.venv\Scripts\python.exe -u scripts\predict_thailand_national.py --from-cache

# 3. สแกน 500x500 ม. เพิ่มเติมสำหรับจังหวัดใดก็ได้
.\.venv\Scripts\python.exe -u scripts\scan_province_500m.py ภูเก็ต ชลบุรี สงขลา

# 4. เปิดหน้าเว็บ Dashboard
.\.venv\Scripts\streamlit.exe run app.py
```
