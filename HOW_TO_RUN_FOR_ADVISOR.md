# คู่มือสำหรับอาจารย์ผู้ตรวจสอบ — Idle Land Mapper 6.0 (All-Thailand Edition)

> **โปรเจกต์:** Idle Land Mapper 6.0 — Environmental Opportunity Mapping, Prescriptive Planting AI & Forest Encroachment Screening  
> **ข้อมูลทั้งหมด:** ข้อมูลดาวเทียมเปิดจริง 100% (NASA MODIS, Sentinel-2, Landsat 8/9, Sentinel-1 SAR, ESA WorldCover 10m, Copernicus DEM) ไม่มีข้อมูลสังเคราะห์ในผลวิจัย

---

## 1. เอกสารสำคัญที่แนะนำให้อาจารย์ตรวจก่อน

1. **เค้าโครงและระเบียบวิธีวิจัย:**  
   `docs/v6/RESEARCH_PROPOSAL.md` และ `docs/v6/METHODOLOGY.md`
2. **ผลทดลองวิทยาศาสตร์ครบ 18 การทดลอง + ทั่วไทย 77 จังหวัด:**  
   `docs/v6/EXPERIMENT_RESULTS.md`
3. **รูปกราฟความละเอียดสูง 300 DPI ทั้ง 7 รูป:**  
   โฟลเดอร์ `docs/v6/figures/` (`fig01` ถึง `fig07`)
4. **การทบทวนวรรณกรรม (DOI จริงครบทุกฉบับ):**  
   `docs/v6/LITERATURE_REVIEW.md`
5. **ทะเบียนแหล่งที่มาข้อมูล (STAC Item IDs ครบทุกฉาก) และข้อจำกัด/ข้อค้นพบเชิงลบ:**  
   `docs/v6/DATA_PROVENANCE.md` และ `docs/v6/LIMITATIONS.md`
6. **สรุปภาพรวมผลลัพธ์ทั้งหมด:**  
   `docs/v6/FINAL_SUMMARY_REPORT.md`

---

## 2. วิธีเปิดใช้งานหน้าเว็บ Dashboard บนคอมพิวเตอร์อาจารย์ (หลังแตกไฟล์ ZIP)

**สิ่งที่ต้องมีในเครื่อง:** `Python 3.10` ขึ้นไป (เช็กได้ด้วยคำสั่ง `python --version`) และอินเทอร์เน็ตสำหรับติดตั้งไลบรารีครั้งแรก (ชุดข้อมูลหลักทั้ง 77 จังหวัดถูกบันทึกไว้ในโฟลเดอร์ `data/` เปิดดูได้ทันที)

### วิธีที่ 1: ง่ายที่สุดสำหรับ Windows (ดับเบิลคลิกครั้งเดียว)
1. แตกไฟล์ `idle-land-mapper-v6.0-advisor-review.zip`
2. เปิดเข้าไปในโฟลเดอร์ `idle-land-mapper`
3. ดับเบิลคลิกไฟล์ **`RUN_DASHBOARD.bat`**
   - รอบแรกระบบจะสร้าง `.venv` และติดตั้งแพ็กเกจจาก `requirements.txt` ให้อัตโนมัติ (ใช้เวลาประมาณ 1–2 นาที)
   - จากนั้นเว็บเบราว์เซอร์จะเปิดหน้า **Idle Land Mapper 6.0** ที่ `http://localhost:8501` ทันที

### วิธีที่ 2: รันผ่าน Terminal / PowerShell (ใช้ได้ทั้ง Windows และ macOS)

**บน Windows (PowerShell / Command Prompt):**
```powershell
cd idle-land-mapper
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

**บน macOS / Linux:**
```bash
cd idle-land-mapper
chmod +x run_dashboard.sh
./run_dashboard.sh
```

### วิธีที่ 3: กรณีเครื่องอาจารย์ติดตั้ง `uv` ไว้แล้ว
```powershell
cd idle-land-mapper
uv sync
uv run streamlit run app.py
```

---

## 3. วิธีตรวจสอบความถูกต้องของโค้ดและข้อมูล (Automated Unit Tests)

อาจารย์สามารถรันชุดทดสอบอัตโนมัติ (ตรวจโมดูล A–D, ความสมบูรณ์ของกริด 500 ม., กริด 77 จังหวัดทั่วไทย, Module E Submodular Optimizer และ Module F ตรวจจับการรุกป่า) ได้ด้วยคำสั่งเดียว:

```powershell
# Windows
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# macOS / Linux
.venv/bin/python -m unittest discover -s tests -v
```

---

## 4. โครงสร้างหน้าเว็บทั้ง 7 หน้า (เมนูแถบด้านซ้าย)

| หน้า | เนื้อหาที่ตรวจสอบได้ |
|---|---|
| **01 แผนที่ทำนายทั่วไทย (77 จังหวัด)** | ข้อมูลจริง 21,201 ช่อง (~530,025 ตร.กม.), Spatial GroupKFold `R² = 0.8893`, `MAE = 0.777 °C`, อันดับ 77 จังหวัด |
| **02 เจาะลึก 500×500 ม. (เลือกจังหวัดได้)** | เปิดดูกทม. ตะวันออก (2,150 ช่อง), เชียงใหม่ (728 ช่อง), ขอนแก่น (756 ช่อง) ได้ทันที และกดสแกนสดได้ครบ 77 จังหวัด |
| **03 แนะนำจุดปลูกจริง (ลดร้อน + คาร์บอน)** | **Module E:** ปรับจำนวนจุด $K$ และสัดส่วนลดร้อน–คาร์บอน $\lambda_C$ ดูรัศมีความเย็นแผ่วงกว้าง + คาร์บอน IPCC/อบก. + เทียบ 4 วิธีเดิม + สูตร LaTeX |
| **04 ตรวจจับรุกพื้นที่ป่าทั่วไทย (77 จว.)** | **Module F:** ติดตามป่า 14,367 ช่อง (2020–2025), ป้องกัน False Positive ป่าผลัดใบ + Burned Area/Fire + ปุ่มซูมตรวจ Sentinel-2 ก่อน–หลัง 20 ม. |
| **05 ตรวจรายแปลง & อนุกรมเวลา** | เจาะลึก 141 จุดศึกษาจริงย้อนหลัง 4 ปี (2023–2026) พิสูจน์ "เขียว ≠ เย็น" |
| **06 จำลองลดร้อน & จัดลำดับลงทุน** | เปรียบเทียบฉากทัศน์ลดร้อนและ Benchmark 5 Baselines |
| **07 ผลวิจัย 18 การทดลอง & แหล่งข้อมูล** | ตารางผล 18 การทดลอง, ข้อค้นพบเชิงลบ (Negative Findings), Data Provenance Registry |

---

## 5. ประเด็นที่เตรียมขอคำแนะนำจากอาจารย์
1. **การเก็บข้อมูลภาคสนาม (Field Ground-Truth):** ชุด 141 จุดปัจจุบันอิงฐาน ESA WorldCover 10 ม. — วางแผนลงสำรวจภาคสนามจริง 15–25 จุดใน กทม. ตะวันออก (ถ่ายภาพ + วัดอุณหภูมิพื้นผิว/อากาศจริง) เพื่อเสริม Independent Ground-Truth
2. **การตรวจสอบความแม่นยำระบบตรวจจับการรุกป่า (Module F):** วางแผนเทียบผลพิกัดแจ้งเตือนกับข้อมูลแนวเขตป่าอนุรักษ์/ป่าสงวนทางการและภาพถ่ายความละเอียดสูงเพิ่มเติม
