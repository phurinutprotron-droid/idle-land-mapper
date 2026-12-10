# คู่มือสมัครและเชื่อมต่อ Google Earth Engine (GEE) เพื่อดึงข้อมูลดาวเทียมจริง

โปรเจกต์ **Idle Land Mapper** สามารถรันได้ทันทีใน **โหมด Demo** โดยไม่ต้องมีบัญชี GEE แต่เมื่อต้องการเปลี่ยนไปใช้ภาพถ่ายดาวเทียมจริง (**Sentinel-2, Sentinel-1 SAR และ Dynamic World**) ให้ทำตามขั้นตอนนี้ครับ

---

## ขั้นที่ 1: สมัคร Google Earth Engine (ฟรีสำหรับงานวิจัย/การศึกษา)
1. ไปที่ [https://code.earthengine.google.com/register](https://code.earthengine.google.com/register) และล็อกอินด้วยบัญชี Google
2. เลือกใช้งานแบบ **Unpaid / Non-commercial** (เช่น Research / Academic / Student Project)
3. สร้าง **Google Cloud Project** ใหม่ (หรือเลือกโปรเจกต์ที่มีอยู่) แล้วจด **`PROJECT_ID`** ไว้ (เช่น `idle-land-bkk-2026`)
4. รอระบบอนุมัติ (ปกติใช้เวลาไม่กี่นาทีถึง 1 วัน)

---

## ขั้นที่ 2: ยืนยันตัวตนบนเครื่องคอมพิวเตอร์
เปิด PowerShell ในโฟลเดอร์โปรเจกต์ `idle-land-mapper` แล้วรัน:

```powershell
uv run earthengine authenticate
```

เบราว์เซอร์จะเปิดขึ้นมาให้ล็อกอินบัญชี Google และอนุญาตสิทธิ์เชื่อมต่อกับ Earth Engine

---

## ขั้นที่ 3: ทดสอบเชื่อมต่อกับ AOI ฝั่งตะวันออก กทม.
รันคำสั่งด้านล่างโดยแทน `YOUR_GEE_PROJECT_ID` ด้วย Project ID ของคุณ:

```powershell
uv run python -m src.gee_pipeline --district prawet --project YOUR_GEE_PROJECT_ID
```

ถ้าสำเร็จจะแสดงข้อความ:
`Connected to GEE! Built 60 monthly composites for prawet.`

---

## ขั้นที่ 4: การเตรียมชุดข้อมูลจริง (Ground Truth) เพื่อแทนโหมด Demo
1. เปิด **Google Earth Pro** หรือ **QGIS** ซูมดูพื้นที่เขตประเวศ / บางนา / มีนบุรี และดูภาพย้อนหลัง 5 ปี (Historical Imagery)
2. ปักหมุดแปลงตัวอย่าง ~200–500 จุด แล้วบันทึกเป็น CSV ที่มีคอลัมน์:
   `parcel_id, district_code, lat, lon, area_rai, est_price_per_sqw, urban_surround_ratio, true_class`
3. เรียกฟังก์ชัน `sample_points_from_gee()` ใน [src/gee_pipeline.py](../src/gee_pipeline.py) เพื่อดึงอนุกรมเวลา 60 เดือนของ Sentinel-2 NDVI, Sentinel-1 SAR และ Dynamic World ออกมาเป็น `ts_df`
4. ส่ง `parcels_df` และ `ts_df` เข้า `extract_parcel_features()` → `train_and_score()` → `annotate_tax_gap()` ได้ทันทีโดยไม่ต้องแก้โค้ดส่วน ML หรือ Dashboard!
