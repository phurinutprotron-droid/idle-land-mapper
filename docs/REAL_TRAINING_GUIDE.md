# คู่มือเทรนและวัดความแม่นยำจริงจากพิกัด Ground Truth (1 ดาวเทียม vs 5 ดาวเทียม)

## ขั้นที่ 1: เตรียมไฟล์พิกัดจริง
ใช้ [data/real_labels_template.csv](../data/real_labels_template.csv) เป็นตัวอย่างโครงสร้างไฟล์ พิกัดตัวอย่างใช้ทดลองรันสคริปต์ได้ ป้ายกำกับบางแถวเป็นสมมติฐาน เช่น แปลงที่มีพืชบางและกำกับว่าเสี่ยงทำเกษตรบังหน้า ควรตรวจสอบกับบันทึกการลงพื้นที่หรือหลักฐานการใช้ประโยชน์จริงก่อนนำไปรวมในการวัดความแม่นยำ โดยเฉพาะเมื่อภาพดาวเทียมแยกสวนสาธารณะ พื้นที่พักแปลง หรือเกษตรที่ดูแลไม่สม่ำเสมอได้ยาก

* `parcel_id`: รหัสแปลง (เช่น `REAL-013`)
* `lat`, `lon`: พิกัดกลางแปลง (WGS84)
* `district_code`: รหัสโซน (เช่น `bkk_east`, `pathumthani`, `chonburi`, `chiangmai`, `phuket_andaman`)
* `area_rai`: เนื้อที่โดยประมาณ (ไร่)
* `est_price_per_sqw`: ราคาประเมินโซน (บาท/ตร.ว.)
* `true_class`: ระบุคลาสจริง (`active_agriculture`, `short_term_fallow`, `idle_abandoned`, `suspected_tax_farming`, `built_up`)

## ขั้นที่ 2: รันดึงข้อมูลจริงจาก 5 ดาวเทียม + เทรนและเทียบผล (Ablation Study)
```powershell
cd D:\Projects\idle-land-mapper
$env:UV_CACHE_DIR = "D:\uv-cache"
uv run python scripts/train_from_real_labels.py --csv data/real_labels_template.csv
```

ระบบจะ:
1. ดึงข้อมูลจริงจากทั้ง **5 ดาวเทียม** (Sentinel-2 + Sentinel-1 SAR + Landsat 8/9 Thermal + Copernicus DEM + ESA WorldCover) และแคชไว้ที่ `data/real_5sat_features.csv`
2. รัน Cross-Validation เทียบ **Model A (Sentinel-2 อย่างเดียว)** vs **Model B (5 ดาวเทียมรวม)** และพิมพ์ค่า `Accuracy` กับ `Macro-F1` ที่เพิ่มขึ้นจริง
3. ทดสอบชุดหลายแหล่งข้อมูลและ SVM ที่ใช้เฉพาะข้อมูลจากดาวเทียมและแผนที่ โดยกันออกทีละโซน (leave-one-district-out) เพื่อดูผลในพื้นที่ที่โมเดลไม่ได้เห็นระหว่างฝึก
4. บันทึกโมเดลชุดหลายแหล่งข้อมูลที่ `models/idle_land_real_5sat.joblib` และรายงานผลรวมถึง Recall รายคลาสที่ `models/real_ablation_report.json`

*(หากต้องการจูนโมเดลซ้ำโดยไม่ต้องดึงดาวเทียมใหม่ ให้เติม `--use-cache` ต่อท้ายคำสั่ง)*

## วัดเป้า Accuracy 90% ด้วยชุดทดสอบแยก

เตรียมไฟล์ฝึกและไฟล์ทดสอบจากป้ายกำกับที่ยืนยันแล้ว ให้ชุดทดสอบครอบคลุมทุกคลาสและใช้คนละโซนกับชุดฝึก ทั้งสองไฟล์ใช้คอลัมน์ตามไฟล์ตัวอย่าง เก็บชุดทดสอบไว้จนกว่าจะเลือกฟีเจอร์และวิธีฝึกเสร็จ

```powershell
uv run python scripts/train_from_real_labels.py --csv data/train_verified.csv --cache data/train_verified_features.csv --holdout-csv data/holdout_verified.csv --holdout-cache data/holdout_verified_features.csv
```

สคริปต์ประเมิน SVM บนชุดทดสอบแยกและนับจุดที่ดึงข้อมูลไม่ได้ไว้ในตัวหารของเป้า 90% รายงานแสดงจำนวนตัวอย่าง ผลรายคลาส และอัตราการดึงข้อมูลสำเร็จ ผลจากชุดตัวอย่างปัจจุบันเป็นการทดลอง และค่า `target_reached_on_holdout` จะยังไม่มีผลประเมินจนกว่าจะมีชุดทดสอบแยก
