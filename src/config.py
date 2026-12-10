"""Configuration for All of Thailand (6 Regions, 24 Strategic Zones) + Treasury Dept. price ranges."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class DistrictConfig:
    code: str
    name_th: str
    name_en: str
    subregion: str
    # (min_lon, min_lat, max_lon, max_lat)
    bbox: Tuple[float, float, float, float]
    price_sqw_range: Tuple[int, int]
    base_urban_ratio: float
    # (active_agriculture, short_term_fallow, idle_abandoned, suspected_tax_farming)
    class_probs: Tuple[float, float, float, float]
    reference_roads: str


DISTRICTS: Dict[str, DistrictConfig] = {
    # --- 1. กรุงเทพฯ และปริมณฑล (6 โซน) ---
    "bkk_east": DistrictConfig(
        code="bkk_east",
        name_th="กทม. ตะวันออก (บางนา–ประเวศ–มีนบุรี)",
        name_en="East Bangkok",
        subregion="กรุงเทพฯ และปริมณฑล",
        bbox=(100.605, 13.655, 100.785, 13.835),
        price_sqw_range=(45_000, 210_000),
        base_urban_ratio=0.72,
        class_probs=(0.14, 0.14, 0.32, 0.40),
        reference_roads="บางนา-ตราด, ศรีนครินทร์, อ่อนนุช, รามอินทรา",
    ),
    "bkk_nw": DistrictConfig(
        code="bkk_nw",
        name_th="กทม. เหนือ–ตะวันตก (สายไหม–ทวีวัฒนา)",
        name_en="North & West Bangkok",
        subregion="กรุงเทพฯ และปริมณฑล",
        bbox=(100.340, 13.700, 100.660, 13.925),
        price_sqw_range=(35_000, 135_000),
        base_urban_ratio=0.68,
        class_probs=(0.18, 0.14, 0.30, 0.38),
        reference_roads="พุทธมณฑล, บรมราชชนนี, สายไหม, วัชรพล",
    ),
    "nonthaburi": DistrictConfig(
        code="nonthaburi",
        name_th="นนทบุรี (บางใหญ่–ปากเกร็ด–ไทรน้อย)",
        name_en="Nonthaburi",
        subregion="กรุงเทพฯ และปริมณฑล",
        bbox=(100.280, 13.820, 100.530, 14.010),
        price_sqw_range=(22_000, 115_000),
        base_urban_ratio=0.62,
        class_probs=(0.24, 0.15, 0.28, 0.33),
        reference_roads="กาญจนาภิเษก, รัตนาธิเบศร์, ชัยพฤกษ์",
    ),
    "pathumthani": DistrictConfig(
        code="pathumthani",
        name_th="ปทุมธานี (รังสิต–คลองหลวง–ลำลูกกา)",
        name_en="Pathum Thani",
        subregion="กรุงเทพฯ และปริมณฑล",
        bbox=(100.520, 13.930, 100.880, 14.160),
        price_sqw_range=(15_000, 90_000),
        base_urban_ratio=0.55,
        class_probs=(0.24, 0.16, 0.28, 0.32),
        reference_roads="รังสิต–นครนายก, พหลโยธิน, ลำลูกกา",
    ),
    "samutprakan": DistrictConfig(
        code="samutprakan",
        name_th="สมุทรปราการ (บางพลี–บางบ่อ)",
        name_en="Samut Prakan",
        subregion="กรุงเทพฯ และปริมณฑล",
        bbox=(100.600, 13.520, 100.920, 13.660),
        price_sqw_range=(20_000, 105_000),
        base_urban_ratio=0.60,
        class_probs=(0.20, 0.15, 0.33, 0.32),
        reference_roads="เทพารักษ์, บางนา-ตราด, สุขุมวิทสายเก่า",
    ),
    "nakhonpathom_skn": DistrictConfig(
        code="nakhonpathom_skn",
        name_th="นครปฐม–สมุทรสาคร",
        name_en="Nakhon Pathom & Samut Sakhon",
        subregion="กรุงเทพฯ และปริมณฑล",
        bbox=(99.960, 13.540, 100.320, 14.020),
        price_sqw_range=(12_000, 68_000),
        base_urban_ratio=0.46,
        class_probs=(0.37, 0.18, 0.23, 0.22),
        reference_roads="เพชรเกษม, พระราม 2, บรมราชชนนี",
    ),
    # --- 2. ภาคกลาง (4 โซน) ---
    "ayutthaya": DistrictConfig(
        code="ayutthaya",
        name_th="พระนครศรีอยุธยา (วังน้อย–บางปะอิน)",
        name_en="Ayutthaya",
        subregion="ภาคกลาง",
        bbox=(100.400, 14.180, 100.780, 14.520),
        price_sqw_range=(6_000, 42_000),
        base_urban_ratio=0.38,
        class_probs=(0.40, 0.20, 0.24, 0.16),
        reference_roads="สายเอเชีย, พหลโยธิน, โรจนะ",
    ),
    "saraburi": DistrictConfig(
        code="saraburi",
        name_th="สระบุรี–ลพบุรี–นครนายก",
        name_en="Saraburi / Lop Buri / Nakhon Nayok",
        subregion="ภาคกลาง",
        bbox=(100.650, 14.200, 101.250, 14.900),
        price_sqw_range=(3_000, 30_000),
        base_urban_ratio=0.32,
        class_probs=(0.44, 0.20, 0.24, 0.12),
        reference_roads="มิตรภาพ, พหลโยธิน, สุวรรณศร",
    ),
    "suphanburi": DistrictConfig(
        code="suphanburi",
        name_th="สุพรรณบุรี–อ่างทอง–สิงห์บุรี",
        name_en="Suphan Buri / Ang Thong",
        subregion="ภาคกลาง",
        bbox=(99.880, 14.180, 100.480, 14.950),
        price_sqw_range=(1_500, 15_000),
        base_urban_ratio=0.22,
        class_probs=(0.55, 0.22, 0.18, 0.05),
        reference_roads="ทางหลวง 340, สายเอเชีย",
    ),
    "nakhonsawan": DistrictConfig(
        code="nakhonsawan",
        name_th="นครสวรรค์–ชัยนาท–อุทัยธานี",
        name_en="Nakhon Sawan & Upper Central",
        subregion="ภาคกลาง",
        bbox=(99.750, 15.050, 100.450, 15.850),
        price_sqw_range=(1_200, 18_000),
        base_urban_ratio=0.24,
        class_probs=(0.54, 0.22, 0.19, 0.05),
        reference_roads="พหลโยธิน, ทางหลวง 117",
    ),
    # --- 3. ภาคตะวันออก / EEC (3 โซน) ---
    "chonburi": DistrictConfig(
        code="chonburi",
        name_th="ชลบุรี (ศรีราชา–พัทยา–บางแสน / EEC)",
        name_en="Chon Buri (EEC)",
        subregion="ภาคตะวันออก (EEC)",
        bbox=(100.880, 12.820, 101.250, 13.450),
        price_sqw_range=(20_000, 150_000),
        base_urban_ratio=0.60,
        class_probs=(0.20, 0.15, 0.30, 0.35),
        reference_roads="สุขุมวิท, มอเตอร์เวย์สาย 7, ทางหลวง 331",
    ),
    "rayong": DistrictConfig(
        code="rayong",
        name_th="ระยอง (มาบตาพุด–ปลวกแดง / EEC)",
        name_en="Rayong (EEC)",
        subregion="ภาคตะวันออก (EEC)",
        bbox=(101.100, 12.640, 101.650, 13.080),
        price_sqw_range=(8_000, 55_000),
        base_urban_ratio=0.45,
        class_probs=(0.32, 0.18, 0.28, 0.22),
        reference_roads="ทางหลวง 36, สุขุมวิท, ปลวกแดง",
    ),
    "chachoengsao_east": DistrictConfig(
        code="chachoengsao_east",
        name_th="ฉะเชิงเทรา–ปราจีนบุรี–จันทบุรี",
        name_en="Chachoengsao / Prachin / Chanthaburi",
        subregion="ภาคตะวันออก (EEC)",
        bbox=(101.000, 12.600, 102.200, 14.050),
        price_sqw_range=(3_500, 35_000),
        base_urban_ratio=0.34,
        class_probs=(0.45, 0.18, 0.23, 0.14),
        reference_roads="ทางหลวง 304, สุขุมวิท, บางปะกง",
    ),
    # --- 4. ภาคเหนือ (3 โซน) ---
    "chiangmai": DistrictConfig(
        code="chiangmai",
        name_th="เชียงใหม่–ลำพูน (วงแหวน–สันทราย–หางดง)",
        name_en="Chiang Mai & Lamphun",
        subregion="ภาคเหนือ",
        bbox=(98.850, 18.550, 99.180, 18.960),
        price_sqw_range=(10_000, 95_000),
        base_urban_ratio=0.52,
        class_probs=(0.28, 0.16, 0.28, 0.28),
        reference_roads="วงแหวนรอบนอก, ซูเปอร์ไฮเวย์, เชียงใหม่–หางดง",
    ),
    "chiangrai": DistrictConfig(
        code="chiangrai",
        name_th="เชียงราย–พะเยา–แพร่–น่าน",
        name_en="Upper North",
        subregion="ภาคเหนือ",
        bbox=(99.700, 18.700, 100.650, 20.150),
        price_sqw_range=(1_500, 22_000),
        base_urban_ratio=0.25,
        class_probs=(0.50, 0.22, 0.21, 0.07),
        reference_roads="พหลโยธิน, ทางหลวง 1020",
    ),
    "phitsanulok": DistrictConfig(
        code="phitsanulok",
        name_th="พิษณุโลก–ลำปาง–ตาก–สุโขทัย",
        name_en="Lower North",
        subregion="ภาคเหนือ",
        bbox=(99.200, 16.550, 100.450, 18.300),
        price_sqw_range=(2_000, 28_000),
        base_urban_ratio=0.28,
        class_probs=(0.48, 0.22, 0.22, 0.08),
        reference_roads="ทางหลวง 11, ทางหลวง 12, พหลโยธิน",
    ),
    # --- 5. ภาคตะวันออกเฉียงเหนือ / อีสาน (4 โซน) ---
    "korat": DistrictConfig(
        code="korat",
        name_th="นครราชสีมา (เมืองโคราช–ปากช่อง/เขาใหญ่)",
        name_en="Nakhon Ratchasima & Khao Yai",
        subregion="ภาคตะวันออกเฉียงเหนือ",
        bbox=(101.350, 14.550, 102.250, 15.100),
        price_sqw_range=(6_000, 65_000),
        base_urban_ratio=0.44,
        class_probs=(0.34, 0.18, 0.26, 0.22),
        reference_roads="มิตรภาพ, ธนะรัชต์ (เขาใหญ่), มอเตอร์เวย์ M6",
    ),
    "khonkaen": DistrictConfig(
        code="khonkaen",
        name_th="ขอนแก่น–มหาสารคาม–ร้อยเอ็ด",
        name_en="Khon Kaen & Central Isan",
        subregion="ภาคตะวันออกเฉียงเหนือ",
        bbox=(102.650, 16.050, 103.650, 16.650),
        price_sqw_range=(4_000, 50_000),
        base_urban_ratio=0.40,
        class_probs=(0.40, 0.20, 0.24, 0.16),
        reference_roads="มิตรภาพ, มะลิวัลย์, เลี่ยงเมืองขอนแก่น",
    ),
    "udonthani": DistrictConfig(
        code="udonthani",
        name_th="อุดรธานี–หนองคาย–สกลนคร",
        name_en="Upper Isan",
        subregion="ภาคตะวันออกเฉียงเหนือ",
        bbox=(102.550, 17.150, 103.850, 17.900),
        price_sqw_range=(3_000, 40_000),
        base_urban_ratio=0.34,
        class_probs=(0.46, 0.20, 0.23, 0.11),
        reference_roads="มิตรภาพ (อุดร–หนองคาย), ทางหลวง 22",
    ),
    "ubon": DistrictConfig(
        code="ubon",
        name_th="อุบลราชธานี–บุรีรัมย์–สุรินทร์",
        name_en="Lower Isan",
        subregion="ภาคตะวันออกเฉียงเหนือ",
        bbox=(103.050, 14.800, 105.050, 15.400),
        price_sqw_range=(2_000, 32_000),
        base_urban_ratio=0.30,
        class_probs=(0.48, 0.22, 0.21, 0.09),
        reference_roads="ทางหลวง 24, ชยางกูร, แจ้งสนิท",
    ),
    # --- 6. ภาคใต้ และภาคตะวันตก (4 โซน) ---
    "phuket_andaman": DistrictConfig(
        code="phuket_andaman",
        name_th="ภูเก็ต–พังงา–กระบี่ (อันดามัน)",
        name_en="Phuket / Phang Nga / Krabi",
        subregion="ภาคใต้ และตะวันตก",
        bbox=(98.260, 7.780, 98.980, 8.450),
        price_sqw_range=(30_000, 220_000),
        base_urban_ratio=0.62,
        class_probs=(0.20, 0.12, 0.30, 0.38),
        reference_roads="เทพกระษัตรี, หาดป่าตอง/เชิงทะเล, อ่าวนาง",
    ),
    "hatyai_samui": DistrictConfig(
        code="hatyai_samui",
        name_th="สงขลา (หาดใหญ่)–สุราษฎร์ธานี",
        name_en="Hat Yai & Surat Thani",
        subregion="ภาคใต้ และตะวันตก",
        bbox=(99.250, 6.950, 100.620, 9.250),
        price_sqw_range=(8_000, 85_000),
        base_urban_ratio=0.48,
        class_probs=(0.34, 0.16, 0.26, 0.24),
        reference_roads="กาญจนวนิช (หาดใหญ่), เพชรเกษม, สุราษฎร์–สมุย",
    ),
    "lower_south": DistrictConfig(
        code="lower_south",
        name_th="นครศรีธรรมราช–ตรัง–พัทลุง–ชายแดนใต้",
        name_en="Lower South",
        subregion="ภาคใต้ และตะวันตก",
        bbox=(99.600, 6.450, 101.650, 8.550),
        price_sqw_range=(2_500, 28_000),
        base_urban_ratio=0.28,
        class_probs=(0.54, 0.18, 0.20, 0.08),
        reference_roads="ทางหลวง 401, ทางหลวง 41, เพชรเกษม",
    ),
    "west_huahin": DistrictConfig(
        code="west_huahin",
        name_th="ประจวบฯ (หัวหิน)–เพชรบุรี–ราชบุรี–กาญจนบุรี",
        name_en="West Thailand (Hua Hin / Ratchaburi)",
        subregion="ภาคใต้ และตะวันตก",
        bbox=(99.450, 12.450, 100.050, 14.150),
        price_sqw_range=(8_000, 80_000),
        base_urban_ratio=0.44,
        class_probs=(0.35, 0.17, 0.26, 0.22),
        reference_roads="เพชรเกษม (หัวหิน–ชะอำ), แสงชูโต",
    ),
}

# Statutory minimum tree density per rai (ประกาศ กค./มท. ฉบับที่ 3 บัญชีแนบท้าย ก)
STATUTORY_CROP_MINIMUMS: Dict[str, int] = {
    "กล้วย (น้ำว้า/หอม/ไข่)": 200,
    "มะนาว": 50,
    "มะม่วง": 20,
    "มะพร้าว": 20,
}

MIN_AGRI_COVERAGE_PCT = 75.0
MIN_CONTINUITY_RATIO = 0.65

# National real-world coordinates for Live Sentinel-2 STAC inspection across all 6 regions
LIVE_PRESET_LOCATIONS: Dict[str, Tuple[float, float]] = {
    "กทม. บางนา–ศรีนครินทร์ (แปลงว่าง)": (13.6672, 100.6485),
    "กทม. ประเวศ (แปลงพืชพรรณ)": (13.7165, 100.6845),
    "ปทุมธานี คลองหลวง–รังสิต": (14.0450, 100.6750),
    "อยุธยา วังน้อย–โรจนะ": (14.2750, 100.6850),
    "ชลบุรี ศรีราชา–พัทยา (EEC)": (13.1250, 100.9650),
    "เชียงใหม่ สันทราย–วงแหวนรอบนอก": (18.8420, 99.0450),
    "นครราชสีมา ปากช่อง–เขาใหญ่": (14.6550, 101.4150),
    "ขอนแก่น เลี่ยงเมือง–มิตรภาพ": (16.4620, 102.8350),
    "ภูเก็ต ถลาง–เชิงทะเล (อันดามัน)": (7.9950, 98.3320),
    "สงขลา หาดใหญ่–กาญจนวนิช": (7.0250, 100.4950),
    "ประจวบฯ หัวหิน–ชะอำ": (12.6050, 99.9420),
}

CLASS_LABELS: Dict[str, Dict[str, str]] = {
    "active_agriculture": {
        "th": "เกษตรกรรมจริง",
        "en": "Active Agriculture",
        "color": "#2ecc71",
    },
    "short_term_fallow": {
        "th": "พักดินชั่วคราว (<3 ปี)",
        "en": "Short-Term Fallow",
        "color": "#3498db",
    },
    "idle_abandoned": {
        "th": "ที่ดินรกร้างว่างเปล่า (≥3 ปี)",
        "en": "Idle / Abandoned",
        "color": "#e67e22",
    },
    "suspected_tax_farming": {
        "th": "เสี่ยงทำเกษตรบังหน้า",
        "en": "Suspected Tax-Farming",
        "color": "#e74c3c",
    },
}

SQW_PER_RAI = 400
MONTHS_HISTORY = 60  # 5 years (monthly composites)
