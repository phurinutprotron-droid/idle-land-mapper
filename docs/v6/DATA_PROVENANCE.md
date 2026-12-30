# Data Provenance Registry (Idle Land Mapper 6.0 — All-Thailand & Multi-Scale)

**National Harvest Timestamp (UTC):** `2026-12-29T15:34:46.384498+00:00`  
**Eastern Bangkok 141-Site Harvest Timestamp (UTC):** `2026-12-29T15:12:40.349571+00:00`

## 1. Complete Multi-Satellite & Open Geospatial Data Inventory (100% Real Observed Data)

| Dataset | Scale / Scope | Provider / STAC Endpoint | Spatial Res. | Temporal Coverage | License | Preprocessing |
|---|---|---|---|---|---|---|
| **NASA MODIS 11A2 (Terra/Aqua LST)** | All Thailand (77 Prov., 21,201 cells) | Microsoft Planetary Computer (`modis-11A2-061`) | 1 km -> 5 km | Wet Aug–Oct 2024 (120 scenes) & Dry Feb–Apr 2025 (100 scenes) | NASA LP DAAC Open | Sinusoidal COG direct lookup; `LST_C = DN*0.02 - 273.15` (Day + Night); 98.2%–99.2% real coverage |
| **NASA MODIS 13A1 (NDVI/EVI/NIR/MIR)** | All Thailand (77 Prov., 21,201 cells) | Microsoft Planetary Computer (`modis-13A1-061`) | 500 m -> 5 km | Wet 2024 (70 scenes) & Dry 2025 (63 scenes) | NASA LP DAAC Open | Sinusoidal COG lookup (`*0.0001`); SWIR/MIR moisture proxy `(NIR-MIR)/(NIR+MIR)`; 99.5% coverage |
| **Copernicus DEM GLO-90** | All Thailand (122 tiles) | Microsoft Planetary Computer (`cop-dem-glo-90`) | 90 m -> 5 km | Static | Copernicus Open | Elevation (m) across 100.0% of 21,201 national cells |
| **ESA WorldCover v200** | All Thailand (23 tiles) + 500m Cities + 141 Sites | Microsoft Planetary Computer (`esa-worldcover`) | 10 m | 2021 | CC-BY-4.0 | Exact pixel fractions (tree, built, crop, grass/bare, water) + 15 km / 1.5 km / 500 m neighborhood built-up |
| **Sentinel-2 L2A C1** | 500m Cities (BKK, Chiang Mai, Khon Kaen, Any Province) + 141 Sites | Element84 Earth Search STAC (`sentinel-2-l2a`) | 10 m / 20 m | 2023–2026 (12 scenes for 141 sites) | Copernicus Open | Pixel-level SCL cloud/shadow rejection (`0,1,3,8,9,10`); NDVI, EVI, SAVI, NDBI, NDMI, NDWI, MNDWI |
| **Landsat 8 & 9 C2 L2 Thermal** | 500m Cities + 141 Sites | Microsoft Planetary Computer (`landsat-c2-l2`) | 30 m (100 m TIRS) | 2023–2026 (10 scenes for 141 sites) | USGS Public Domain | `QA_PIXEL` cloud/shadow bitmask; `LST_C = DN*0.00341802 + 149.0 - 273.15` |
| **Sentinel-1 RTC SAR & DEM GLO-30** | 141 Eastern BKK Sites & 500m Cities | Microsoft Planetary Computer (`sentinel-1-rtc`, `cop-dem-glo-30`) | 10 m / 30 m | 2024–2026 | Copernicus Open | Linear backscatter median -> dB (`VV`, `VH`, `VH-VV`); elevation & slope |
| **DOPA / NSO / BMA Population** | All 77 Provinces & 4 Eastern BKK Districts | Official Thai Demographic Statistics | District / Province | 2024 reference | Public Gov. Data | Modulated by observed ESA WorldCover built-up density for local heat-exposure proxy |

## 2. Verified Sentinel-2 L2A STAC Item IDs (Eastern Bangkok 141-Site Time Series)
- `S2B_47PPR_20230101_1_L2A` | Date: 2023-01-01 | Cloud: 2.27% | Platform: sentinel-2b
- `S2A_47PPR_20230307_0_L2A` | Date: 2023-03-07 | Cloud: 1.91% | Platform: sentinel-2a
- `S2B_47PPR_20230819_0_L2A` | Date: 2023-08-19 | Cloud: 4.15% | Platform: sentinel-2b
- `S2A_47PPR_20231122_0_L2A` | Date: 2023-11-22 | Cloud: 5.58% | Platform: sentinel-2a
- `S2B_47PPR_20240215_0_L2A` | Date: 2024-02-15 | Cloud: 2.2% | Platform: sentinel-2b
- `S2B_47PPR_20240505_0_L2A` | Date: 2024-05-05 | Cloud: 4.91% | Platform: sentinel-2b
- `S2B_47PPR_20241111_0_L2A` | Date: 2024-11-11 | Cloud: 0.06% | Platform: sentinel-2b
- `S2B_47PPR_20250209_0_L2A` | Date: 2025-02-09 | Cloud: 2.6% | Platform: sentinel-2b
- `S2A_47PPR_20251203_0_L2A` | Date: 2025-12-03 | Cloud: 0.0% | Platform: sentinel-2a
- `S2B_47PPR_20260204_0_L2A` | Date: 2026-02-04 | Cloud: 6.27% | Platform: sentinel-2b
- `S2B_47PPR_20260624_0_L2A` | Date: 2026-06-24 | Cloud: 4.88% | Platform: sentinel-2b
- `S2B_47PPR_20261121_0_L2A` | Date: 2026-11-21 | Cloud: 2.68% | Platform: sentinel-2b

## 3. Verified Landsat 8/9 C2 L2 STAC Item IDs (Eastern Bangkok 141-Site Time Series)
- `LC09_L2SP_129050_20240512_02_T1` | Date: 2024-05-12 | Cloud: 8.25% | Platform: landsat-9
- `LC08_L2SP_129050_20240707_02_T1` | Date: 2024-07-07 | Cloud: 24.56% | Platform: landsat-8
- `LC08_L2SP_129051_20241112_02_T1` | Date: 2024-11-12 | Cloud: 0.94% | Platform: landsat-8
- `LC08_L2SP_129050_20250115_02_T1` | Date: 2025-01-15 | Cloud: 0.14% | Platform: landsat-8
- `LC09_L2SP_129051_20250328_02_T1` | Date: 2025-03-28 | Cloud: 4.0% | Platform: landsat-9
- `LC09_L2SP_129050_20251006_02_T1` | Date: 2025-10-06 | Cloud: 14.16% | Platform: landsat-9
- `LC08_L2SP_129051_20251201_02_T1` | Date: 2025-12-01 | Cloud: 0.09% | Platform: landsat-8
- `LC09_L2SP_129050_20260211_02_T1` | Date: 2026-02-11 | Cloud: 5.67% | Platform: landsat-9
- `LC09_L2SP_129050_20260416_02_T1` | Date: 2026-04-16 | Cloud: 1.16% | Platform: landsat-9
- `LC09_L2SP_129050_20261126_02_T1` | Date: 2026-11-26 | Cloud: 2.69% | Platform: landsat-9

## 4. Explicit Restricted-Data & Zero-Fabrication Policy
- **Legal Cadastre Polygons & Title Deeds (กรมที่ดิน):** Not publicly downloadable in bulk under Thai law/PDPA; representative parcel/grid footprints and explicit tenure-feasibility discounts are used instead of fabricating boundaries.
- **Synthetic Data Policy:** Zero synthetic observations are used in any scientific dataset, chart, or reported metric. Synthetic fixtures exist *exclusively* inside `tests/test_v6_modules.py` for automated unit testing.
