# Dataset Card — Idle Land Mapper 6.0 Multi-Scale Thailand Datasets

## 1. All-Thailand Nationwide Grid (`data/thailand_v6_national_predictions.csv`)
- **Scope:** All 77 provinces, 6 regions (`5.60°–20.46°N, 97.35°–105.65°E`), `21,201` real 5×5 km land cells (`~530,025 km²`).
- **Sensors:** NASA MODIS 11A2 (Dry/Wet/Night LST), NASA MODIS 13A1 (NDVI/EVI/NIR/MIR), ESA WorldCover 10m, Copernicus DEM GLO-90.

## 2. City-Scale 500×500 m Grids (`data/eastern_bangkok_500m_predictions.csv`, `data/city_500m_cache/`)
- **Pre-Computed Cities:** Eastern Bangkok (`2,150` cells, 537.5 km²), Chiang Mai (`728` cells, 182.0 km²), Khon Kaen (`756` cells, 189.0 km²), plus on-demand generation for all remaining 74 Thai provinces.
- **Sensors:** Sentinel-2 L2A, Landsat 8/9 C2 L2 Thermal, ESA WorldCover 10m, Copernicus DEM GLO-30.

## 3. Parcel-Scale 4-Year Time Series (`data/eastern_bangkok_v6_*.csv`)
- **Scope:** `141` stratified 100 m sites across Bang Na, Prawet, Min Buri, Lat Krabang (`2,729` cloud-masked observations, 2023–2026).
- **Class Distribution:** `{"built_up_urban": 30, "cropland_periurban": 26, "tree_canopy": 30, "underutilized_open": 46, "water_wetland": 9}`.
- **Privacy & Licensing:** Zero personal landowner identifiers (PDPA-compliant); 100% open Copernicus/NASA/USGS/ESA & public Thai demographic statistics.
