# GENIUS Olympiad Presentation Script (7-Minute Pitch + 3-Minute Judge Q&A)

> **Timing Guide:** Up to **7 minutes** presentation + **2–3 minutes** live Q&A (verify exact GENIUS Olympiad Thailand 2027 rules before finals).

## 0:00–1:00 | Hook & Environmental Problem
- "Good morning judges. Across Thailand—from Bangkok's dense urban core to Chiang Mai and Khon Kaen—Urban Heat Islands are pushing dry-season surface temperatures past 36 to 41 °C."
- "Cities want to turn underutilized land into cooling pocket parks, but budgets are limited. If planners just pick the largest empty lot or the hottest pixel, do they actually maximize cooling for the people who need it most? Our research answers that question across all 77 provinces of Thailand."

## 1:00–2:30 | Multi-Scale Real Satellite Architecture (Zero Synthetic Data)
- "We built **Idle Land Mapper 6.0**, a 3-scale open-source framework using **100% real satellite data** across 6 free constellations—NASA MODIS, Sentinel-2, Landsat 8/9 thermal, Sentinel-1 radar, ESA WorldCover, and Copernicus DEM."
- "Tier 1 maps **all 77 Thai provinces** (`21,201` cells, `530,025 km²`). Tier 2 zooms to **500×500 m** for any Thai city—demonstrated in Eastern Bangkok (`2,150` cells), Chiang Mai (`728` cells), and Khon Kaen (`756` cells). Tier 3 runs **18 leakage-free validation experiments** on `141` 4-year parcel sites."

## 2:30–4:30 | Key Scientific Findings
- "**Finding 1 — Greenness is not cooling:** Our non-circular `Veg-GEEI` (using zero LST input) correlates at **ρ = -0.786** with observed MODIS LST across 21,201 nationwide cells and flags **316** 'apparent green yet hot' 500 m cells in Eastern Bangkok."
- "**Finding 2 — Multi-scale spatial accuracy:** Nationwide 55 km Spatial GroupKFold achieves **MAE = 0.78 °C (R² = 0.889)**. When coarse 5 km grids lose urban detail in Bangkok (`R² = 0.44`), our 500 m zoom recovers **R² = 0.63** in Bangkok and **R² = 0.90** in Chiang Mai."
- "**Finding 3 — Better heat-mitigation investment:** Our uncertainty-aware, tenure-constrained prioritization outperforms random selection by **+227.0%** nationally and **+230.7%** per million baht at the parcel scale—beating Largest-Parcel, Lowest-NDVI, Population-First, and Highest-LST baselines."

## 4:30–6:00 | Honest Negative Findings & Ethics
- "Good science reports what fails, too. Raw cross-season LST transfer fails when dry-vs-wet temperatures shift by `-3.86 °C` (Exp 12), and parcel-scale shrubland overlaps spectrally with cropland (`Macro-F1 = 0.58`), confirming why independent field verification is essential."
- "Ethically, we never accuse landowners of tax evasion or assume private lots are free for public parks; our score explicitly discounts private ownership constraints to guide voluntary public-private partnerships."

## 6:00–7:00 | Live Dashboard Demo
- Open View 01 (All-Thailand 77-province map) → switch to View 02 (500 m zoom for Eastern Bangkok & Chiang Mai) → highlight `Observed / Predicted / Simulated` separation.

## Anticipated Judge Q&A (Drill These Answers!)
1. **Q: Why is `tree_canopy` mean LST (39.11 °C) slightly higher than `cropland` (38.77 °C) in Table 4.1?**
   - *A:* "Urban-context confounding! Our `tree_canopy` sites sit inside denser built-up neighborhoods (`~40%+` surrounding concrete), whereas outer-fringe cropland sits in rural Lat Krabang/Min Buri. Once we control for surrounding 500 m built-up density via thermal residuals, tree canopy has the highest environmental efficiency (`GEEI = 74.5` vs `60.9`)."
2. **Q: Are your ΔLST cooling numbers proven causal effects?**
   - *A:* "No—they are predictive counterfactual scenarios combining spatially validated ML with empirical neighborhood-matched canopy controls and 90% prediction intervals. Proving causal cooling requires multi-year field loggers after planting."
3. **Q: Why did Temporal Holdout (Exp 8) give negative R² = -3.90?**
   - *A:* "Because raw inter-annual LST shifted by `-5.69 °C` between 2023–2024 El Niño heatwaves and cooler 2025–2026 scenes! That proves thermal models must predict *relative UHI anomalies* or apply seasonal bias recalibration rather than raw absolute °C across years."
