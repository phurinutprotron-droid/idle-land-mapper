# Model Card — Idle Land Mapper 6.0 (Multi-Scale Thermal & Land Intelligence)

- **Model Families:**
  1. **Nationwide 5 km Thermal Ensemble (`RF + ET + Ridge`):** Trained on `21,201` real MODIS/WorldCover/DEM cells across 77 provinces (`Spatial GroupKFold MAE = 0.777°C, R² = 0.8893`).
  2. **City 500 m Native Thermal Ensemble (`RF + ET + Ridge`):** Automatically adapts to UTM 47N/48N for any Thai province (Eastern BKK `MAE = 1.118°C, R² = 0.6258`; Chiang Mai `MAE = 0.676°C, R² = 0.8972`; Khon Kaen `MAE = 1.65°C, R² = 0.5642`).
  3. **Parcel 100 m Multi-Modal Soft-Voting Classifier (`RF + ET + HistGBM + LogReg`) & Thermal Ensemble:** Eastern Bangkok 4-year study (`Macro-F1 = 0.5803`, `LST MAE = 1.501°C`, `R² = 0.4523`).
- **Intended Use:** Urban heat mitigation screening, environmental efficiency mapping, and transparent municipal investment prioritization.
- **Prohibited / Out-of-Scope Use:** Automated tax-evasion accusations, legal land seizure, or claiming counterfactual ΔLST scenarios are proven causal field outcomes without post-planting measurement.
- **Key Failure Modes:** Raw cross-season/inter-annual LST transfer fails without meteorological bias recalibration (Exp 8 & 12); coarse 5 km grids lose urban intra-city variance (`Bangkok Metro R² = 0.4405` -> mitigated by 500 m zoom); shrubland and peri-urban cropland spectrally overlap without field ground-truth (Exp 13).
