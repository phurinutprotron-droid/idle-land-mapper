# Scientific Experiment Protocol (National + 500 m + 18-Experiment Parcel Suite)

**Random Seeds:** `2027` (spatial sampling & bootstrap), `42` (model training & CV)  
**Validation Engines:** `src/experiments.py`, `scripts/predict_thailand_national.py`, `scripts/predict_grid_500m.py`, `src/grid_500m_engine.py`

## Strict Leakage Prevention Rules
1. **Preprocessing Isolation:** All `SimpleImputer(strategy='median')` and `StandardScaler()` transformations run inside `sklearn.pipeline.Pipeline` fit strictly on training folds.
2. **Multi-Scale Spatial Blocking:**
   - National Tier (21,201 cells): 5-Fold `GroupKFold` over `0.5° × 0.5°` (~55×55 km) macro-blocks (`235` independent blocks).
   - City 500 m Tier: 5-Fold `GroupKFold` over 2.5–5 km spatial macro-blocks.
   - Parcel 100 m Tier: Geographic `spatial_block` `GroupKFold` + Leave-One-District-Out (LODO).
3. **Temporal Blocking (Exp 8):** Train exclusively on 2023–2024 satellite observations; test on unseen 2025–2026 observations.
4. **Target Isolation:** ESA WorldCover `core_*` features are excluded from land-cover classification predictors, and LST is excluded from `Veg-GEEI` external validity checks.

## Complete 18-Experiment Suite (Parcel Scale) + Multi-Scale Extensions
1–5. Real-world validation, independent anchors + 80-site Thailand LORO, baseline/individual/ensemble comparisons.  
6–7. 5-stage Feature Ablation & Spatial GroupKFold with 300-replicate bootstrap 95% CIs.  
8–12. Temporal holdout (2023–24→2025–26), Missing-data stress test (0–60%), Cloud/SAR resilience (0–50%), LODO geographic generalization, Dry↔Wet seasonal transfer.  
13–15. Confusion matrix error analysis, Sigmoid probability calibration (ECE/Brier), Entropy uncertainty quantification.  
16–18. Thermal prediction validation (MAE/RMSE/R²/MBE/PI90/Moran's I), Prioritization benchmark vs 5 baselines, ±40% Economic cost sensitivity.  
**Multi-Scale Extensions (19–20):** Nationwide 77-Province Spatial GroupKFold generalization across 6 regions + Cross-Region 500 m validation (Eastern Bangkok, Chiang Mai, Khon Kaen).
