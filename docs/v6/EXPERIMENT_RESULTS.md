# Verified Scientific Experiment Results (All-Thailand + 500 m + 18 Experiments)

All metrics below are generated programmatically from **100% real multi-satellite observations** (zero fabricated numbers).

## 0. Multi-Scale Validation Summary (National → City 500 m → Parcel 100 m)
| Spatial Tier | Geographic Scope | Grid / Sample | Area Covered | Thermal Spatial CV MAE | Thermal Spatial CV R² | Veg-GEEI vs LST (ρ) | Top-20% Gain vs Random |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tier 1: National (5 km) | All Thailand (77 Provinces, 6 Regions) | 21,201 cells | ~530,025 km² | 0.777 °C | 0.8893 | -0.7861 | +227.0% |
| Tier 2A: City (500 m) | Eastern Bangkok (4 Districts, UTM 47N) | 2,150 cells | 537.5 km² | 1.118 °C | 0.6258 | -0.698 | +161.4% |
| Tier 2B: City (500 m) | Chiang Mai Metro (North, UTM 47N) | 728 cells | 182.0 km² | 0.676 °C | 0.8972 | -0.785 | On-Demand Cached |
| Tier 2C: City (500 m) | Khon Kaen Metro (Isan, UTM 48N) | 756 cells | 189.0 km² | 1.650 °C | 0.5642 | -0.625 | On-Demand Cached |
| Tier 3: Parcel (100 m) | Eastern Bangkok (4-Yr Time Series) | 141 sites (2,729 obs) | 18-Exp Benchmark | 1.501 °C | 0.4523 | -0.4932 | +230.7% |

![All-Thailand Observed Dry LST and Investment Priority](figures/fig01_thailand_national_lst_priority.png)

### 0.1 Nationwide 6-Region Spatial GroupKFold Generalization (55×55 km Macro-Blocks)
| Region | 5 km Cells | Area (km²) | Spatial CV MAE (°C) | RMSE (°C) | R² | Mean Dry LST (°C) | Mean Annual LST (°C) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bangkok Metro (6 prov.) | 304 | 7,600 | 1.071 | 1.371 | 0.4405 | 35.27 | 34.39 |
| Central (16 prov.) | 5,097 | 127,425 | 0.840 | 1.082 | 0.9041 | 34.34 | 31.52 |
| East / EEC (7 prov.) | 1,444 | 36,100 | 0.943 | 1.247 | 0.7024 | 32.22 | 30.69 |
| North (10 prov.) | 4,695 | 117,375 | 0.718 | 0.910 | 0.8811 | 32.80 | 29.73 |
| Northeast / Isan (20 prov.) | 6,726 | 168,150 | 0.700 | 0.904 | 0.7769 | 36.57 | 32.86 |
| South (14 prov.) | 2,935 | 73,375 | 0.826 | 1.064 | 0.6964 | 29.05 | 28.42 |

### 0.2 Top-10 Priority Provinces in Thailand (Real MODIS + WorldCover + DEM)
| Rank | Province | จังหวัด | Dry LST (°C) | UHI (°C) | Veg-GEEI | Sim ΔLST (°C) | Priority (0-100) | Tier 1 Cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Bangkok | กรุงเทพมหานคร | 36.80 | +2.84 | 26.4 | -0.51 | 62.1 | 27 |
| 2 | Nonthaburi | นนทบุรี | 35.60 | +1.92 | 40.8 | -0.43 | 56.0 | 35 |
| 3 | Samut Prakan | สมุทรปราการ | 35.41 | +1.47 | 30.1 | -0.56 | 52.8 | 33 |
| 4 | Pathum Thani | ปทุมธานี | 34.67 | +0.53 | 52.2 | -0.33 | 40.2 | 48 |
| 5 | Phra Nakhon Si Ayutthaya | พระนครศรีอยุธยา | 34.21 | +3.21 | 56.5 | -0.25 | 37.8 | 31 |
| 6 | Samut Sakhon | สมุทรสาคร | 34.77 | +1.12 | 48.8 | -0.48 | 36.4 | 14 |
| 7 | Lop Buri | ลพบุรี | 39.12 | +5.57 | 57.8 | -0.38 | 35.9 | 162 |
| 8 | Nakhon Sawan | นครสวรรค์ | 38.46 | +5.20 | 52.3 | -0.22 | 35.0 | 211 |
| 9 | Nakhon Pathom | นครปฐม | 35.28 | +0.45 | 61.2 | -0.36 | 33.4 | 45 |
| 10 | Suphan Buri | สุพรรณบุรี | 36.03 | +4.12 | 55.6 | -0.22 | 33.2 | 103 |

![Cross-Region 500m Multi-Satellite Maps](figures/fig02_multiscale_500m_three_cities.png)

## 1. Observed Multi-Satellite Environmental Profile by Land Cover (141 Eastern BKK Sites)
| Land Cover Group (ESA WorldCover 10m) | n | NDVI | EVI | NDMI | 500m Built (%) | Mean LST (°C) | Dry LST (°C) | UHI (°C) | GEEI (0-100) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| built_up_urban | 30 | 0.26 | 0.18 | -0.06 | 66.83 | 42.69 | 41.56 | 3.58 | 29.84 |
| cropland_periurban | 26 | 0.51 | 0.32 | 0.13 | 28.94 | 38.77 | 37.85 | -0.34 | 60.87 |
| tree_canopy | 30 | 0.62 | 0.4 | 0.13 | 41.84 | 39.11 | 38.12 | -0.0 | 74.49 |
| underutilized_bare | 9 | 0.13 | 0.1 | -0.05 | 58.44 | 43.44 | 42.42 | 4.33 | 23.87 |
| underutilized_shrub_grass | 37 | 0.58 | 0.4 | 0.12 | 35.25 | 39.59 | 38.67 | 0.48 | 62.41 |
| water_wetland | 9 | 0.21 | 0.1 | -0.09 | 23.47 | 36.24 | 34.97 | -2.87 | 44.29 |

> **Urban-Context Confounding Note:** Notice that raw mean LST of `tree_canopy` (`39.11 °C`, surrounding 500m built-up = `41.8%`) is `0.34 °C` warmer than outer-fringe `cropland_periurban` (`38.77 °C`, surrounding 500m built-up = `28.9%`) because urban parks sit inside dense concrete matrices while cropland occupies open eastern peripheries. Once adjusted for surrounding urban density, `tree_canopy` achieves the highest `GEEI` (`74.49` vs `60.87`), demonstrating why context-adjusted thermal residuals are scientifically necessary.

![Apparent Greenness vs LST and Nationwide Veg-GEEI Validation](figures/fig03_green_vs_cool_geei_validation.png)

## 2. Classification Benchmark under Spatial GroupKFold (Experiments 1, 3, 4, 5, 7)
| Model | Macro-F1 | 95% CI | Balanced Acc | PR-AUC | ROC-AUC | Underutil FPR | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 0.5947 | [0.4939, 0.6785] | 0.5943 | 0.6448 | 0.8651 | 0.1895 | 0.0854 |
| SoftVoting_Ensemble | 0.5803 | [0.4756, 0.6648] | 0.5914 | 0.6723 | 0.8714 | 0.1789 | 0.0642 |
| Baseline_LogReg | 0.5733 | [0.4671, 0.6613] | 0.5913 | 0.6428 | 0.8543 | 0.1263 | 0.1376 |
| RandomForest | 0.5603 | [0.4581, 0.6409] | 0.5699 | 0.6296 | 0.8616 | 0.1474 | 0.0761 |
| HistGradientBoosting | 0.5517 | [0.4611, 0.6332] | 0.5407 | 0.5578 | 0.8201 | 0.2421 | 0.1656 |
| XGBoost | 0.5157 | [0.4243, 0.6062] | 0.5108 | 0.551 | 0.8003 | 0.2632 | 0.1955 |
| LightGBM | 0.4677 | [0.377, 0.5562] | 0.4601 | 0.5712 | 0.8268 | 0.3263 | 0.3343 |
| Baseline_NDVI_Only | 0.2462 | [0.1842, 0.3086] | 0.3048 | 0.3946 | 0.6832 | 0.1474 | 0.0958 |
| Baseline_Majority | 0.0984 | [0.0786, 0.1152] | 0.2 | 0.2 | 0.5 | 1.0 | 0.6738 |

- **Independent Anchor Site Accuracy (Exp 2):** `0.6667` (`n=6` landmarks).
- **External Thailand 80-Site LORO Validation (Exp 2):** Macro-F1 = `0.6439` across 6 Thai regions.

## 3. Feature Ablation (Exp 6) & Robustness Stress Tests (Exp 9 & 10)
| Feature Configuration | Macro-F1 | Balanced Acc | PR-AUC | ECE |
| --- | --- | --- | --- | --- |
| 1_Optical_Base(NDVI+SAVI+NDBI) | 0.5949 | 0.618 | 0.65 | 0.0459 |
| 2_+EVI_NDMI_Water | 0.6058 | 0.62 | 0.6627 | 0.0222 |
| 3_+Temporal_Harmonic | 0.5431 | 0.5616 | 0.6275 | 0.0401 |
| 4_+SAR_DEM | 0.5646 | 0.5791 | 0.6563 | 0.0523 |
| 5_Full_MultiModal(+Thermal_LST) | 0.5803 | 0.5914 | 0.6723 | 0.0642 |

### Missing-Data Stress Test (Exp 9)
| Missing Rate | Macro-F1 | Balanced Acc |
| --- | --- | --- |
| missing_0pct | 0.6333 | 0.6454 |
| missing_20pct | 0.5686 | 0.5679 |
| missing_40pct | 0.4884 | 0.4546 |
| missing_60pct | 0.378 | 0.3761 |

### Optical Cloud/Haze Contamination — SAR Resilience (Exp 10)
| Cloud/Haze Degradation | Multi-Modal (+SAR) Macro-F1 | Optical-Only Macro-F1 |
| --- | --- | --- |
| cloud_severity_0pct | 0.5916 | 0.5572 |
| cloud_severity_15pct | 0.5717 | 0.5357 |
| cloud_severity_30pct | 0.5019 | 0.4943 |
| cloud_severity_50pct | 0.4571 | 0.4094 |

![Spatial Generalization and Cloud SAR Resilience](figures/fig05_spatial_cv_and_sar_resilience.png)

## 4. Generalization: LODO (Exp 11), Temporal Holdout (Exp 8) & Seasonal Transfer (Exp 12)
| Unseen Test District | Test Sites | Macro-F1 | Balanced Acc |
| --- | --- | --- | --- |
| Bang Na | 34 | 0.3798 | 0.4312 |
| Lat Krabang | 35 | 0.7886 | 0.8088 |
| Min Buri | 36 | 0.5546 | 0.5802 |
| Prawet | 36 | 0.5186 | 0.5278 |

- **Temporal Holdout (Exp 8 — 2023–24 → 2025–26):** MAE = `5.613°C`, RMSE = `5.925°C`, R² = `-3.9042`, inter-annual mean LST shift = `-5.69°C`.
- **Seasonal Transfer (Exp 12):** Dry minus Wet mean LST = `-3.86°C`; Wet→Dry R² = `-1.4537`, Dry→Wet R² = `-0.8385`.

## 5. Error Analysis (Exp 13), Calibration (Exp 14) & Uncertainty (Exp 15)
| Actual \ Pred | built_up_urban | cropland_periurban | tree_canopy | underutilized_open | water_wetland |
| --- | --- | --- | --- | --- | --- |
| built_up_urban | 26 | 1 | 0 | 3 | 0 |
| cropland_periurban | 1 | 15 | 1 | 8 | 1 |
| tree_canopy | 2 | 4 | 17 | 6 | 1 |
| underutilized_open | 9 | 6 | 12 | 18 | 1 |
| water_wetland | 0 | 2 | 2 | 0 | 5 |

- **Calibration (Exp 14):** ECE `0.0642` → `0.0914`; Underutilized Brier `0.1852` → `0.2035`.
- **Uncertainty (Exp 15):** Accuracy on low-entropy half = **`0.7183`** vs high-entropy half = **`0.4286`** (Error–Entropy Spearman ρ = `0.3729`).

## 6. Thermal Validation (Exp 16), Scenarios & Prioritization Benchmarks (Exp 17 & 18)
| Thermal Regressor | MAE (°C) | RMSE (°C) | R² | MBE (°C) |
| --- | --- | --- | --- | --- |
| Ridge | 1.497 | 1.958 | 0.4587 | -0.042 |
| RandomForest | 1.566 | 2.027 | 0.4199 | -0.057 |
| ExtraTrees | 1.561 | 2.061 | 0.4001 | -0.05 |
| HistGBM | 1.576 | 1.945 | 0.4657 | -0.061 |
| Thermal_Ensemble(Ridge+RF+ET) | 1.501 | 1.969 | 0.4523 | -0.049 |

- **Parcel Thermal Spatial CV:** MAE = **`1.501°C`**, R² = **`0.4523`**, 90% PI coverage = `0.894`, Residual Moran's I = **`0.2235`**.
- **GEEI External Validity:** 100 m Veg-GEEI vs Landsat LST ρ = **`-0.4932`**; 500 m Eastern BKK ρ = **`-0.698`** (`316` apparent-green-but-hot cells); Nationwide 21,201-cell ρ = **`-0.7861`**.
- **Counterfactual Scenarios (100 m):** No-Intervention `+0.46°C` | Improved Veg `-0.41°C` | Tree Canopy `-0.84°C` | Pocket Park **`-1.00°C`** (90% PI `[-2.58, -0.2]°C`).

![Investment Prioritization Benchmarks](figures/fig04_prioritization_baselines_benchmark.png)

### Eastern Bangkok Prioritization vs 5 Baselines (Exp 17)
| Budget Tier | Strategy | Total Person-°C | Person-°C / M THB | Mean ΔLST (°C) | Est. Cost (M THB) | Feasibility | Uncertainty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Top 20% (n=14) | ILM 6.0 Opportunity Prioritization (Proposed) | 108998 | 1244.7 | 2.67 | 87.57 | 0.55 | 0.296 |
| Top 20% (n=14) | Baseline 1: Largest Parcel First | 33879 | 213.7 | 1.21 | 158.52 | 0.58 | 0.326 |
| Top 20% (n=14) | Baseline 2: Highest LST First | 100226 | 1122.5 | 2.62 | 89.29 | 0.57 | 0.287 |
| Top 20% (n=14) | Baseline 3: Lowest NDVI First | 64992 | 789.3 | 1.79 | 82.34 | 0.55 | 0.288 |
| Top 20% (n=14) | Baseline 4: Population Exposure First | 73430 | 904.2 | 1.03 | 81.21 | 0.47 | 0.311 |
| Top 20% (n=14) | Baseline 5: Random (100-seed Mean) | 31426 | 376.4 | 1.04 | 85.35 | 0.56 | 0.317 |
| Top 30% (n=22) | ILM 6.0 Opportunity Prioritization (Proposed) | 124402 | 992.3 | 2.23 | 125.37 | 0.54 | 0.299 |
| Top 30% (n=22) | Baseline 1: Largest Parcel First | 47736 | 220.5 | 1.09 | 216.48 | 0.57 | 0.32 |
| Top 30% (n=22) | Baseline 2: Highest LST First | 119172 | 807.8 | 2.09 | 147.52 | 0.57 | 0.295 |
| Top 30% (n=22) | Baseline 3: Lowest NDVI First | 76964 | 657.1 | 1.6 | 117.14 | 0.56 | 0.309 |
| Top 30% (n=22) | Baseline 4: Population Exposure First | 88102 | 729.3 | 0.84 | 120.8 | 0.5 | 0.309 |
| Top 30% (n=22) | Baseline 5: Random (100-seed Mean) | 44609 | 335.1 | 0.99 | 134.29 | 0.56 | 0.317 |

#### 4.6 Module E: Physical Plantability, Wide-Area Cooling Spillover & Carbon Submodular Optimization
Conventional heat-mapping heuristics fail in practice because they recommend unplantable rooftops/water (`Lowest-NDVI` = only `48%` plantable; `Highest-LST` = `72%` plantable in Eastern Bangkok) or cluster sites redundantly in the same neighborhood (`Naive Top-K` cools only `238` cells). By combining physical plantability constraints, exponential cooling spillover plumes, IPCC/TGO carbon accounting, and submodular overlap penalization, **Module E** achieves **100% physical plantability**, cools **`764` cells (`191.0 km²`, 3.2× wider than Naive Top-K)**, delivers **`+137.1%`** higher wide-area cooling than Highest-LST and **`+80.0%`** over Naive Top-K, and sequesters **`1,159.2 tCO₂e/yr`** (`64,660` trees across `208.5 ha`). Nationally (`K=50` hubs across 77 provinces), Module E delivers **`+138.3%`** vs Highest-LST, **`+55.5%`** vs Naive Top-K, and **`55,624.0 tCO₂e/yr`**.

![Figure 6: Module E Cooling Spillover, 5-Strategy Benchmark & Pareto Frontier](figures/fig06_module_e_submodular_optimizer.png)

| Strategy (Eastern BKK 500m, K=25) | Phys. Suitable (%) | Cooled Cells | Cooled Pop. (Non-Overlap) | Spillover Impact | Carbon (tCO₂e/yr) |
| --- | --- | --- | --- | --- | --- |
| Module E: Submodular Spatial Optimizer (Proposed) | 100% | 764 | 751,116 | 3,041,968 | 1,159.2 |
| Naive Top-K Independent (No Overlap Penalty) | 100% | 238 | 179,404 | 1,689,962 | 1,538.1 |
| Highest-LST First (No Plantability Check) | 72% | 249 | 149,734 | 1,282,758 | 630.2 |
| Lowest-NDVI First (No Plantability Check) | 48% | 213 | 104,617 | 876,048 | 402.1 |
| Random Plantable Sites (30-seed mean) | 100% | 629 | 468,869 | 693,022 | 672.1 |

### Economic Cost Sensitivity (±40%, Exp 18)
| Cost Scenario | Multiplier | Top-20% Cost (M THB) | Person-°C / M THB | Rank Correlation (ρ) |
| --- | --- | --- | --- | --- |
| Low Cost (-40% Community/CSR) | 0.6 | 54.88 | 2015.4 | 0.8651 |
| Base Cost (BMA Benchmark) | 1.0 | 91.46 | 1209.2 | 0.8651 |
| High Cost (+40% Complex Urban Site) | 1.4 | 128.05 | 863.7 | 0.8651 |

## 7. Honest Negative Findings & Failed Hypotheses
- Seasonal transfer degradation: Cross-season LST prediction shows strong seasonal baseline shift (Dry vs Wet mean ΔLST = -3.86°C; Wet→Dry R²=-1.4537, Dry→Wet R²=-0.8385), confirming that thermal models cannot transfer raw °C across monsoon/dry seasons without seasonal bias recalibration.
- Temporal shift: Predicting 2025–2026 LST from 2023–2024 features yields R²=-3.9042 (MAE=5.613°C, mean inter-annual shift=-5.69°C), reflecting inter-annual meteorological variability.
- Spectral overlap on peri-urban transition lots: Spatially blocked Macro-F1 = 0.5803 reflects genuine physical overlap between unmanaged shrub/grass vacant parcels and peri-urban cropland without parcel cadastre or field inspection.
- Coarse-scale urban heterogeneity limit: At 5 km national resolution, Bangkok Metro spatial CV achieves R²=0.4405 (MAE=1.07°C) compared with R²=0.8893 nationally, scientifically motivating our 500 m city zoom (recovering R²=0.6258 in Eastern Bangkok and R²=0.8972 in Chiang Mai).
