# Research Proposal — Idle Land Mapper 6.0 (Multi-Scale All-Thailand Framework)
## Multi-Scale Satellite Intelligence for Environmental Opportunity Mapping & Urban Heat Mitigation Prioritization in Thailand

### 1. Research Question
**Can multi-temporal, multi-scale satellite intelligence identify underutilized urban land with high environmental restoration potential and improve the prioritization of urban heat mitigation investments across Thailand compared with conventional methods?**

### 2. Problem Statement & Motivation
Rapid urbanization across Thailand—most acutely in the Bangkok Metropolitan Region, Eastern Economic Corridor (EEC), and regional hubs such as Chiang Mai and Khon Kaen—has intensified Urban Heat Island (UHI) stress (World Bank, 2025). Municipal greening programs (such as Bangkok's *15-Minute Pocket Park* initiative) operate under constrained public budgets and predominantly rely on ad-hoc parcel availability or single-metric heuristics (e.g., targeting the largest empty lot or lowest NDVI). These heuristics fail to separate *apparent vegetation greenness* from *actual thermal cooling efficiency* and ignore surrounding population exposure, private-ownership constraints, and model uncertainty.

### 3. Proposed 4-Module, 3-Scale Scientific Architecture
1. **Module A — Land Behavioral Intelligence (`src/behavior.py`):** Multi-temporal trajectories, harmonic seasonality, temporal consistency, and epistemic uncertainty — producing non-accusatory screening indicators requiring independent verification.
2. **Module B — Environmental Performance Intelligence (`src/environmental.py`):** Separates apparent greenness (NDVI/EVI) from context-adjusted thermal cooling (LST residuals controlling for surrounding built-up density and elevation) via a non-circular **Veg-GEEI / GEEI (0–100)**.
3. **Module C — Environmental Opportunity Simulation (`src/simulation.py`):** Projects plausible ΔLST (°C) reductions with 90% prediction intervals across restoration scenarios by blending spatially validated Thermal Ensembles with empirical neighborhood-matched canopy controls.
4. **Module D — Environmental Investment Prioritization (`src/prioritization.py`):** Uncertainty-penalized, tenure-constrained prioritization benchmarked against conventional baselines across all 3 spatial scales:
   - **Tier 1 (National, 5×5 km):** All 77 provinces (`21,201` real cells, `~530,025 km²`).
   - **Tier 2 (City Wall-to-Wall, 500×500 m):** Eastern Bangkok (`2,150` cells), Chiang Mai (`728` cells), Khon Kaen (`756` cells), plus on-demand scanning for all 77 Thai provinces.
   - **Tier 3 (Parcel Scale, 100 m):** `141` stratified Eastern Bangkok sites (`2,729` 4-year observations, 18-experiment validation suite).

### 4. Multi-Scale Empirical Summary (100% Real Observed Satellite Data)
| Spatial Tier | Geographic Scope | Grid / Sample | Area Covered | Thermal Spatial CV MAE | Thermal Spatial CV R² | Veg-GEEI vs LST (ρ) | Top-20% Gain vs Random |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tier 1: National (5 km) | All Thailand (77 Provinces, 6 Regions) | 21,201 cells | ~530,025 km² | 0.777 °C | 0.8893 | -0.7861 | +227.0% |
| Tier 2A: City (500 m) | Eastern Bangkok (4 Districts, UTM 47N) | 2,150 cells | 537.5 km² | 1.118 °C | 0.6258 | -0.698 | +161.4% |
| Tier 2B: City (500 m) | Chiang Mai Metro (North, UTM 47N) | 728 cells | 182.0 km² | 0.676 °C | 0.8972 | -0.785 | On-Demand Cached |
| Tier 2C: City (500 m) | Khon Kaen Metro (Isan, UTM 48N) | 756 cells | 189.0 km² | 1.650 °C | 0.5642 | -0.625 | On-Demand Cached |
| Tier 3: Parcel (100 m) | Eastern Bangkok (4-Yr Time Series) | 141 sites (2,729 obs) | 18-Exp Benchmark | 1.501 °C | 0.4523 | -0.4932 | +230.7% |
