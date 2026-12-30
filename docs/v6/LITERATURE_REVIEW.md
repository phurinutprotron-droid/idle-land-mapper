# Structured Literature Review & Research Novelty Assessment

## 1. Thematic Synthesis of Peer-Reviewed Literature (Verified DOIs)

### 1.1 Urban Heat Island (UHI) Mitigation & Vegetation Cooling Structure
- **Bowler et al. (2010)** synthesized empirical evidence across urban parks and green infrastructure, establishing that urban greening reduces air temperatures by ~0.94 °C on average with stronger localized surface cooling driven by woody canopy shade and evapotranspiration.
- **Stewart & Oke (2012)** introduced the Local Climate Zone (LCZ) framework demonstrating that urban surface temperature depends jointly on surface cover, 3D morphology, and surrounding built-up density — providing the physical justification for our context-adjusted thermal residuals.
- **Rakoto et al. (2021)** established that vegetation structural types differ markedly in cooling efficiency, with dense tree canopy substantially outperforming unmanaged grass or sparse lawns under daytime thermal loading.
- **Li (2023)** systematically reviewed landscape configuration metrics, showing non-linear thresholds between patch geometry, surrounding imperviousness, and urban green space cooling intensity.
- **Wilson, Kashem, & Slonim (2024)** applied machine learning to quantify how urban tree canopy interacts with landscape heterogeneity to drive Land Surface Temperature variation.
- **World Bank (2025)** (*Shaping a Cooler Bangkok*) documented intensifying urban heat exposure across Bangkok's built-up matrix and emphasized permeable urban spaces and targeted nature-based cooling investments as core climate-resilience priorities.

### 1.2 Spatial Machine Learning & Leakage-Free Validation
- **Roberts et al. (2017)** proved that random k-fold cross-validation severely overestimates generalization accuracy on spatially and temporally autocorrelated geospatial data, mandating spatial block cross-validation and temporal holdouts — implemented directly throughout our 55 km national blocks, 5 km city blocks, Leave-One-District-Out (LODO), and 2023–2024 → 2025–2026 temporal holdout tests.

## 2. Genuine Research Gaps Addressed
1. **Conflation of Greenness with Thermal Cooling:** Single-index NDVI screening misses "apparent green yet thermally hot" transitional lots (`48` flagged at 100 m; `316` flagged at 500 m in Eastern Bangkok) where sparse grass lacks deep canopy shading and soil moisture (NDMI).
2. **Disconnect Between National Screening & Local Actionable Planning:** Existing Thailand UHI studies typically analyze either a single city or coarse regional summaries without a unified leakage-free multi-scale bridge (5 km national → 500 m city → 100 m parcel).
3. **Omission of Ownership Constraints & Prediction Uncertainty:** Prior re-greening optimizations rarely discount private-ownership feasibility or penalize epistemic uncertainty when ranking municipal heat-mitigation budgets.

## 3. Honest Novelty Assessment
We **do not** claim algorithmic novelty simply from combining Random Forest, Extra Trees, and Ridge/HistGBM. Our genuine scientific contribution is an **open, multi-scale, leakage-free environmental decision-support framework** spanning all 77 provinces of Thailand that: (a) decouples apparent greenness from context-adjusted thermal cooling via an externally validated non-circular `Veg-GEEI`, (b) bridges nationwide 5 km MODIS/DEM screening (`R² = 0.8893`) with on-demand 500 m Sentinel-2/Landsat city modeling across both UTM 47N and 48N, (c) benchmarks tenure-constrained, uncertainty-aware investment prioritization against 5 conventional baselines, and (d) transparently discloses seasonal/temporal transfer failures and coarse-scale urban R² limits.

## 4. Verified References
1. Bowler, D. E., Buyung-Ali, L. M., Knight, T. M., & Pullin, A. S. (2010). Urban greening to cool towns and cities: A systematic review of the empirical evidence. *Landscape and Urban Planning*, 97(3), 147–155. DOI: [10.1016/j.landurbplan.2010.05.006](https://doi.org/10.1016/j.landurbplan.2010.05.006)
2. Stewart, I. D., & Oke, T. R. (2012). Local Climate Zones for Urban Temperature Studies. *Bulletin of the American Meteorological Society*, 93(12), 1879–1900. DOI: [10.1175/BAMS-D-11-00019.1](https://doi.org/10.1175/BAMS-D-11-00019.1)
3. Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. DOI: [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)
4. Rakoto, P. Y., Deilami, K., Hurley, J., Amati, M., & Sun, Q. (2021). Revisiting the cooling effects of urban greening: Planning implications of vegetation types and spatial configuration. *Urban Forestry & Urban Greening*, 64, 127266. DOI: [10.1016/j.ufug.2021.127266](https://doi.org/10.1016/j.ufug.2021.127266)
5. Li, Y. (2023). Landscape metrics in assessing how the configuration of urban green spaces affects their cooling effect: A systematic review of empirical studies. *Landscape and Urban Planning*, 239, 104842. DOI: [10.1016/j.landurbplan.2023.104842](https://doi.org/10.1016/j.landurbplan.2023.104842)
6. Wilson, B., Kashem, S. B., & Slonim, L. (2024). Modeling the relationship between urban tree canopy, landscape heterogeneity, and land surface temperature: A machine learning approach. *Environment and Planning B: Urban Analytics and City Science*, 51(8), 1895–1912. DOI: [10.1177/23998083241226848](https://doi.org/10.1177/23998083241226848)
7. World Bank. (2025). *Shaping a Cooler Bangkok: Tackling Urban Heat for a More Livable City.* Washington, DC: World Bank Group. DOI: [10.1596/43009](https://doi.org/10.1596/43009)
8. Doick, K. J., Peace, A., & Hutchings, T. R. (2014). The role of one large greenspace in mitigating London's nocturnal urban heat island. *Science of the Total Environment*, 493, 662–671. DOI: [10.1016/j.scitotenv.2014.06.048](https://doi.org/10.1016/j.scitotenv.2014.06.048)
9. Nemhauser, G. L., Wolsey, L. A., & Fisher, M. L. (1978). An analysis of approximations for maximizing submodular set functions—I. *Mathematical Programming*, 14(1), 265–294. DOI: [10.1007/BF01588971](https://doi.org/10.1007/BF01588971)
10. Thailand Greenhouse Gas Management Organization (TGO). *T-VER-S-TOOL-01-01: Calculation of Carbon Sequestration in Trees (IPCC AFOLU aligned).* Public methodology, Bangkok, Thailand.
