"""Unit & Scientific Integrity Tests for Idle Land Mapper 6.0 Modules A–D.

Note: Uses explicitly labeled SYNTHETIC unit-test fixtures strictly for software verification
(never used for scientific reporting or competition results).
"""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.behavior import compute_behavioral_intelligence
from src.environmental import compute_environmental_performance
from src.prioritization import compute_investment_prioritization
from src.simulation import simulate_environmental_opportunities


def _make_synthetic_test_sites(n: int = 60, seed: int = 99) -> pd.DataFrame:
    """SYNTHETIC TEST FIXTURE ONLY — verifies software correctness of Modules A–D."""
    rng = np.random.default_rng(seed)
    classes = ["tree_canopy", "cropland_periurban", "underutilized_shrub_grass", "built_up_urban", "water_wetland"]
    districts = ["Bang Na", "Prawet", "Min Buri", "Lat Krabang"]
    rows = []
    for i in range(n):
        cls = classes[i % len(classes)]
        dist = districts[i % len(districts)]
        is_tree = cls == "tree_canopy"
        is_built = cls == "built_up_urban"
        is_water = cls == "water_wetland"
        is_under = cls == "underutilized_shrub_grass"

        ndvi = 0.65 if is_tree else (0.50 if cls == "cropland_periurban" else (0.34 if is_under else (0.12 if is_built else -0.25)))
        ndvi += float(rng.normal(0, 0.04))
        surr_built = float(rng.uniform(25, 80))
        lst = 31.5 + 0.05 * surr_built - 6.5 * max(0.0, ndvi) + float(rng.normal(0, 0.6))
        if is_water:
            lst = 28.5

        rows.append(
            {
                "site_id": f"SYN-{i+1:03d}",
                "district": dist,
                "district_th": dist,
                "lat": 13.68 + (i % 10) * 0.015,
                "lon": 100.62 + (i // 10) * 0.025,
                "is_anchor": i < 4,
                "site_note": "SYNTHETIC_UNIT_TEST",
                "spatial_block": f"{dist}_Q{(i % 2) + 1}",
                "esa_wc_code": 10 if is_tree else (50 if is_built else (80 if is_water else 30)),
                "esa_wc_purity": 0.85,
                "land_cover_group": cls,
                "core_tree_canopy_pct": 85.0 if is_tree else (10.0 if is_under else 5.0),
                "core_built_pct": 80.0 if is_built else 5.0,
                "core_grass_bare_pct": 80.0 if is_under else 10.0,
                "core_crop_pct": 75.0 if cls == "cropland_periurban" else 5.0,
                "surrounding_built_500m_pct": round(surr_built, 1),
                "surrounding_tree_500m_pct": round(max(5.0, 50.0 - 0.5 * surr_built), 1),
                "surrounding_water_500m_pct": 8.0,
                "local_pop_density_km2": 3200.0,
                "pop_within_500m": int(1800 + surr_built * 20),
                "est_price_per_sqw_thb": 65_000.0,
                "est_parcel_area_rai": round(float(rng.uniform(2.0, 8.0)), 2),
                "elevation_m": 2.5,
                "slope_deg": 0.8,
                "sar_vv_db": -9.0,
                "sar_vh_db": -15.5,
                "sar_vh_vv_ratio_db": -6.5 if is_tree else -8.2,
                "n_s2_scenes": 12,
                "n_lst_scenes": 10,
                "ndvi_mean": round(ndvi, 4),
                "ndvi_std": 0.08,
                "ndvi_p10": round(ndvi - 0.1, 4),
                "ndvi_p90": round(ndvi + 0.1, 4),
                "ndvi_iqr": 0.09,
                "ndvi_dry_mean": round(ndvi - 0.05, 4),
                "ndvi_wet_mean": round(ndvi + 0.05, 4),
                "ndvi_seasonal_delta": 0.10,
                "ndvi_early_23_24": round(ndvi, 4),
                "ndvi_late_25_26": round(ndvi, 4),
                "ndvi_temporal_change": 0.01,
                "ndvi_slope_yr": 0.005,
                "veg_persistence_ratio": 0.95 if is_tree else (0.55 if is_under else 0.10),
                "veg_low_months_ratio": 0.05 if is_tree else 0.40,
                "harmonic_amp1": 0.07,
                "harmonic_amp2": 0.02,
                "harmonic_rmse": 0.05,
                "evi_mean": round(ndvi * 0.68, 4),
                "evi_std": 0.05,
                "savi_mean": round(ndvi * 0.72, 4),
                "soil_exposure_gap": round(ndvi * 0.28, 4),
                "ndbi_mean": -0.18 if is_tree else (0.15 if is_built else 0.02),
                "ndbi_slope_yr": 0.0,
                "ndmi_mean": 0.18 if is_tree else (-0.08 if is_under else -0.15),
                "ndmi_dry_mean": 0.12 if is_tree else -0.12,
                "ndwi_mean": 0.55 if is_water else -0.40,
                "mndwi_mean": 0.60 if is_water else -0.45,
                "water_scl_ratio": 0.90 if is_water else 0.0,
                "lst_mean_c": round(lst, 2),
                "lst_std_c": 1.8,
                "lst_p90_c": round(lst + 2.5, 2),
                "lst_dry_c": round(lst + 1.5, 2),
                "lst_wet_c": round(lst - 1.5, 2),
                "lst_early_23_24_c": round(lst - 0.2, 2),
                "lst_late_25_26_c": round(lst + 0.2, 2),
                "uhi_intensity_c": round(lst - 30.0, 2),
            }
        )
    return pd.DataFrame(rows)


class TestIdleLandMapperV6(unittest.TestCase):
    def test_modules_a_to_d_pipeline_integrity(self):
        df = _make_synthetic_test_sites(60)
        df_a = compute_behavioral_intelligence(df)
        self.assertTrue((df_a["behavioral_uncertainty"].between(0.0, 1.0)).all())
        self.assertTrue((df_a["land_use_consistency"].between(0.0, 1.0)).all())

        df_b, geei_val = compute_environmental_performance(df_a)
        self.assertTrue((df_b["geei_score"].between(0.0, 100.0)).all())
        # Tree canopy must have significantly higher GEEI than built-up urban
        tree_geei = float(df_b.loc[df_b["land_cover_group"] == "tree_canopy", "geei_score"].mean())
        built_geei = float(df_b.loc[df_b["land_cover_group"] == "built_up_urban", "geei_score"].mean())
        self.assertGreater(tree_geei, built_geei + 20.0)
        self.assertGreater(geei_val["weight_sensitivity_200_runs"]["mean_spearman_rho"], 0.90)

        df_c, sim_sum = simulate_environmental_opportunities(df_b, random_state=42)
        # Simulated park scenario on underutilized land must predict cooling (delta <= 0) with valid 90% CI bounds
        under = df_c[df_c["land_cover_group"] == "underutilized_shrub_grass"]
        self.assertLess(float(under["sim_delta_lst_urban_park_c"].mean()), 0.0)
        self.assertTrue((under["sim_park_ci_low_c"] <= under["sim_park_ci_high_c"]).all())
        self.assertIn("thermal_model_validation", sim_sum)

        df_d, prio_bench, prio_sum = compute_investment_prioritization(df_c)
        # Water sites must not be prioritized above top candidate underutilized parcels
        self.assertLess(
            float(df_d.loc[df_d["land_cover_group"] == "water_wetland", "investment_priority_score"].max()),
            float(df_d.loc[df_d["land_cover_group"] == "underutilized_shrub_grass", "investment_priority_score"].max()),
        )
        # Ownership constraint must never assume 100% public availability for private sites
        non_anchor = df_d[~df_d["is_anchor"]]
        self.assertTrue((non_anchor["ownership_feasibility_factor"] < 1.0).all())
        self.assertGreaterEqual(len(prio_bench), 6)
        self.assertIn("efficiency_gain_vs_random_pct", prio_sum)

    def test_500m_wall_to_wall_csv_integrity(self):
        from pathlib import Path

        p500 = Path(__file__).resolve().parent.parent / "data" / "eastern_bangkok_500m_predictions.csv"
        if p500.exists():
            g = pd.read_csv(p500)
            self.assertGreaterEqual(len(g), 1500)
            self.assertFalse(g["cell_id"].duplicated().any())
            self.assertTrue(g["lst_mean_c"].between(20.0, 58.0).all())
            self.assertTrue(g["geei_score"].between(0.0, 100.0).all())
            self.assertTrue(g["investment_priority_score"].between(0.0, 100.0).all())
            self.assertTrue((g["sim_park_ci_low_c"] <= g["sim_park_ci_high_c"]).all())

    def test_77_provinces_reference_and_national_v6_integrity(self):
        from pathlib import Path
        from src.thailand_provinces import PROVINCES_DF, assign_province_and_region

        self.assertEqual(len(PROVINCES_DF), 77)
        self.assertEqual(PROVINCES_DF["province_th"].nunique(), 77)
        p_th, _, reg_th, _ = assign_province_and_region(
            np.array([13.756, 18.788, 16.442, 7.880]),
            np.array([100.502, 98.985, 102.836, 98.392]),
        )
        self.assertEqual(list(p_th), ["กรุงเทพมหานคร", "เชียงใหม่", "ขอนแก่น", "ภูเก็ต"])
        self.assertEqual(len(set(reg_th)), 4)

        nat_p = Path(__file__).resolve().parent.parent / "data" / "thailand_v6_national_predictions.csv"
        if nat_p.exists():
            ndf = pd.read_csv(nat_p)
            self.assertGreaterEqual(len(ndf), 20000)
            self.assertEqual(ndf["province_th"].nunique(), 77)
            self.assertFalse(ndf["cell_id"].duplicated().any())
            self.assertTrue(ndf["lst_mean_c"].between(15.0, 58.0).all())
            self.assertTrue(ndf["veg_geei_score"].between(0.0, 100.0).all())
            self.assertTrue(ndf["investment_priority_score"].between(0.0, 100.0).all())
            self.assertTrue((ndf["sim_delta_lst_park_c"] <= 0.0).all())

    def test_module_e_plantability_spillover_submodular_optimizer(self):
        from pathlib import Path
        from src.planting_optimizer import optimize_planting_network

        p500 = Path(__file__).resolve().parent.parent / "data" / "eastern_bangkok_500m_predictions.csv"
        if p500.exists():
            g = pd.read_csv(p500)
            enr, sel, summary = optimize_planting_network(g, k_sites=15, carbon_weight=0.35, scale="500m", run_benchmarks=True)
            self.assertEqual(len(sel), 15)
            # 100% of selected sites must be physically plantable (no water/intact forest/solid concrete)
            self.assertEqual(summary["optimal_portfolio"]["plantable_compliance_pct"], 100.0)
            self.assertTrue(enr.loc[sel, "is_physically_plantable"].all())
            self.assertGreater(summary["optimal_portfolio"]["total_carbon_tco2_yr"], 100.0)
            # Submodular optimizer must strictly outperform Highest-LST, Naive Top-K, and Random on wide-area cooling
            gains = summary["gains_pct"]
            self.assertGreater(gains["cooling_vs_random_pct"], 50.0)
            self.assertGreater(gains["cooling_vs_highest_lst_pct"], 20.0)
            self.assertGreater(gains["cooling_vs_naive_topk_pct"], 10.0)

    def test_module_f_forest_encroachment_national_integrity(self):
        from pathlib import Path

        fp = Path(__file__).resolve().parent.parent / "data" / "thailand_forest_encroachment_national.csv"
        if fp.exists():
            df = pd.read_csv(fp)
            self.assertGreaterEqual(len(df), 20000)
            self.assertTrue(df["encroachment_risk_score"].between(0.0, 100.0).all())
            # Non-forest cells must strictly have 0 encroachment risk score
            non_forest = df[~df["is_monitored_forest"].astype(bool)]
            self.assertTrue((non_forest["encroachment_risk_score"] == 0.0).all())
            # Must monitor substantial real Thai forest cells across multiple regions
            forest = df[df["is_monitored_forest"].astype(bool)]
            self.assertGreater(len(forest), 5000)
            self.assertGreaterEqual(forest["region_th"].nunique(), 5)


if __name__ == "__main__":
    unittest.main()
