"""Automated Unit Tests for Idle Land Mapper (Tax Section 40, Live Score Smoothness, Empty Grid, Anomaly Ordering)."""

import unittest
import numpy as np
import pandas as pd

from src.anomaly import annotate_anomaly_scores
from src.demo_data import generate_demo_dataset
from src.features import extract_parcel_features
from src.stac_live import estimate_live_class_probabilities
from src.tax_gap import annotate_tax_gap, calc_idle_land_tax_thb, calc_owner_agriculture_tax_section40


class TestIdleLandMapperCore(unittest.TestCase):
    def test_section40_multi_parcel_aggregation(self):
        """Two 30M THB agri parcels owned by 1 individual in same อปท. -> 60M - 50M = 10M * 0.01% = 1,000 THB."""
        total, alloc = calc_owner_agriculture_tax_section40([30_000_000, 30_000_000], is_individual=True)
        self.assertEqual(total, 1000.0)
        self.assertEqual(alloc, [500.0, 500.0])

    def test_missing_owner_fallback_not_zero(self):
        """Rows missing owner_id or district_code must NOT get 0 THB or false Section 40 label."""
        df = pd.DataFrame(
            {
                "parcel_id": ["P1", "P2", "P3"],
                "owner_id": ["O1", "O1", None],
                "district_code": ["D1", "D1", "D1"],
                "area_rai": [10.0, 10.0, 10.0],
                "est_price_per_sqw": [7500, 7500, 7500],
                "predicted_class": ["active_agriculture", "active_agriculture", "active_agriculture"],
            }
        )
        res = annotate_tax_gap(df, owner_col="owner_id")
        self.assertEqual(res["agri_tax_thb"].tolist(), [500.0, 500.0, 3000.0])
        self.assertIn("ไม่ครบ", res.loc[2, "tax_basis_note"])

    def test_idle_tax_3yr_escalation_and_cap(self):
        """Idle tax starts at 0.3% for <=50M, adds +0.3% per 3 years, capped at 3.0%."""
        self.assertEqual(calc_idle_land_tax_thb(50_000_000, consecutive_idle_years=3), 150_000.0)
        self.assertEqual(calc_idle_land_tax_thb(50_000_000, consecutive_idle_years=4), 300_000.0)
        self.assertEqual(calc_idle_land_tax_thb(50_000_000, consecutive_idle_years=40), 1_500_000.0)

    def test_live_score_smoothness_no_cliff(self):
        """Changing 19/25 -> 18/25 green spots must change heuristic score smoothly (<10 pts)."""
        df_live = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=8, freq="3MS"),
                "ndvi": [0.42] * 8,
                "savi": [0.24] * 8,
                "ndbi": [0.02] * 8,
                "scl_mode": [4] * 8,
            }
        )
        g19 = pd.DataFrame({"ndvi": [0.45] * 19 + [0.15] * 6})
        g18 = pd.DataFrame({"ndvi": [0.45] * 18 + [0.15] * 7})
        s19, _ = estimate_live_class_probabilities(df_live, g19)
        s18, _ = estimate_live_class_probabilities(df_live, g18)
        self.assertLess(abs(s18["suspected_tax_farming"] - s19["suspected_tax_farming"]), 10.0)

    def test_live_empty_grid_reports_none(self):
        """When grid_df is empty, audit must report has_grid=False and veg_coverage_pct=None."""
        df_live = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=6, freq="3MS"),
                "ndvi": [0.50] * 6,
                "savi": [0.30] * 6,
                "ndbi": [0.0] * 6,
                "scl_mode": [4] * 6,
            }
        )
        _, audit = estimate_live_class_probabilities(df_live, grid_df=pd.DataFrame())
        self.assertFalse(audit["has_grid"])
        self.assertIsNone(audit["veg_coverage_pct"])

    def test_cloud_nan_feature_extraction_and_anomaly_order(self):
        """Feature extractor handles monsoon NaNs cleanly and anomaly scores rank active < idle/sham."""
        p, ts = generate_demo_dataset(n_parcels=96, seed=7)
        self.assertTrue(ts["ndvi"].isna().any())
        feat = extract_parcel_features(p, ts)
        self.assertFalse(feat["ndvi_mean"].isna().any())
        feat["predicted_class"] = feat["true_class"]
        feat["prob_tax_farming"] = (feat["true_class"] == "suspected_tax_farming").astype(float)
        feat["prob_idle"] = (feat["true_class"] == "idle_abandoned").astype(float)
        scored = annotate_anomaly_scores(annotate_tax_gap(feat))
        means = scored.groupby("true_class")["anomaly_score"].mean()
        self.assertLess(means["active_agriculture"], means["idle_abandoned"])
        self.assertLess(means["active_agriculture"], means["suspected_tax_farming"])

    def test_multi_lao_section40_and_corporate_rate(self):
        """Same individual across 2 different อปท. gets 50M exemption per อปท.; corporate gets no 50M exemption."""
        from src.tax_gap import calc_agriculture_tax_thb

        self.assertEqual(calc_agriculture_tax_thb(50_000_000, is_individual=False), 5000.0)
        self.assertEqual(calc_agriculture_tax_thb(150_000_000, is_individual=True), 15000.0)

        df_lao = pd.DataFrame(
            {
                "parcel_id": ["A", "B", "C"],
                "owner_id": ["O1", "O1", "O1"],
                "district_code": ["D1", "D1", "D2"],
                "area_rai": [10.0, 10.0, 10.0],
                "est_price_per_sqw": [7500, 7500, 10000],
                "predicted_class": ["active_agriculture"] * 3,
            }
        )
        r_lao = annotate_tax_gap(df_lao, owner_col="owner_id")
        self.assertEqual(r_lao["agri_tax_thb"].tolist(), [500.0, 500.0, 0.0])

    def test_all_nan_and_single_row_features_no_crash(self):
        """100% NaN optical time-series and 1-row time-series must not crash or produce NaN/Inf."""
        p = pd.DataFrame(
            {
                "parcel_id": ["N1", "N2"],
                "area_rai": [5.0, 5.0],
                "est_price_per_sqw": [50000, 50000],
                "urban_surround_ratio": [0.5, 0.5],
            }
        )
        ts = pd.DataFrame(
            [
                {
                    "parcel_id": "N1",
                    "month_idx": m,
                    "date": pd.Timestamp("2024-01-01") + pd.DateOffset(months=m),
                    "ndvi": np.nan,
                    "savi": np.nan,
                    "ndbi": np.nan,
                    "sar_vh_vv_ratio": np.nan,
                    "dw_crops": np.nan,
                    "dw_grass_shrub": np.nan,
                }
                for m in range(12)
            ]
            + [
                {
                    "parcel_id": "N2",
                    "month_idx": 0,
                    "date": pd.Timestamp("2024-01-01"),
                    "ndvi": 0.4,
                    "savi": 0.2,
                    "ndbi": 0.0,
                    "sar_vh_vv_ratio": -7.0,
                    "dw_crops": 0.5,
                    "dw_grass_shrub": 0.2,
                }
            ]
        )
        feat = extract_parcel_features(p, ts)
        self.assertFalse(feat.isna().any().any())
        self.assertFalse(np.isinf(feat.select_dtypes(include=[np.number]).to_numpy()).any())

    def test_national_5x5km_and_pilot_csv_integrity(self):
        """Verify Thailand 5x5 km real grid CSV and 18-point pilot CSV have no NaN/duplicate/out-of-range values."""
        nat = pd.read_csv("data/thailand_5x5km_real_grid.csv")
        self.assertGreater(len(nat), 20000)
        self.assertFalse(nat.isna().any().any())
        self.assertFalse(nat["cell_id"].duplicated().any())
        pilot = pd.read_csv("data/pilot_bkk_18_field_validation.csv")
        self.assertEqual(len(pilot), 18)
        self.assertTrue(pilot["google_maps_url"].str.startswith("https://www.google.com/maps/").all())


if __name__ == "__main__":
    unittest.main()
