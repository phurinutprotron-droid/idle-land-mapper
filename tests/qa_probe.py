"""Deep QA & Boundary Stress Probe across all modules and datasets."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anomaly import annotate_anomaly_scores, compute_parcel_anomaly_breakdown
from src.features import extract_parcel_features
from src.multi_satellite import predict_live_5sat_ensemble, predict_live_real_pure36
from src.stac_live import estimate_live_class_probabilities
from src.tax_gap import (
    annotate_tax_gap,
    calc_agriculture_tax_thb,
    calc_idle_land_tax_thb,
    calc_owner_agriculture_tax_section40,
)


def main() -> None:
    issues = []

    # 1. Tax boundary checks
    c_tax = calc_agriculture_tax_thb(50_000_000, is_individual=False)
    if c_tax != 5000.0:
        issues.append(f"Corporate 50M agri tax expected 5000, got {c_tax}")

    p_tax = calc_agriculture_tax_thb(150_000_000, is_individual=True)
    if p_tax != 15000.0:
        issues.append(f"150M individual agri tax expected 15000, got {p_tax}")

    # Multi-LAO Section 40: same owner O1 in D1 (30M+30M=60M -> 1000) and D2 (40M -> 0)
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
    if r_lao["agri_tax_thb"].tolist() != [500.0, 500.0, 0.0]:
        issues.append(f"Multi-LAO Section 40 wrong: {r_lao['agri_tax_thb'].tolist()}")

    # Wait: what if same owner O1 has 1 agriculture parcel (30M) AND 1 idle parcel (30M) in same LAO?
    # Under Section 40, ONLY agricultural parcels should be aggregated for the 50M agri exemption!
    df_mixed = pd.DataFrame(
        {
            "parcel_id": ["M1", "M2"],
            "owner_id": ["O1", "O1"],
            "district_code": ["D1", "D1"],
            "area_rai": [10.0, 10.0],
            "est_price_per_sqw": [7500, 7500],
            "predicted_class": ["active_agriculture", "idle_abandoned"],
        }
    )
    r_mixed = annotate_tax_gap(df_mixed, owner_col="owner_id")
    print("Mixed-use owner check (30M agri + 30M idle in same LAO):", r_mixed[["parcel_id", "predicted_class", "agri_tax_thb", "idle_tax_thb", "est_tax_gap_thb"]].to_dict(orient="records"))

    # Negative/zero area_rai or price
    df_zero = pd.DataFrame(
        {
            "parcel_id": ["Z1"],
            "area_rai": [0.0],
            "est_price_per_sqw": [0],
            "predicted_class": ["idle_abandoned"],
            "est_idle_years": [0],
        }
    )
    r_zero = annotate_tax_gap(df_zero)
    if r_zero.isna().any().any():
        issues.append("NaN in zero-value tax_gap")

    # 2. Features with 100% NaN optical & 1-row timeseries
    p1 = pd.DataFrame(
        {
            "parcel_id": ["N1", "N2"],
            "area_rai": [5.0, 5.0],
            "est_price_per_sqw": [50000, 50000],
            "urban_surround_ratio": [0.5, 0.5],
        }
    )
    ts1 = pd.DataFrame(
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
    try:
        f1 = extract_parcel_features(p1, ts1)
        if f1.isna().any().any():
            issues.append(f"NaN in edge-case features: {f1.columns[f1.isna().any()].tolist()}")
        if np.isinf(f1.select_dtypes(include=[np.number]).to_numpy()).any():
            issues.append("Inf in edge-case features")
        print("Edge-case features (100% NaN & 1-row) OK!")
    except Exception as e:
        issues.append(f"extract_parcel_features crashed on 100% NaN / 1-row: {e}")

    # 3. Anomaly score with zero price / zero area
    try:
        z_row = pd.Series({"area_rai": 0.0, "est_price_per_sqw": 0.0})
        sc, bd, ind = compute_parcel_anomaly_breakdown(z_row)
        if not (0.0 <= sc <= 100.0) or any(np.isnan(v) or np.isinf(v) for v in ind.values()):
            issues.append(f"Invalid anomaly score on zero row: {sc}, {ind}")
    except Exception as e:
        issues.append(f"compute_parcel_anomaly_breakdown crashed on zero row: {e}")

    # 4. Live 1-row S2 inference check
    s2_one = pd.DataFrame(
        {"date": [pd.Timestamp("2026-01-01")], "ndvi": [0.45], "savi": [0.25], "ndbi": [0.02], "scl_mode": [4]}
    )
    try:
        sc1, au1 = estimate_live_class_probabilities(s2_one, None)
        if abs(sum(sc1.values()) - 100.0) > 1.0:
            issues.append(f"Live scores do not sum to 100: {sc1}")
        p5 = predict_live_5sat_ensemble(s2_one, None, pd.DataFrame(), pd.DataFrame(), {}, {})
        p36 = predict_live_real_pure36(s2_one, None, pd.DataFrame(), pd.DataFrame(), {})
        print("1-row live predictions OK:", p36)
    except Exception as e:
        issues.append(f"Live 1-row inference crashed: {e}")

    # 5. Data integrity checks on CSVs
    nat = pd.read_csv(ROOT / "data" / "thailand_5x5km_real_grid.csv")
    if nat.isna().any().any():
        issues.append("NaN in thailand_5x5km_real_grid.csv")
    if nat["cell_id"].duplicated().any():
        issues.append("Duplicate cell_id in thailand_5x5km_real_grid.csv")
    for col in ["built_pct", "crop_pct", "grass_idle_pct", "tree_pct", "water_pct", "fringe_risk_score"]:
        if (nat[col] < 0).any() or (nat[col] > 100).any():
            issues.append(f"Out-of-range {col} in national grid")

    pilot = pd.read_csv(ROOT / "data" / "pilot_bkk_18_field_validation.csv")
    if len(pilot) != 18:
        issues.append(f"Expected 18 pilot rows, got {len(pilot)}")
    if not pilot["google_maps_url"].str.startswith("https://www.google.com/maps/").all():
        issues.append("Invalid Google Maps URL in pilot sheet")

    print("\n=== QA PROBE COMPLETE ===")
    if issues:
        print("ISSUES FOUND:")
        for it in issues:
            print(" -", it)
        sys.exit(1)
    else:
        print("ZERO ISSUES FOUND IN ALL BOUNDARY CHECKS!")


if __name__ == "__main__":
    main()
