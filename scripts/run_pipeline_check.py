"""End-to-end CLI verification script for the Idle Land Mapper Demo pipeline."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo_data import generate_demo_dataset
from src.features import extract_parcel_features
from src.model import train_and_score
from src.tax_gap import annotate_tax_gap


def main() -> None:
    parcels_df, ts_df = generate_demo_dataset(n_parcels=140, seed=42)
    feat_df = extract_parcel_features(parcels_df, ts_df)
    res = train_and_score(feat_df, random_state=42)
    scored = annotate_tax_gap(res.scored_df)

    print(f"Parcels processed : {len(scored)}")
    print(f"Time-series rows  : {len(ts_df)}")
    print(f"Spatial CV MacroF1: {res.macro_f1:.4f}")
    print("\nPredicted class counts:")
    print(scored["predicted_class"].value_counts().to_string())
    print("\nEstimated annual Tax Gap by district (THB):")
    print(scored.groupby("district_name")["est_tax_gap_thb"].sum().round(0).to_string())
    print("\nTop 5 highest-risk parcels:")
    cols = ["parcel_id", "district_name", "predicted_class", "inspection_risk_score", "est_tax_gap_thb"]
    print(scored.sort_values("inspection_risk_score", ascending=False)[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
