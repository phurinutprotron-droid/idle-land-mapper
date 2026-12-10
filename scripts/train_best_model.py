"""Full training, Spatial CV benchmarking (7 models), edge-case audit, and artifact saving."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo_data import generate_demo_dataset
from src.features import extract_parcel_features
from src.model import save_training_artifacts, train_and_score
from src.reasoning import explain_parcel_decision
from src.tax_gap import annotate_tax_gap


def main() -> None:
    print("=== 1. Generating 1,440-parcel ALL-THAILAND Dataset (6 regions, 24 zones, 35 features) ===")
    parcels_df, ts_df = generate_demo_dataset(n_parcels=1440, seed=42)
    missing_pct = ts_df["ndvi"].isna().mean() * 100.0
    print(f"Parcels: {len(parcels_df)} | Monthly rows: {len(ts_df)} | Cloud-masked optical NaNs: {missing_pct:.1f}%")

    print("\n=== 2. Extracting 31 Cloud-Robust Multi-Index + Harmonic Regression Features ===")
    feat_df = extract_parcel_features(parcels_df, ts_df)

    print("\n=== 3. Training & Benchmarking 7 Models under Strict Spatial GroupKFold CV (27 blocks) ===")
    res = train_and_score(feat_df, random_state=42, run_full_benchmark=True, target_precision=0.95)

    print("\n--- Model Comparison Table (Spatial GroupKFold CV) ---")
    print(res.benchmark_df.to_string(index=False))

    print(f"\n--- Best Model Metrics ---")
    print(f"Macro-F1          : {res.macro_f1:.4f}")
    print(f"Balanced Accuracy : {res.balanced_accuracy:.4f}")
    print(f"ROC-AUC (OVR)     : {res.roc_auc_ovr:.4f}")
    print(f"Log-Loss          : {res.logloss:.4f}")
    print(
        f"FP Guard (>=95% P): threshold={res.high_precision_threshold} -> "
        f"Precision={res.precision_at_threshold:.4f}, Recall={res.recall_at_threshold:.4f}"
    )

    print("\n--- Confusion Matrix ---")
    print(res.confusion_df.to_string())

    print("\n--- Edge-Case Subtype Accuracy Audit ---")
    scored = annotate_tax_gap(res.scored_df)
    scored["correct"] = scored["predicted_class"] == scored["true_class"]
    audit = scored.groupby(["true_class", "subtype"], as_index=False).agg(
        count=("correct", "size"),
        accuracy=("correct", "mean"),
    )
    audit["accuracy"] = (audit["accuracy"] * 100).round(1)
    print(audit.to_string(index=False))

    print("\n--- Top 10 Feature Importances ---")
    print(res.feature_importance_df.head(10).to_string(index=False))

    print("\n--- Sample Explainable AI Reasoning (Highest-Risk Parcel) ---")
    top_row = scored.sort_values("inspection_risk_score", ascending=False).iloc[0]
    print(f"Parcel: {top_row['parcel_id']} ({top_row['district_name']}) | Pred: {top_row['predicted_class']} (Risk {top_row['inspection_risk_score']})")
    for b in explain_parcel_decision(top_row):
        print("  ", b)

    save_training_artifacts(res, ROOT / "models")
    print(f"\nSaved trained ensemble & report to {ROOT / 'models'}")


if __name__ == "__main__":
    main()
