"""Train & Benchmark on REAL Ground-Truth Labels using 5 Satellites (Ablation: S2-Only vs All 5 Satellites).

Usage:
    uv run python scripts/train_from_real_labels.py --csv data/real_labels_template.csv
    uv run python scripts/train_from_real_labels.py --csv data/real_labels_template.csv --use-cache
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import fit_harmonic_regression
from src.multi_satellite import (
    fetch_copernicus_dem_point,
    fetch_esa_worldcover_point,
    fetch_landsat_thermal_point,
    fetch_sentinel1_sar_point,
)
from src.stac_live import fetch_live_sentinel2_point, scan_live_sentinel2_subgrid


S2_ONLY_FEATURES = [
    "ndvi_mean",
    "ndvi_std",
    "savi_mean",
    "soil_exposure_gap",
    "ndbi_mean",
    "recent_greenup_jump",
    "harmonic_amp1",
    "agri_continuity_ratio",
    "veg_coverage_pct",
]

REMOTE_SENSING_FEATURES = S2_ONLY_FEATURES + [
    "sar_vh_vv_mean",
    "sar_vv_mean",
    "lst_mean_c",
    "lst_max_c",
    "elevation_m",
    "slope_deg",
    "esa_wc_cropland",
    "esa_wc_built",
    "esa_wc_grass_shrub",
]

FIVE_SAT_FEATURES = REMOTE_SENSING_FEATURES + [
    "est_price_per_sqw",
    "area_rai",
]

TARGET_ACCURACY = 0.90


def extract_real_5sat_row(row: pd.Series, max_s2_scenes: int = 8) -> Dict:
    """Pull real data from all 5 satellites for a single ground-truth coordinate."""
    lat, lon = float(row["lat"]), float(row["lon"])
    s2 = fetch_live_sentinel2_point(lat, lon, start_date="2023-01-01", end_date="2026-12-09", max_cloud=25, max_scenes=max_s2_scenes)
    grid, _ = scan_live_sentinel2_subgrid(lat, lon, grid_size=5, step_px=3)
    s1 = fetch_sentinel1_sar_point(lat, lon, max_scenes=4)
    l8 = fetch_landsat_thermal_point(lat, lon, max_scenes=4)
    dem = fetch_copernicus_dem_point(lat, lon)
    wc = fetch_esa_worldcover_point(lat, lon)

    if s2.empty:
        return {}

    ndvi = s2["ndvi"].to_numpy(dtype=float)
    savi = s2["savi"].to_numpy(dtype=float)
    ndbi = s2["ndbi"].to_numpy(dtype=float)
    months = ((s2["date"] - s2["date"].min()).dt.days / 30.44).to_numpy(dtype=float)
    mid = max(1, len(ndvi) // 2)
    amp1 = fit_harmonic_regression(months, ndvi)[0] if len(ndvi) >= 6 else 0.0

    veg_cov = float((grid["ndvi"] >= 0.30).mean() * 100.0) if not grid.empty else np.nan
    wc_code = str(wc.get("code") or "")

    return {
        "parcel_id": row["parcel_id"],
        "lat": lat,
        "lon": lon,
        "district_code": row.get("district_code", "unknown"),
        "area_rai": float(row.get("area_rai", 8.0)),
        "est_price_per_sqw": float(row.get("est_price_per_sqw", 50_000.0)),
        "true_class": str(row["true_class"]),
        "n_s2_scenes": len(s2),
        "n_s1_scenes": len(s1),
        "n_l8_scenes": len(l8),
        "ndvi_mean": round(float(np.mean(ndvi)), 4),
        "ndvi_std": round(float(np.std(ndvi)), 4),
        "savi_mean": round(float(np.mean(savi)), 4),
        "soil_exposure_gap": round(float(np.mean(ndvi) - np.mean(savi)), 4),
        "ndbi_mean": round(float(np.mean(ndbi)), 4),
        "recent_greenup_jump": round(float(np.mean(ndvi[mid:]) - np.mean(ndvi[:mid])), 4) if len(ndvi) >= 4 else 0.0,
        "harmonic_amp1": round(float(amp1), 4),
        "agri_continuity_ratio": round(float(np.mean(ndvi >= 0.35)), 4),
        "veg_coverage_pct": round(veg_cov, 1) if not np.isnan(veg_cov) else round(float(np.clip((np.mean(ndvi) - 0.15) / 0.45 * 100.0, 0, 100)), 1),
        "sar_vh_vv_mean": round(float(s1["vh_vv_ratio_db"].mean()), 2) if not s1.empty else -7.5,
        "sar_vv_mean": round(float(s1["vv_db"].mean()), 2) if not s1.empty else -9.0,
        "lst_mean_c": round(float(l8["lst_celsius"].mean()), 1) if not l8.empty else 36.0,
        "lst_max_c": round(float(l8["lst_celsius"].max()), 1) if not l8.empty else 40.0,
        "elevation_m": float(dem["elevation_m"]) if dem.get("elevation_m") is not None else 10.0,
        "slope_deg": float(dem["slope_deg"]) if dem.get("slope_deg") is not None else 1.5,
        "esa_wc_cropland": 1 if wc_code == "40" else 0,
        "esa_wc_built": 1 if wc_code == "50" else 0,
        "esa_wc_grass_shrub": 1 if wc_code in ("20", "30", "60") else 0,
    }


def evaluate_feature_set(df: pd.DataFrame, feature_cols: List[str], label: str) -> Dict:
    """Evaluate Ensemble with StratifiedKFold CV on real ground-truth dataset."""
    X = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    le = LabelEncoder()
    y = le.fit_transform(df["true_class"].to_numpy())

    min_class_count = int(pd.Series(y).value_counts().min())
    n_splits = max(2, min(5, min_class_count))
    if min_class_count < 2:
        print(f"Warning: '{label}' has a class with <2 samples; need >=2 samples per class for CV.")
        return {"label": label, "accuracy": None, "macro_f1": None, "model": None, "le": le}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    ens = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42)),
            ("et", ExtraTreesClassifier(n_estimators=250, class_weight="balanced", random_state=43)),
        ],
        voting="soft",
    )
    oof = cross_val_predict(ens, X, y, cv=skf)
    acc = float(accuracy_score(y, oof))
    mf1 = float(f1_score(y, oof, average="macro"))
    ens.fit(X, y)

    print(f"\n--- {label} ({len(feature_cols)} features, {n_splits}-fold CV) ---")
    print(f"Accuracy : {acc:.1%} | Macro-F1 : {mf1:.4f}")
    print(classification_report(le.inverse_transform(y), le.inverse_transform(oof), zero_division=0))
    return {"label": label, "accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "model": ens, "le": le}


def load_or_extract(csv_path: Path, cache_path: Path, use_cache: bool, max_scenes: int) -> pd.DataFrame:
    labels = pd.read_csv(csv_path)
    keys = ["parcel_id", "lat", "lon", "district_code", "true_class"]
    if labels.empty or labels[keys].isna().any().any():
        raise ValueError(f"Missing IDs, coordinates, zones or labels in {csv_path}")
    if labels["parcel_id"].duplicated().any() or labels.duplicated(["lat", "lon"]).any():
        raise ValueError(f"Duplicate parcel IDs or coordinates in {csv_path}")

    if use_cache and cache_path.is_file():
        cached = pd.read_csv(cache_path)
        indices = [*keys, "area_rai", "est_price_per_sqw"]
        expected = labels.assign(
            area_rai=labels.get("area_rai", 8.0), est_price_per_sqw=labels.get("est_price_per_sqw", 50_000.0)
        )
        if cached.empty or any(col not in cached for col in [*indices, *FIVE_SAT_FEATURES]):
            raise ValueError(f"Invalid feature cache: {cache_path}")
        lhs = cached[indices].set_index("parcel_id").sort_index()
        if set(lhs.index) != set(expected["parcel_id"]) or not lhs.index.is_unique:
            raise ValueError(f"Cache does not cover the current labels in {csv_path}; run without --use-cache")
        rhs = expected[indices].set_index("parcel_id").reindex(lhs.index)
        try:
            pd.testing.assert_frame_equal(lhs, rhs, check_dtype=False)
        except AssertionError as exc:
            raise ValueError(f"Cache does not match {csv_path}; run without --use-cache to refresh it") from exc
        print(f"Loaded {len(cached)} cached rows from {cache_path}")
        return cached

    print(f"Extracting satellite features for {len(labels)} points from {csv_path.name}...")
    records = []
    for n, (_, row) in enumerate(labels.iterrows(), 1):
        print(f"  [{n}/{len(labels)}] {row['parcel_id']} ({row['true_class']})...", flush=True)
        record = extract_real_5sat_row(row, max_s2_scenes=max_scenes)
        if record:
            records.append(record)
    if not records:
        raise ValueError(f"No usable Sentinel-2 observations for {csv_path}")
    features = pd.DataFrame(records)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(cache_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(features)} feature rows to {cache_path}")
    return features


def check_holdout(training: pd.DataFrame, holdout: pd.DataFrame) -> None:
    for columns in (["parcel_id"], ["lat", "lon"], ["district_code"]):
        if not training[columns].merge(holdout[columns], on=columns).empty:
            raise ValueError(f"Training and holdout overlap on {', '.join(columns)}")
    if set(holdout["true_class"]) != set(training["true_class"]):
        raise ValueError("The independent holdout must cover exactly the classes in training")


def scored_metrics(actual: pd.Series, predicted: np.ndarray, labels=None) -> Dict:
    matches = np.asarray(actual == predicted)
    if labels is None:
        labels = sorted(actual.unique())
    per_class = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
    return {
        "n": int(len(actual)),
        "correct": int(matches.sum()),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "class_recall": {str(label): per_class[label]["recall"] for label in labels},
    }


def spatial_metrics(df: pd.DataFrame, model, columns: List[str], fill_value=None) -> Dict | None:
    groups = df["district_code"]
    if groups.nunique() < 2:
        return None
    x, y = df[columns], df["true_class"]
    if fill_value is not None:
        x = x.fillna(fill_value)
    splits = list(LeaveOneGroupOut().split(x, y, groups=groups))
    if any(y.iloc[train].nunique() < 2 for train, _ in splits):
        return None
    predicted = cross_val_predict(model, x.to_numpy(dtype=float), y, cv=splits)
    return scored_metrics(y, predicted)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real 5-satellite features and run S2-only vs 5-Sat ablation.")
    parser.add_argument("--csv", default="data/real_labels_template.csv", help="Path to ground-truth labeled CSV")
    parser.add_argument("--cache", default="data/real_5sat_features.csv", help="Path to save/load extracted real features")
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached features CSV without re-fetching STAC")
    parser.add_argument("--max-scenes", type=int, default=8, help="Max Sentinel-2 scenes per point")
    parser.add_argument("--holdout-csv", type=Path, help="Independently labeled CSV from districts absent in training")
    parser.add_argument("--holdout-cache", type=Path, default=Path("data/real_holdout_features.csv"))
    args = parser.parse_args()

    train_path = ROOT / args.csv
    holdout_path = ROOT / args.holdout_csv if args.holdout_csv else None
    holdout_labels = pd.read_csv(holdout_path) if holdout_path else None
    paths = [train_path, ROOT / args.cache]
    if holdout_path is not None:
        paths += [holdout_path, ROOT / args.holdout_cache]
        check_holdout(pd.read_csv(train_path), holdout_labels)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Use separate input and cache paths for training and holdout")
    feat_df = load_or_extract(train_path, ROOT / args.cache, args.use_cache, args.max_scenes)

    # Filter out classes with < 2 samples for CV benchmarking
    counts = feat_df["true_class"].value_counts()
    valid_classes = counts[counts >= 2].index.tolist()
    eval_df = feat_df[feat_df["true_class"].isin(valid_classes)].copy()
    print(f"\nEvaluating on {len(eval_df)} real parcels across classes: {counts.to_dict()}")
    if len(valid_classes) < 2:
        parser.error("Training needs at least two classes with two usable points each")
    if holdout_labels is not None and set(holdout_labels["true_class"]) != set(valid_classes):
        parser.error("Every holdout class needs at least two usable training points")

    res_s2 = evaluate_feature_set(eval_df, S2_ONLY_FEATURES, "Model A: Sentinel-2 Optical Only")
    res_5s = evaluate_feature_set(eval_df, FIVE_SAT_FEATURES, "Model B: All 5 Satellites (S2 + S1 SAR + Landsat Thermal + DEM + ESA WorldCover)")

    if res_s2["accuracy"] is not None and res_5s["accuracy"] is not None:
        gain_acc = (res_5s["accuracy"] - res_s2["accuracy"]) * 100.0
        gain_f1 = res_5s["macro_f1"] - res_s2["macro_f1"]
        print(f"\n=== REAL-DATA ABLATION RESULT: 5-Sat vs S2-Only ===")
        print(f"Accuracy change : {gain_acc:+.1f}% ({res_s2['accuracy']:.1%} -> {res_5s['accuracy']:.1%})")
        print(f"Macro-F1 change : {gain_f1:+.4f} ({res_s2['macro_f1']:.4f} -> {res_5s['macro_f1']:.4f})")

    if res_5s["model"] is not None:
        regularized = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), SVC(C=1.0, class_weight="balanced")
        )
        spatial = {
            "baseline": spatial_metrics(eval_df, res_5s["model"], FIVE_SAT_FEATURES, fill_value=0),
            "remote_sensing_svm": spatial_metrics(eval_df, regularized, REMOTE_SENSING_FEATURES),
        }
        print("\nLeave-one-district-out (exploratory):")
        for name, result in spatial.items():
            if result:
                print(f"  {name}: {result['correct']}/{result['n']} ({result['accuracy']:.1%}), Macro-F1 {result['macro_f1']:.4f}")
            else:
                print(f"  {name}: insufficient districts or classes for spatial CV")

        regularized.fit(eval_df[REMOTE_SENSING_FEATURES].to_numpy(dtype=float), eval_df["true_class"])
        holdout_result = None
        if holdout_path:
            holdout_df = load_or_extract(holdout_path, ROOT / args.holdout_cache, args.use_cache, args.max_scenes)
            observed = scored_metrics(
                holdout_df["true_class"],
                regularized.predict(holdout_df[REMOTE_SENSING_FEATURES].to_numpy(dtype=float)),
                labels=sorted(valid_classes),
            )
            requested = len(holdout_labels)
            holdout_result = {
                **observed,
                "n_requested": requested,
                "coverage": observed["n"] / requested,
                "accuracy_all_requested": observed["correct"] / requested,
            }
            print(f"Independent holdout: {observed['correct']}/{requested} ({holdout_result['accuracy_all_requested']:.1%}); {observed['n']} usable")
        else:
            print("No independent holdout supplied; 90% accuracy is unverified.")

        out_dir = ROOT / "models"
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": res_5s["model"], "label_encoder": res_5s["le"], "features": FIVE_SAT_FEATURES},
            out_dir / "idle_land_real_5sat.joblib",
        )
        rep = {
            "n_real_parcels": len(eval_df),
            "s2_only": {"accuracy": res_s2["accuracy"], "macro_f1": res_s2["macro_f1"]},
            "five_satellites": {"accuracy": res_5s["accuracy"], "macro_f1": res_5s["macro_f1"]},
            "excluded_classes": sorted(set(counts.index) - set(valid_classes)),
            "districts_per_class": eval_df.groupby("true_class")["district_code"].nunique().to_dict(),
            "leave_one_district_out": spatial,
            "independent_holdout": holdout_result,
            "target_accuracy": TARGET_ACCURACY,
            "target_reached_on_holdout": (
                holdout_result["accuracy_all_requested"] >= TARGET_ACCURACY if holdout_result else None
            ),
        }
        (out_dir / "real_ablation_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved real-data trained model to {out_dir / 'idle_land_real_5sat.joblib'}")


if __name__ == "__main__":
    main()
