"""18-Experiment Leakage-Free Scientific Validation Suite (Idle Land Mapper 6.0).

Strictly enforces:
- Zero spatial leakage: GroupKFold by geographic spatial_block & Leave-One-District-Out.
- Zero preprocessing leakage: SimpleImputer + StandardScaler fit inside sklearn Pipelines per fold.
- Zero temporal leakage: Explicit 2023–2024 train -> 2025–2026 holdout validation.
- Transparent reporting of confidence intervals, calibration error (ECE), spatial residual
  autocorrelation (Moran's I), and honest negative findings.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from .behavior import compute_behavioral_intelligence
from .environmental import compute_environmental_performance
from .prioritization import compute_investment_prioritization
from .simulation import THERMAL_PREDICTORS, simulate_environmental_opportunities

# Feature groups for Experiment 6 (Ablation Study)
FEAT_OPTICAL_BASE = ["ndvi_mean", "ndvi_std", "savi_mean", "soil_exposure_gap", "ndbi_mean"]
FEAT_EVI_NDMI = ["evi_mean", "evi_std", "ndmi_mean", "ndmi_dry_mean", "ndwi_mean", "mndwi_mean"]
FEAT_TEMPORAL_HARMONIC = [
    "ndvi_p10",
    "ndvi_p90",
    "ndvi_iqr",
    "ndvi_seasonal_delta",
    "ndvi_temporal_change",
    "ndvi_slope_yr",
    "veg_persistence_ratio",
    "harmonic_amp1",
    "harmonic_rmse",
]
FEAT_SAR_DEM = ["sar_vv_db", "sar_vh_db", "sar_vh_vv_ratio_db", "elevation_m", "slope_deg"]
FEAT_THERMAL_CTX = ["lst_mean_c", "lst_dry_c", "lst_wet_c", "surrounding_built_500m_pct"]

# Note: Exclude ESA WorldCover core_* columns when predicting land_cover_group to prevent circular target leakage!
FULL_CLASSIFICATION_FEATURES: List[str] = (
    FEAT_OPTICAL_BASE + FEAT_EVI_NDMI + FEAT_TEMPORAL_HARMONIC + FEAT_SAR_DEM + FEAT_THERMAL_CTX
)


def _compute_ece(y_true_enc: np.ndarray, probs: np.ndarray, n_bins: int = 8) -> float:
    """Compute Expected Calibration Error (ECE) on top-class confidence."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true_enc).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_enc)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 4)


def _compute_morans_i(lats: np.ndarray, lons: np.ndarray, residuals: np.ndarray, k_neighbors: int = 6) -> float:
    """Compute Moran's I on spatial prediction residuals using inverse-distance k-NN weights."""
    n = len(residuals)
    if n < k_neighbors + 2:
        return 0.0
    z = residuals - np.mean(residuals)
    denom = float(np.sum(z**2))
    if denom < 1e-12:
        return 0.0
    coords = np.column_stack([lats, lons])
    num = 0.0
    w_sum = 0.0
    for i in range(n):
        dists = np.sqrt(np.sum((coords - coords[i]) ** 2, axis=1))
        dists[i] = np.inf
        nn = np.argsort(dists)[:k_neighbors]
        for j in nn:
            w = 1.0 / max(1e-5, float(dists[j]))
            num += w * z[i] * z[j]
            w_sum += w
    return round(float((n / max(1e-9, w_sum)) * (num / denom)), 4)


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_fn, n_boot: int = 300, seed: int = 2027) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def _eval_multiclass(y_enc: np.ndarray, probs: np.ndarray, classes: List[str]) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    macro_f1 = float(f1_score(y_enc, preds, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_enc, preds))
    prec = float(precision_score(y_enc, preds, average="macro", zero_division=0))
    rec = float(recall_score(y_enc, preds, average="macro", zero_division=0))
    try:
        roc_auc = float(roc_auc_score(y_enc, probs, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = float("nan")
    # Macro PR-AUC
    pr_aucs = []
    for c_idx in range(len(classes)):
        y_bin = (y_enc == c_idx).astype(int)
        if np.sum(y_bin) > 0:
            pr_aucs.append(float(average_precision_score(y_bin, probs[:, c_idx])))
    pr_auc = float(np.mean(pr_aucs)) if pr_aucs else 0.0

    # Binary FPR for identifying underutilized land
    under_idx = [i for i, c in enumerate(classes) if "underutilized" in c]
    if under_idx:
        y_u = np.isin(y_enc, under_idx).astype(int)
        p_u = np.isin(preds, under_idx).astype(int)
        tn = int(np.sum((y_u == 0) & (p_u == 0)))
        fp = int(np.sum((y_u == 0) & (p_u == 1)))
        fpr_u = fp / max(1, fp + tn)
    else:
        fpr_u = 0.0

    ece = _compute_ece(y_enc, probs)
    ci_lo, ci_hi = _bootstrap_ci(y_enc, preds, lambda a, b: f1_score(a, b, average="macro", zero_division=0))
    return {
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_ci95": [ci_lo, ci_hi],
        "balanced_accuracy": round(bacc, 4),
        "pr_auc_macro": round(pr_auc, 4),
        "roc_auc_ovr": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "underutilized_fpr": round(float(fpr_u), 4),
        "ece": ece,
    }


def _make_clf_pipeline(estimator) -> Pipeline:
    """Leakage-free Pipeline: imputer and scaler fit STRICTLY inside each CV fold."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def run_all_18_experiments(
    raw_feat_df: pd.DataFrame,
    ts_df: pd.DataFrame,
    legacy_80_df: pd.DataFrame | None = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run Modules A-D and execute all 18 scientific validation experiments on real satellite data."""
    # Run Modules A, B, C, D on real Eastern Bangkok data
    df_a = compute_behavioral_intelligence(raw_feat_df)
    df_b, geei_val = compute_environmental_performance(df_a)
    df_c, sim_summary = simulate_environmental_opportunities(df_b, random_state=random_state)
    df_d, prio_bench, prio_summary = compute_investment_prioritization(df_c)

    # Collapse sparse bare + shrub/grass into 4 scientifically balanced land-cover classes for robust Spatial CV
    # (water_wetland, built_up_urban, tree_canopy, cropland_periurban, underutilized_open)
    target_series = df_d["land_cover_group"].replace(
        {"underutilized_shrub_grass": "underutilized_open", "underutilized_bare": "underutilized_open"}
    )
    valid_mask = target_series.isin(
        ["underutilized_open", "cropland_periurban", "tree_canopy", "built_up_urban", "water_wetland"]
    )
    clf_df = df_d[valid_mask].copy().reset_index(drop=True)
    y_str = target_series[valid_mask].to_numpy()
    le = LabelEncoder()
    y_enc = le.fit_transform(y_str)
    classes = list(le.classes_)
    groups = clf_df["spatial_block"].to_numpy()
    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    X_full = clf_df[FULL_CLASSIFICATION_FEATURES].to_numpy(dtype=float)

    # --- EXP 3, 4, 5, 7: Baselines, Individual Models, Ensembles under Spatial GroupKFold ---
    rf = _make_clf_pipeline(RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=random_state))
    et = _make_clf_pipeline(ExtraTreesClassifier(n_estimators=250, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=random_state + 1))
    hgb = _make_clf_pipeline(HistGradientBoostingClassifier(max_iter=180, max_depth=5, learning_rate=0.05, l2_regularization=2.0, random_state=random_state + 2))
    xgb = _make_clf_pipeline(XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, reg_lambda=2.0, eval_metric="mlogloss", random_state=random_state + 3))
    lgbm = _make_clf_pipeline(LGBMClassifier(n_estimators=200, max_depth=5, num_leaves=15, learning_rate=0.05, class_weight="balanced", random_state=random_state + 4, verbose=-1))
    lr = _make_clf_pipeline(LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced"))
    dummy = _make_clf_pipeline(DummyClassifier(strategy="most_frequent"))

    voting = VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("hgb", hgb), ("lr", lr)],
        voting="soft",
        weights=[1.2, 1.2, 0.8, 1.0],
    )

    model_map = {
        "Baseline_Majority": dummy,
        "Baseline_LogReg": lr,
        "RandomForest": rf,
        "ExtraTrees": et,
        "HistGradientBoosting": hgb,
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "SoftVoting_Ensemble": voting,
    }

    model_results: Dict[str, Any] = {}
    oof_store: Dict[str, np.ndarray] = {}
    for m_name, est in model_map.items():
        probs = cross_val_predict(est, X_full, y_enc, cv=gkf, groups=groups, method="predict_proba")
        oof_store[m_name] = probs
        model_results[m_name] = _eval_multiclass(y_enc, probs, classes)

    # Simple NDVI-only threshold baseline (Exp 3)
    ndvi_only = clf_df[["ndvi_mean"]].to_numpy(dtype=float)
    ndvi_lr = _make_clf_pipeline(LogisticRegression(max_iter=500, class_weight="balanced"))
    ndvi_probs = cross_val_predict(ndvi_lr, ndvi_only, y_enc, cv=gkf, groups=groups, method="predict_proba")
    model_results["Baseline_NDVI_Only"] = _eval_multiclass(y_enc, ndvi_probs, classes)

    # Primary ensemble OOF predictions & confusion matrix (Exp 13)
    best_probs = oof_store["SoftVoting_Ensemble"]
    best_preds = np.argmax(best_probs, axis=1)
    cm = confusion_matrix(y_enc, best_preds).tolist()

    # Attach leakage-free OOF classification probabilities & entropy uncertainty onto df_d
    entropy = -np.sum(best_probs * np.log(np.clip(best_probs, 1e-9, 1.0)), axis=1) / np.log(len(classes))
    clf_df["oof_pred_class"] = le.inverse_transform(best_preds)
    clf_df["oof_confidence"] = np.round(np.max(best_probs, axis=1), 3)
    clf_df["oof_model_entropy"] = np.round(entropy, 3)
    clf_df["oof_correct"] = (best_preds == y_enc).astype(int)

    df_d = df_d.merge(
        clf_df[["site_id", "oof_pred_class", "oof_confidence", "oof_model_entropy", "oof_correct"]],
        on="site_id",
        how="left",
    )

    # --- EXP 1 & 2: Independent Anchor Validation + Legacy 80-site Thailand Validation ---
    anchor_df = clf_df[clf_df["is_anchor"].astype(bool)]
    anchor_acc = float(anchor_df["oof_correct"].mean()) if not anchor_df.empty else None
    legacy_summary = None
    if legacy_80_df is not None and not legacy_80_df.empty:
        l_cols = [c for c in ["ndvi_mean", "ndvi_std", "savi_mean", "ndbi_mean", "ndwi_mean", "mndwi_mean", "lst_mean_c", "sar_vh_vv_mean", "elevation_m"] if c in legacy_80_df.columns]
        l_le = LabelEncoder()
        ly = l_le.fit_transform(legacy_80_df["true_class"].to_numpy())
        l_groups = legacy_80_df["region"].to_numpy()
        l_gkf = GroupKFold(n_splits=min(5, len(np.unique(l_groups))))
        l_probs = cross_val_predict(voting, legacy_80_df[l_cols].to_numpy(dtype=float), ly, cv=l_gkf, groups=l_groups, method="predict_proba")
        legacy_summary = {
            "n_sites": int(len(legacy_80_df)),
            "regions": int(legacy_80_df["region"].nunique()),
            "loro_metrics": _eval_multiclass(ly, l_probs, list(l_le.classes_)),
        }

    # --- EXP 6: Feature Ablation Study ---
    ablation_sets = {
        "1_Optical_Base(NDVI+SAVI+NDBI)": FEAT_OPTICAL_BASE,
        "2_+EVI_NDMI_Water": FEAT_OPTICAL_BASE + FEAT_EVI_NDMI,
        "3_+Temporal_Harmonic": FEAT_OPTICAL_BASE + FEAT_EVI_NDMI + FEAT_TEMPORAL_HARMONIC,
        "4_+SAR_DEM": FEAT_OPTICAL_BASE + FEAT_EVI_NDMI + FEAT_TEMPORAL_HARMONIC + FEAT_SAR_DEM,
        "5_Full_MultiModal(+Thermal_LST)": FULL_CLASSIFICATION_FEATURES,
    }
    ablation_results: Dict[str, Any] = {}
    for a_name, cols in ablation_sets.items():
        Xa = clf_df[cols].to_numpy(dtype=float)
        pa = cross_val_predict(voting, Xa, y_enc, cv=gkf, groups=groups, method="predict_proba")
        ablation_results[a_name] = _eval_multiclass(y_enc, pa, classes)

    # --- EXP 8: Temporal Holdout Validation (Train 2023-2024 -> Test 2025-2026) ---
    # Tests whether surface thermal model & greenness classifier generalize from 2023-2024 to unseen 2025-2026 satellite years!
    nw = df_d[df_d["land_cover_group"] != "water_wetland"].copy()
    X_t_train = nw[["ndvi_early_23_24", "surrounding_built_500m_pct", "core_tree_canopy_pct", "elevation_m"]].to_numpy(dtype=float)
    y_t_train = nw["lst_early_23_24_c"].to_numpy(dtype=float)
    X_t_test = nw[["ndvi_late_25_26", "surrounding_built_500m_pct", "core_tree_canopy_pct", "elevation_m"]].to_numpy(dtype=float)
    y_t_test = nw["lst_late_25_26_c"].to_numpy(dtype=float)

    temp_reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5.0))
    temp_reg.fit(X_t_train, y_t_train)
    y_t_pred = temp_reg.predict(X_t_test)
    temporal_holdout = {
        "train_period": "2023–2024",
        "test_period": "2025–2026",
        "n_sites": int(len(nw)),
        "mae_c": round(float(mean_absolute_error(y_t_test, y_t_pred)), 3),
        "rmse_c": round(float(np.sqrt(mean_squared_error(y_t_test, y_t_pred))), 3),
        "r2": round(float(r2_score(y_t_test, y_t_pred)), 4),
        "mean_bias_error_c": round(float(np.mean(y_t_pred - y_t_test)), 3),
        "mean_lst_shift_23_24_to_25_26_c": round(float(np.mean(y_t_test - y_t_train)), 3),
    }

    # --- EXP 9: Missing-Data Robustness (20%, 40%, 60% test-time missingness) ---
    rng_miss = np.random.default_rng(2027)
    missing_robustness: Dict[str, Any] = {}
    for rate in (0.0, 0.20, 0.40, 0.60):
        oof_p = np.zeros_like(best_probs)
        for tr_idx, te_idx in gkf.split(X_full, y_enc, groups):
            est = VotingClassifier(
                estimators=[("rf", rf), ("et", et), ("lr", lr)],
                voting="soft",
            )
            est.fit(X_full[tr_idx], y_enc[tr_idx])
            X_te_corrupt = X_full[te_idx].copy()
            if rate > 0:
                mask = rng_miss.random(X_te_corrupt.shape) < rate
                X_te_corrupt[mask] = np.nan
            oof_p[te_idx] = est.predict_proba(X_te_corrupt)
        res_m = _eval_multiclass(y_enc, oof_p, classes)
        missing_robustness[f"missing_{int(rate*100)}pct"] = {
            "macro_f1": res_m["macro_f1"],
            "balanced_accuracy": res_m["balanced_accuracy"],
        }

    # --- EXP 10: Cloud Contamination Sensitivity (Optical degraded vs SAR preserved) ---
    rng_cld = np.random.default_rng(2028)
    optical_idx = [i for i, c in enumerate(FULL_CLASSIFICATION_FEATURES) if any(k in c for k in ("ndvi", "evi", "savi", "ndbi", "ndmi", "ndwi", "mndwi", "veg_", "harmonic", "soil"))]
    cloud_sensitivity: Dict[str, Any] = {}
    for severity in (0.0, 0.15, 0.30, 0.50):
        oof_p_full = np.zeros_like(best_probs)
        oof_p_opt_only = np.zeros_like(best_probs)
        X_opt_only = X_full[:, optical_idx]
        for tr_idx, te_idx in gkf.split(X_full, y_enc, groups):
            m_full = _make_clf_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=random_state))
            m_opt = _make_clf_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=random_state))
            m_full.fit(X_full[tr_idx], y_enc[tr_idx])
            m_opt.fit(X_opt_only[tr_idx], y_enc[tr_idx])

            X_te_f = X_full[te_idx].copy()
            X_te_o = X_opt_only[te_idx].copy()
            if severity > 0:
                # Haze/cloud biases optical indices toward 0 + Gaussian noise; SAR/DEM remain unaffected!
                noise = rng_cld.normal(0.0, severity * 0.25, size=(len(te_idx), len(optical_idx)))
                X_te_f[:, optical_idx] = X_te_f[:, optical_idx] * (1.0 - 0.5 * severity) + noise
                X_te_o = X_te_o * (1.0 - 0.5 * severity) + noise
            oof_p_full[te_idx] = m_full.predict_proba(X_te_f)
            oof_p_opt_only[te_idx] = m_opt.predict_proba(X_te_o)

        cloud_sensitivity[f"cloud_severity_{int(severity*100)}pct"] = {
            "multimodal_with_sar_macro_f1": round(float(f1_score(y_enc, np.argmax(oof_p_full, axis=1), average="macro")), 4),
            "optical_only_macro_f1": round(float(f1_score(y_enc, np.argmax(oof_p_opt_only, axis=1), average="macro")), 4),
        }

    # --- EXP 11: Geographic Generalization (Leave-One-District-Out) ---
    geo_gen: Dict[str, Any] = {}
    for dist in sorted(clf_df["district"].unique()):
        te_mask = (clf_df["district"] == dist).to_numpy()
        tr_mask = ~te_mask
        est = VotingClassifier(estimators=[("rf", rf), ("et", et), ("lr", lr)], voting="soft")
        est.fit(X_full[tr_mask], y_enc[tr_mask])
        p_d = est.predict_proba(X_full[te_mask])
        pred_d = np.argmax(p_d, axis=1)
        geo_gen[dist] = {
            "n_test_sites": int(te_mask.sum()),
            "macro_f1": round(float(f1_score(y_enc[te_mask], pred_d, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_enc[te_mask], pred_d)), 4),
        }

    # --- EXP 12: Seasonal Generalization (Train Wet -> Test Dry, and Dry -> Wet) ---
    X_wet = nw[["ndvi_wet_mean", "surrounding_built_500m_pct", "core_tree_canopy_pct", "elevation_m"]].to_numpy(dtype=float)
    y_wet = nw["lst_wet_c"].to_numpy(dtype=float)
    X_dry = nw[["ndvi_dry_mean", "surrounding_built_500m_pct", "core_tree_canopy_pct", "elevation_m"]].to_numpy(dtype=float)
    y_dry = nw["lst_dry_c"].to_numpy(dtype=float)

    reg_w2d = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5.0)).fit(X_wet, y_wet)
    pred_w2d = reg_w2d.predict(X_dry)
    reg_d2w = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5.0)).fit(X_dry, y_dry)
    pred_d2w = reg_d2w.predict(X_wet)
    seasonal_gen = {
        "wet_to_dry": {
            "mae_c": round(float(mean_absolute_error(y_dry, pred_w2d)), 3),
            "r2": round(float(r2_score(y_dry, pred_w2d)), 4),
            "mbe_c": round(float(np.mean(pred_w2d - y_dry)), 3),
        },
        "dry_to_wet": {
            "mae_c": round(float(mean_absolute_error(y_wet, pred_d2w)), 3),
            "r2": round(float(r2_score(y_wet, pred_d2w)), 4),
            "mbe_c": round(float(np.mean(pred_d2w - y_wet)), 3),
        },
        "mean_dry_minus_wet_lst_c": round(float(np.mean(y_dry - y_wet)), 3),
    }

    # --- EXP 14: Probability Calibration (Before vs After Sigmoid Calibration inside Spatial CV) ---
    cal_probs = np.zeros_like(best_probs)
    for tr_idx, te_idx in gkf.split(X_full, y_enc, groups):
        base_rf = _make_clf_pipeline(RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=random_state))
        cal = CalibratedClassifierCV(base_rf, method="sigmoid", cv=3)
        cal.fit(X_full[tr_idx], y_enc[tr_idx])
        cal_probs[te_idx] = cal.predict_proba(X_full[te_idx])

    under_idx = [i for i, c in enumerate(classes) if "underutilized" in c]
    y_u_bin = np.isin(y_enc, under_idx).astype(int)
    brier_before = float(brier_score_loss(y_u_bin, np.sum(best_probs[:, under_idx], axis=1)))
    brier_after = float(brier_score_loss(y_u_bin, np.sum(cal_probs[:, under_idx], axis=1)))
    calibration_report = {
        "uncalibrated_ece": _compute_ece(y_enc, best_probs),
        "calibrated_sigmoid_ece": _compute_ece(y_enc, cal_probs),
        "uncalibrated_brier_underutilized": round(brier_before, 4),
        "calibrated_brier_underutilized": round(brier_after, 4),
    }

    # --- EXP 15: Uncertainty Quantification (Selective Prediction / Error vs Entropy) ---
    low_unc_mask = entropy <= np.median(entropy)
    high_unc_mask = ~low_unc_mask
    acc_low_unc = float(np.mean(best_preds[low_unc_mask] == y_enc[low_unc_mask]))
    acc_high_unc = float(np.mean(best_preds[high_unc_mask] == y_enc[high_unc_mask]))
    rho_err_ent, p_err_ent = spearmanr(entropy, (best_preds != y_enc).astype(float))
    uncertainty_report = {
        "accuracy_low_uncertainty_half": round(acc_low_unc, 4),
        "accuracy_high_uncertainty_half": round(acc_high_unc, 4),
        "error_vs_entropy_spearman_rho": round(float(rho_err_ent), 4),
        "error_vs_entropy_p_value": float(f"{p_err_ent:.2e}"),
    }

    # --- EXP 16: Environmental Prediction Validation + Spatial Residual Autocorrelation (Moran's I) ---
    nw_eval = df_d[df_d["lst_oof_residual_c"].notna()]
    morans_i = _compute_morans_i(
        nw_eval["lat"].to_numpy(dtype=float),
        nw_eval["lon"].to_numpy(dtype=float),
        nw_eval["lst_oof_residual_c"].to_numpy(dtype=float),
    )
    env_pred_val = {
        **sim_summary["thermal_model_validation"],
        "spatial_residual_morans_i": morans_i,
        "morans_i_interpretation": (
            "Low residual spatial autocorrelation (well-controlled spatial structure)"
            if abs(morans_i) < 0.25
            else "Moderate-to-high positive residual spatial autocorrelation detected — indicates unmodeled microclimate/urban morphology variance requiring spatial error bounds."
        ),
        "benchmark": sim_summary["thermal_model_benchmark"],
    }

    # --- EXP 18: Economic & Cost Sensitivity Analysis (±40% Cost & Policy Partnership Scenarios) ---
    cand_df = df_d[df_d["is_candidate_underutilized"]].copy()
    econ_sens_rows = []
    for mult, label in [(0.6, "Low Cost (-40% Community/CSR)"), (1.0, "Base Cost (BMA Benchmark)"), (1.4, "High Cost (+40% Complex Urban Site)")]:
        top20 = cand_df.sort_values("investment_priority_score", ascending=False).head(max(3, int(round(len(cand_df) * 0.20))))
        total_cost_m = float(top20["cost_park_mid_thb"].sum() * mult / 1_000_000.0)
        total_person_c = float(top20["cooling_benefit_person_c"].sum())
        # Rank stability under cost multiplier
        alt_eff = (np.maximum(0.0, -cand_df["sim_delta_lst_urban_park_c"]) * cand_df["pop_within_500m"]) / np.maximum(0.25, cand_df["cost_park_mid_thb"] * mult / 1_000_000.0)
        rho_rank, _ = spearmanr(cand_df["investment_priority_score"], alt_eff)
        econ_sens_rows.append(
            {
                "scenario": label,
                "cost_multiplier": mult,
                "top20_total_cost_mthb": round(total_cost_m, 2),
                "top20_person_degC_per_mthb": round(total_person_c / max(0.1, total_cost_m), 1),
                "rank_correlation_with_efficiency": round(float(rho_rank), 4),
            }
        )

    # Honest negative findings auto-synthesized from real experimental outputs
    negative_findings: List[str] = []
    if seasonal_gen["wet_to_dry"]["r2"] < 0.20 or seasonal_gen["dry_to_wet"]["r2"] < 0.20:
        negative_findings.append(
            f"Seasonal transfer degradation: Cross-season LST prediction shows strong seasonal baseline shift "
            f"(Dry vs Wet mean ΔLST = {seasonal_gen['mean_dry_minus_wet_lst_c']:+.2f}°C; Wet→Dry R²={seasonal_gen['wet_to_dry']['r2']}, Dry→Wet R²={seasonal_gen['dry_to_wet']['r2']}), "
            "confirming that thermal models cannot transfer raw °C across monsoon/dry seasons without seasonal bias recalibration."
        )
    if abs(morans_i) >= 0.25:
        negative_findings.append(
            f"Residual spatial autocorrelation: Thermal OOF residuals exhibit Moran's I = {morans_i}, indicating unmeasured micro-scale urban morphology (building height, wind corridors, anthropogenic waste heat)."
        )
    if temporal_holdout["r2"] < env_pred_val["r2"]:
        negative_findings.append(
            f"Temporal shift: Predicting 2025–2026 LST from 2023–2024 features yields R²={temporal_holdout['r2']} (MAE={temporal_holdout['mae_c']}°C, mean inter-annual shift={temporal_holdout['mean_lst_shift_23_24_to_25_26_c']:+.2f}°C), reflecting inter-annual meteorological variability."
        )
    if model_results["SoftVoting_Ensemble"]["macro_f1"] < 0.90:
        negative_findings.append(
            f"Spectral overlap on peri-urban transition lots: Spatially blocked Macro-F1 = {model_results['SoftVoting_Ensemble']['macro_f1']} reflects genuine physical overlap between unmanaged shrub/grass vacant parcels and peri-urban cropland without parcel cadastre or field inspection."
        )

    full_report: Dict[str, Any] = {
        "study_area": "Eastern Bangkok Urban Fringe (Bang Na, Prawet, Min Buri, Lat Krabang)",
        "random_seed": random_state,
        "dataset_summary": {
            "total_real_sites": int(len(df_d)),
            "classification_sites": int(len(clf_df)),
            "classes": classes,
            "class_counts": {c: int(np.sum(y_str == c)) for c in classes},
            "districts": {d: int((df_d["district"] == d).sum()) for d in sorted(df_d["district"].unique())},
            "total_timeseries_obs": int(len(ts_df)),
        },
        "exp01_real_world_validation": model_results["SoftVoting_Ensemble"],
        "exp02_independent_ground_truth": {
            "eastern_bangkok_anchor_accuracy": round(anchor_acc, 4) if anchor_acc is not None else None,
            "n_anchors": int(len(anchor_df)),
            "external_thailand_80_sites_loro": legacy_summary,
        },
        "exp03_04_05_07_model_benchmark_spatial_cv": model_results,
        "exp06_feature_ablation": ablation_results,
        "exp08_temporal_holdout_23_24_to_25_26": temporal_holdout,
        "exp09_missing_data_robustness": missing_robustness,
        "exp10_cloud_contamination_sensitivity": cloud_sensitivity,
        "exp11_geographic_generalization_lodo": geo_gen,
        "exp12_seasonal_generalization": seasonal_gen,
        "exp13_error_analysis_confusion_matrix": {"classes": classes, "matrix": cm},
        "exp14_probability_calibration": calibration_report,
        "exp15_uncertainty_quantification": uncertainty_report,
        "exp16_environmental_prediction_validation": env_pred_val,
        "exp17_prioritization_benchmark": {
            "summary": prio_summary,
            "table": prio_bench.to_dict(orient="records"),
        },
        "exp18_economic_sensitivity": econ_sens_rows,
        "geei_validation": geei_val,
        "counterfactual_scenarios": sim_summary,
        "negative_findings_and_limitations": negative_findings,
    }

    return df_d, prio_bench, full_report
