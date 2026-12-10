"""Multi-model Spatial CV benchmarking, Stacking Ensemble, Probability Calibration & Precision Control."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from .features import FEATURE_COLUMNS


@dataclass
class ModelResult:
    scored_df: pd.DataFrame
    macro_f1: float
    balanced_accuracy: float
    roc_auc_ovr: float
    logloss: float
    high_precision_threshold: float
    precision_at_threshold: float
    recall_at_threshold: float
    report_df: pd.DataFrame
    confusion_df: pd.DataFrame
    benchmark_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    model: Any
    label_encoder: LabelEncoder


def _build_candidates(random_state: int = 42) -> Dict[str, Any]:
    """Build 5 diverse base learners + 2 ensembles (Soft Voting & Stacking)."""
    rf = RandomForestClassifier(
        n_estimators=350,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    et = ExtraTreesClassifier(
        n_estimators=350,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state + 1,
        n_jobs=-1,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=250,
        max_depth=6,
        learning_rate=0.05,
        l2_regularization=1.5,
        random_state=random_state + 2,
    )
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        random_state=random_state + 3,
        n_jobs=-1,
    )
    lgbm = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=random_state + 4,
        verbose=-1,
        n_jobs=-1,
    )

    voting = VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("xgb", xgb), ("lgbm", lgbm), ("hgb", hgb)],
        voting="soft",
        weights=[1.0, 0.9, 1.4, 1.4, 1.1],
    )

    stacking = StackingClassifier(
        estimators=[("rf", rf), ("et", et), ("xgb", xgb), ("lgbm", lgbm), ("hgb", hgb)],
        final_estimator=make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.8)),
        stack_method="predict_proba",
        cv=3,
        n_jobs=-1,
    )

    return {
        "RandomForest": rf,
        "ExtraTrees": et,
        "HistGBM": hgb,
        "XGBoost": xgb,
        "LightGBM": lgbm,
        "SoftVoting_Ensemble": voting,
        "Stacking_Ensemble": stacking,
    }


def _find_high_precision_threshold(
    y_true_binary: np.ndarray,
    risk_probs: np.ndarray,
    target_precision: float = 0.95,
    min_threshold: float = 0.65,
) -> Tuple[float, float, float]:
    """Find calibrated threshold (>= min_threshold) achieving >= target_precision (False-Positive Guard)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true_binary, risk_probs)
    valid = np.where((precisions[:-1] >= target_precision) & (thresholds >= min_threshold))[0]
    if len(valid) == 0:
        valid = np.where(precisions[:-1] >= target_precision)[0]
    if len(valid) == 0:
        best_idx = int(np.argmax(precisions[:-1]))
    else:
        best_idx = int(valid[np.argmax(recalls[valid])])
    return (
        round(float(max(min_threshold, thresholds[best_idx])), 3),
        round(float(precisions[best_idx]), 4),
        round(float(recalls[best_idx]), 4),
    )


def train_and_score(
    feature_df: pd.DataFrame,
    random_state: int = 42,
    run_full_benchmark: bool = True,
    target_precision: float = 0.95,
) -> ModelResult:
    """Benchmark models with Spatial GroupKFold CV, pick the best ensemble, and calibrate risk tiers."""
    X = feature_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    le = LabelEncoder()
    y_enc = le.fit_transform(feature_df["true_class"].to_numpy())
    classes: List[str] = list(le.classes_)
    groups = feature_df["spatial_block"].to_numpy()

    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    candidates = _build_candidates(random_state=random_state)
    eval_list = list(candidates.keys()) if run_full_benchmark else ["SoftVoting_Ensemble"]

    bench_rows = []
    best_name = ""
    best_score = -1.0
    best_oof_probs = None
    best_oof_preds = None

    for name in eval_list:
        est = candidates[name]
        oof_probs = cross_val_predict(est, X, y_enc, cv=gkf, groups=groups, method="predict_proba")
        oof_preds = np.argmax(oof_probs, axis=1)

        mf1 = float(f1_score(y_enc, oof_preds, average="macro"))
        bacc = float(balanced_accuracy_score(y_enc, oof_preds))
        auc = float(roc_auc_score(y_enc, oof_probs, multi_class="ovr", average="macro"))
        ll = float(log_loss(y_enc, oof_probs))

        bench_rows.append(
            {
                "Model": name,
                "Macro_F1": round(mf1, 4),
                "Balanced_Acc": round(bacc, 4),
                "ROC_AUC_OVR": round(auc, 4),
                "Log_Loss": round(ll, 4),
            }
        )
        # Rank primarily by Macro-F1, tie-break by lower Log-Loss (better calibration)
        composite = mf1 - 0.05 * ll
        if composite > best_score:
            best_score = composite
            best_name = name
            best_oof_probs = oof_probs
            best_oof_preds = oof_preds

    benchmark_df = pd.DataFrame(bench_rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)

    # Fit best model on full dataset
    best_model = candidates[best_name]
    best_model.fit(X, y_enc)

    # Feature importances (average of tree learners if ensemble)
    if hasattr(best_model, "named_estimators_"):
        imps = []
        for k in ("rf", "et", "xgb", "lgbm"):
            if k in best_model.named_estimators_:
                fi = best_model.named_estimators_[k].feature_importances_
                imps.append(fi / (np.sum(fi) + 1e-12))
        avg_imp = np.mean(imps, axis=0)
    elif hasattr(best_model, "feature_importances_"):
        fi = best_model.feature_importances_
        avg_imp = fi / (np.sum(fi) + 1e-12)
    else:
        avg_imp = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)

    fi_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": np.round(avg_imp, 4)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    y_true_str = le.inverse_transform(y_enc)
    y_pred_str = le.inverse_transform(best_oof_preds)

    macro_f1 = float(f1_score(y_enc, best_oof_preds, average="macro"))
    bacc = float(balanced_accuracy_score(y_enc, best_oof_preds))
    auc = float(roc_auc_score(y_enc, best_oof_probs, multi_class="ovr", average="macro"))
    ll = float(log_loss(y_enc, best_oof_probs))

    report_dict = classification_report(y_true_str, y_pred_str, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).T.round(3)

    cm = confusion_matrix(y_true_str, y_pred_str, labels=classes)
    confusion_df = pd.DataFrame(cm, index=[f"Actual: {c}" for c in classes], columns=[f"Pred: {c}" for c in classes])

    # High-Precision Guard (คุม False Positive สำหรับกลุ่มรกร้าง/ปลูกบังหน้า)
    idx_tax = classes.index("suspected_tax_farming")
    idx_idle = classes.index("idle_abandoned")
    p_tax = best_oof_probs[:, idx_tax]
    p_idle = best_oof_probs[:, idx_idle]
    combined_risk_prob = np.clip(p_tax + p_idle, 0.0, 1.0)

    y_risk_binary = np.isin(y_true_str, ["idle_abandoned", "suspected_tax_farming"]).astype(int)
    tau, prec_at_tau, rec_at_tau = _find_high_precision_threshold(
        y_risk_binary, combined_risk_prob, target_precision=target_precision
    )

    risk_score = np.clip((p_tax * 1.0 + p_idle * 0.90) * 100.0, 0.0, 100.0)
    risk_tier = np.where(
        combined_risk_prob >= tau,
        "สูงมาก (ลงตรวจทันที)",
        np.where(combined_risk_prob >= 0.45, "ปานกลาง (ตรวจภาพละเอียดเพิ่ม)", "ต่ำ (เกษตรจริง/พักดิน)"),
    )

    scored_df = feature_df.copy()
    scored_df["predicted_class"] = y_pred_str
    scored_df["prob_tax_farming"] = np.round(p_tax, 3)
    scored_df["prob_idle"] = np.round(p_idle, 3)
    scored_df["combined_risk_prob"] = np.round(combined_risk_prob, 3)
    scored_df["inspection_risk_score"] = np.round(risk_score, 1)
    scored_df["risk_tier"] = risk_tier

    return ModelResult(
        scored_df=scored_df,
        macro_f1=round(macro_f1, 4),
        balanced_accuracy=round(bacc, 4),
        roc_auc_ovr=round(auc, 4),
        logloss=round(ll, 4),
        high_precision_threshold=tau,
        precision_at_threshold=prec_at_tau,
        recall_at_threshold=rec_at_tau,
        report_df=report_df,
        confusion_df=confusion_df,
        benchmark_df=benchmark_df,
        feature_importance_df=fi_df,
        model=best_model,
        label_encoder=le,
    )


def save_training_artifacts(res: ModelResult, out_dir: Path) -> None:
    """Persist trained ensemble model + structured JSON evaluation report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": res.model, "label_encoder": res.label_encoder, "features": FEATURE_COLUMNS}, out_dir / "idle_land_ensemble.joblib")

    summary = {
        "best_model": res.benchmark_df.iloc[0]["Model"],
        "macro_f1": res.macro_f1,
        "balanced_accuracy": res.balanced_accuracy,
        "roc_auc_ovr": res.roc_auc_ovr,
        "log_loss": res.logloss,
        "false_positive_guard": {
            "target_precision": 0.95,
            "calibrated_threshold": res.high_precision_threshold,
            "achieved_precision": res.precision_at_threshold,
            "achieved_recall": res.recall_at_threshold,
        },
        "benchmark": res.benchmark_df.to_dict(orient="records"),
        "top_10_features": res.feature_importance_df.head(10).to_dict(orient="records"),
    }
    (out_dir / "training_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
