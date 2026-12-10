"""Fast offline model selection & confusion-matrix analysis on the 80 REAL All-Thailand sites."""

import json
from pathlib import Path
import shutil
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "real_thailand_80_features.csv")

COLS_19 = [
    "ndvi_mean",
    "ndvi_std",
    "savi_mean",
    "soil_exposure_gap",
    "ndbi_mean",
    "ndwi_mean",
    "mndwi_mean",
    "water_scl_ratio",
    "recent_greenup_jump",
    "harmonic_amp1",
    "agri_continuity_ratio",
    "veg_coverage_pct",
    "sar_vh_vv_mean",
    "sar_vv_mean",
    "sar_vh_mean",
    "lst_mean_c",
    "lst_max_c",
    "elevation_m",
    "slope_deg",
]

# Feature set without elevation/slope (which vary by region and can hurt LORO generalization)
COLS_PHYSICAL_17 = [c for c in COLS_19 if c not in ("elevation_m", "slope_deg")]

le = LabelEncoder()
y = le.fit_transform(df["true_class"].to_numpy())
regions = df["region"].to_numpy()
south_mask = df["region"] == "ภาคใต้ และตะวันตก"
wa_mask = south_mask & df["true_class"].isin(["water", "active_agriculture"])

candidates = {
    "RF+ET (19 feat)": (
        COLS_19,
        VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)),
                ("et", ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=43)),
            ],
            voting="soft",
        ),
    ),
    "RF+ET+LogReg (19 feat)": (
        COLS_19,
        VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)),
                ("et", ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=43)),
                ("lr", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.8, class_weight="balanced", max_iter=1000))])),
            ],
            voting="soft",
        ),
    ),
    "RF+ET+SVM (19 feat)": (
        COLS_19,
        VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)),
                ("et", ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=43)),
                ("svm", Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1.5, probability=True, class_weight="balanced", random_state=44))])),
            ],
            voting="soft",
        ),
    ),
    "RF+ET+SVM (17 phys feat)": (
        COLS_PHYSICAL_17,
        VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42)),
                ("et", ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=43)),
                ("svm", Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1.5, probability=True, class_weight="balanced", random_state=44))])),
            ],
            voting="soft",
        ),
    ),
    "RF+ET+LogReg+SVM (17 phys feat)": (
        COLS_PHYSICAL_17,
        VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=400, max_depth=7, min_samples_leaf=2, class_weight="balanced", random_state=42)),
                ("et", ExtraTreesClassifier(n_estimators=400, max_depth=7, min_samples_leaf=2, class_weight="balanced", random_state=43)),
                ("lr", Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.6, class_weight="balanced", max_iter=1000))])),
                ("svm", Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1.2, probability=True, class_weight="balanced", random_state=44))])),
            ],
            voting="soft",
        ),
    ),
}

best_score = -1.0
best_name = None
best_info = None

for name, (cols, clf) in candidates.items():
    X = df[cols].fillna(0.0).to_numpy(dtype=float)
    oof_st = cross_val_predict(clf, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    oof_lo = cross_val_predict(clf, X, y, cv=LeaveOneGroupOut(), groups=regions)

    acc_st, f1_st = accuracy_score(y, oof_st), f1_score(y, oof_st, average="macro")
    acc_lo, f1_lo = accuracy_score(y, oof_lo), f1_score(y, oof_lo, average="macro")

    yt = le.inverse_transform(y)
    yp_st = le.inverse_transform(oof_st)
    yp_lo = le.inverse_transform(oof_lo)

    s_acc_st = accuracy_score(yt[south_mask], yp_st[south_mask])
    s_acc_lo = accuracy_score(yt[south_mask], yp_lo[south_mask])
    wa_acc_st = accuracy_score(yt[wa_mask], yp_st[wa_mask])
    wa_cross = int(
        np.sum(
            ((yt[wa_mask] == "water") & (yp_st[wa_mask] == "active_agriculture"))
            | ((yt[wa_mask] == "active_agriculture") & (yp_st[wa_mask] == "water"))
        )
    )
    wa_cross_lo = int(
        np.sum(
            ((yt[wa_mask] == "water") & (yp_lo[wa_mask] == "active_agriculture"))
            | ((yt[wa_mask] == "active_agriculture") & (yp_lo[wa_mask] == "water"))
        )
    )

    print(
        f"{name:32s} | 5F={acc_st:.1%} (F1={f1_st:.3f}) | LORO={acc_lo:.1%} (F1={f1_lo:.3f}) "
        f"| South5F={s_acc_st:.1%} SouthLORO={s_acc_lo:.1%} | Water<->Agri err: 5F={wa_cross}, LORO={wa_cross_lo}"
    )

    # Composite selection score emphasizing LORO generalization + 5-fold + zero water<->agri errors
    score = 0.45 * f1_lo + 0.35 * f1_st + 0.20 * s_acc_st - 0.10 * (wa_cross + wa_cross_lo)
    if score > best_score:
        best_score = score
        best_name = name
        best_info = (cols, clf, oof_st, oof_lo, acc_st, f1_st, acc_lo, f1_lo, s_acc_st, s_acc_lo, wa_acc_st, wa_cross, wa_cross_lo)

cols, clf, oof_st, oof_lo, acc_st, f1_st, acc_lo, f1_lo, s_acc_st, s_acc_lo, wa_acc_st, wa_cross, wa_cross_lo = best_info
print(f"\n>>> BEST MODEL: {best_name}")
yt = le.inverse_transform(y)
yp_st = le.inverse_transform(oof_st)
yp_lo = le.inverse_transform(oof_lo)

print("\nAll-Thailand 5-Fold Confusion Matrix:")
labels = list(le.classes_)
print(pd.DataFrame(confusion_matrix(yt, yp_st, labels=labels), index=labels, columns=labels))

print("\nSouthern Thailand (40 sites) 5-Fold Confusion Matrix:")
print(pd.DataFrame(confusion_matrix(yt[south_mask], yp_st[south_mask], labels=labels), index=labels, columns=labels))

print("\nSouthern Thailand (40 sites) LORO (Unseen Region) Confusion Matrix:")
print(pd.DataFrame(confusion_matrix(yt[south_mask], yp_lo[south_mask], labels=labels), index=labels, columns=labels))

# Fit best model on all 80 real sites and save!
X_best = df[cols].fillna(0.0).to_numpy(dtype=float)
clf.fit(X_best, y)

bundle = {
    "model": clf,
    "label_encoder": le,
    "features": cols,
    "dataset": "real_thailand_80_south_water_agri_enhanced",
    "model_name": best_name,
    "metrics": {
        "n_sites": int(len(df)),
        "n_south_sites": int(np.sum(south_mask)),
        "strat_acc": round(float(acc_st), 4),
        "strat_f1": round(float(f1_st), 4),
        "loro_acc": round(float(acc_lo), 4),
        "loro_f1": round(float(f1_lo), 4),
        "south_overall_acc_5fold": round(float(s_acc_st), 4),
        "south_overall_acc_loro": round(float(s_acc_lo), 4),
        "south_water_agri_acc_5fold": round(float(wa_acc_st), 4),
        "south_water_agri_cross_errors_5fold": wa_cross,
        "south_water_agri_cross_errors_loro": wa_cross_lo,
    },
}

th_path = ROOT / "models" / "idle_land_real_thailand.joblib"
app_path = ROOT / "models" / "idle_land_real_pure36.joblib"
joblib.dump(bundle, th_path)
shutil.copy2(th_path, app_path)

rep_path = ROOT / "models" / "real_south_water_agri_report.json"
rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
rep["best_tuned_model"] = {"name": best_name, **bundle["metrics"]}
rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nSaved best model -> {th_path} & {app_path}")
