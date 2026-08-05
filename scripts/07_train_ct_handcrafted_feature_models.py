from pathlib import Path
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
FEATURES = BASE / "results" / "features"
TABLES = BASE / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

df = pd.read_csv(FEATURES / "baseline_ct_lesion_handcrafted_features.csv")

df = df[df["feature_status"] == "ok"].copy()
df["y"] = (df["fate_binary"] == "DISAPPEARING").astype(int)

fold_col = "fold_binary_group5"
folds = sorted(df[fold_col].unique())

summary = []
summary.append("=" * 100)
summary.append("Baseline CT handcrafted feature models")
summary.append("=" * 100)
summary.append(f"Rows: {len(df)}")
summary.append(f"Patients: {df['patient_id'].nunique()}")
summary.append(f"Positive class: DISAPPEARING")
summary.append(f"CPUs: {N_JOBS}")
summary.append("")
summary.append("Endpoint counts:")
summary.append(df["fate_binary"].value_counts().to_string())
summary.append("")

# -----------------------------
# Feature groups
# -----------------------------
id_cols = {
    "patient_id", "lesion_id", "img_id_bl", "topology_class", "fate_binary",
    "fate_3class", "fold_binary_group5", "feature_status", "y", "source_csv"
}

leakage_cols = {
    "volume_fu", "cog_fu", "cog_propagated", "cog_backpropagated",
    "merged_into", "use_for_challenge", "linking_unclear"
}

categorical_base = [c for c in ["lesion_type", "target_lesion"] if c in df.columns]

volume_features = [c for c in ["log_volume_bl"] if c in df.columns]

coordinate_features = [
    c for c in ["cog_bl_x", "cog_bl_y", "cog_bl_z"] if c in df.columns
]

patient_features = [
    c for c in [
        "patient_n_baseline_lesions",
        "patient_total_baseline_volume",
        "patient_median_baseline_volume",
        "patient_max_baseline_volume",
        "lesion_volume_fraction_of_patient",
        "lesion_volume_rank_within_patient",
    ] if c in df.columns
]

shape_features = [
    c for c in df.columns
    if (
        c.startswith("mask_")
        or c.startswith("bbox_")
        or c.startswith("pca_")
        or c.startswith("shape_")
    )
    and c not in id_cols
    and c not in leakage_cols
]

intensity_features = [
    c for c in df.columns
    if c.startswith("hu_")
    and c not in id_cols
    and c not in leakage_cols
]

# Remove nonnumeric accidental columns from numeric groups.
def numeric_existing(cols):
    out = []
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            out.append(c)
    return out

volume_features = numeric_existing(volume_features)
coordinate_features = numeric_existing(coordinate_features)
patient_features = numeric_existing(patient_features)
shape_features = numeric_existing(shape_features)
intensity_features = numeric_existing(intensity_features)

feature_sets = {
    "volume_only": {
        "numeric": volume_features,
        "categorical": [],
    },
    "intensity_only": {
        "numeric": intensity_features,
        "categorical": [],
    },
    "shape_only": {
        "numeric": shape_features,
        "categorical": [],
    },
    "ct_handcrafted": {
        "numeric": list(dict.fromkeys(volume_features + shape_features + intensity_features)),
        "categorical": [],
    },
    "ct_plus_metadata": {
        "numeric": list(dict.fromkeys(volume_features + coordinate_features + shape_features + intensity_features)),
        "categorical": categorical_base,
    },
    "ct_patient_aware_full": {
        "numeric": list(dict.fromkeys(volume_features + coordinate_features + patient_features + shape_features + intensity_features)),
        "categorical": categorical_base,
    },
}

summary.append("Feature set sizes:")
for name, spec in feature_sets.items():
    summary.append(f"  {name}: numeric={len(spec['numeric'])}, categorical={len(spec['categorical'])}")
summary.append("")

# -----------------------------
# Models
# -----------------------------
models = {
    "logistic_l2_balanced": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=2026,
    ),
    "extra_trees_balanced": ExtraTreesClassifier(
        n_estimators=800,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=2026,
        n_jobs=N_JOBS,
    ),
    "random_forest_balanced": RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=2026,
        n_jobs=N_JOBS,
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.03,
        l2_regularization=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        class_weight="balanced",
        early_stopping=True,
        random_state=2026,
    ),
}

def make_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

def metrics_at_threshold(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(thr),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "sensitivity_recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

def auc_metrics(y_true, prob):
    out = {}
    try:
        out["auroc"] = roc_auc_score(y_true, prob)
    except Exception:
        out["auroc"] = np.nan
    try:
        out["auprc"] = average_precision_score(y_true, prob)
    except Exception:
        out["auprc"] = np.nan
    return out

def choose_threshold_on_training(y_true, prob):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thr = 0.5
    best_ba = -1.0

    for thr in thresholds:
        ba = balanced_accuracy_score(y_true, (prob >= thr).astype(int))
        if ba > best_ba:
            best_ba = ba
            best_thr = thr

    return float(best_thr), float(best_ba)

all_results = []
all_oof = []

for fs_name, fs in feature_sets.items():
    numeric_features = fs["numeric"]
    categorical_features = fs["categorical"]

    X = df[numeric_features + categorical_features].copy()
    y = df["y"].values

    summary.append("-" * 100)
    summary.append(f"FEATURE SET: {fs_name}")
    summary.append(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    summary.append(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    summary.append("")

    for model_name, model in models.items():
        print(f"Training {fs_name} | {model_name}", flush=True)

        oof_prob = np.zeros(len(df), dtype=float)
        oof_pred_default = np.zeros(len(df), dtype=int)
        oof_pred_tuned = np.zeros(len(df), dtype=int)
        fold_thresholds = []

        for fold in folds:
            train_idx = df.index[df[fold_col] != fold].to_numpy()
            test_idx = df.index[df[fold_col] == fold].to_numpy()

            X_train = X.loc[train_idx]
            y_train = y[train_idx]
            X_test = X.loc[test_idx]
            y_test = y[test_idx]

            pipe = Pipeline(steps=[
                ("preprocess", make_preprocessor(numeric_features, categorical_features)),
                ("classifier", clone(model)),
            ])

            pipe.fit(X_train, y_train)

            train_prob = pipe.predict_proba(X_train)[:, 1]
            test_prob = pipe.predict_proba(X_test)[:, 1]

            best_thr, train_ba = choose_threshold_on_training(y_train, train_prob)
            fold_thresholds.append(best_thr)

            oof_prob[test_idx] = test_prob
            oof_pred_default[test_idx] = (test_prob >= 0.5).astype(int)
            oof_pred_tuned[test_idx] = (test_prob >= best_thr).astype(int)

            for mode, pred, thr in [
                ("default_0.5", oof_pred_default[test_idx], 0.5),
                ("train_tuned_threshold", oof_pred_tuned[test_idx], best_thr),
            ]:
                m = metrics_at_threshold(y_test, test_prob, thr)
                m.update(auc_metrics(y_test, test_prob))
                m.update({
                    "feature_set": fs_name,
                    "model": model_name,
                    "fold": int(fold),
                    "mode": mode,
                    "n": int(len(y_test)),
                    "positives": int(np.sum(y_test == 1)),
                    "negatives": int(np.sum(y_test == 0)),
                    "train_selected_threshold": float(best_thr),
                    "train_threshold_balanced_accuracy": float(train_ba),
                })
                all_results.append(m)

        # Overall OOF
        for mode, pred, thr in [
            ("default_0.5", oof_pred_default, 0.5),
            ("train_tuned_threshold", oof_pred_tuned, float(np.mean(fold_thresholds))),
        ]:
            overall = metrics_at_threshold(y, oof_prob, 0.5)
            if mode == "train_tuned_threshold":
                # Use already assembled tuned predictions for threshold-dependent metrics.
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                overall = {
                    "threshold": float(np.mean(fold_thresholds)),
                    "accuracy": accuracy_score(y, pred),
                    "balanced_accuracy": balanced_accuracy_score(y, pred),
                    "f1": f1_score(y, pred, zero_division=0),
                    "precision": precision_score(y, pred, zero_division=0),
                    "sensitivity_recall": recall_score(y, pred, zero_division=0),
                    "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }

            overall.update(auc_metrics(y, oof_prob))
            overall.update({
                "feature_set": fs_name,
                "model": model_name,
                "fold": "OOF_ALL",
                "mode": mode,
                "n": int(len(y)),
                "positives": int(np.sum(y == 1)),
                "negatives": int(np.sum(y == 0)),
                "train_selected_threshold": float(np.mean(fold_thresholds)),
                "train_threshold_balanced_accuracy": np.nan,
            })
            all_results.append(overall)

            summary.append(
                f"{model_name} | {mode}: "
                f"AUROC={overall['auroc']:.4f} | "
                f"AUPRC={overall['auprc']:.4f} | "
                f"BalancedAcc={overall['balanced_accuracy']:.4f} | "
                f"F1={overall['f1']:.4f} | "
                f"Sens={overall['sensitivity_recall']:.4f} | "
                f"Spec={overall['specificity']:.4f}"
            )

        oof_df = df[[
            "patient_id", "lesion_id", "img_id_bl", "lesion_type", "topology_class",
            "fate_binary", "fold_binary_group5", "volume_bl", "target_lesion"
        ]].copy()
        oof_df["feature_set"] = fs_name
        oof_df["model"] = model_name
        oof_df["y_true"] = y
        oof_df["y_prob_disappearing"] = oof_prob
        oof_df["y_pred_default_0_5"] = oof_pred_default
        oof_df["y_pred_train_tuned"] = oof_pred_tuned
        all_oof.append(oof_df)

        summary.append("")

results = pd.DataFrame(all_results)
results_path = TABLES / "ct_handcrafted_binary_results.csv"
results.to_csv(results_path, index=False)

oof = pd.concat(all_oof, ignore_index=True)
oof_path = TABLES / "ct_handcrafted_binary_oof_predictions.csv"
oof.to_csv(oof_path, index=False)

ranking = results[
    (results["fold"].astype(str) == "OOF_ALL") &
    (results["mode"] == "train_tuned_threshold")
].copy()

ranking = ranking.sort_values(
    by=["auroc", "balanced_accuracy", "auprc"],
    ascending=False
)

ranking_path = TABLES / "ct_handcrafted_binary_oof_ranking.csv"
ranking.to_csv(ranking_path, index=False)

summary.append("=" * 100)
summary.append("OOF ranking: train-tuned threshold")
summary.append("=" * 100)

cols = [
    "feature_set", "model", "n", "positives", "negatives",
    "auroc", "auprc", "balanced_accuracy", "accuracy", "f1",
    "precision", "sensitivity_recall", "specificity", "threshold",
    "tn", "fp", "fn", "tp"
]
summary.append(ranking[cols].to_string(index=False))
summary.append("")
summary.append("Saved files:")
summary.append(str(results_path))
summary.append(str(ranking_path))
summary.append(str(oof_path))
summary.append("=" * 100)
summary.append("CT HANDCRAFTED MODELING COMPLETE")
summary.append("=" * 100)

summary_path = TABLES / "07_ct_handcrafted_modeling_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary), flush=True)
