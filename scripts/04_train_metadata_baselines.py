from pathlib import Path
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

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
TABLES = BASE / "results" / "tables"
MODELS = BASE / "results" / "models"
MODELS.mkdir(parents=True, exist_ok=True)

cohort_path = TABLES / "modeling_cohort_baseline_lesions_with_folds.csv"
df = pd.read_csv(cohort_path)

# Binary endpoint: positive class = DISAPPEARING.
df["y"] = (df["fate_binary"] == "DISAPPEARING").astype(int)

summary = []
summary.append("=" * 90)
summary.append("Metadata-only baseline models")
summary.append("=" * 90)
summary.append(f"Input cohort: {cohort_path}")
summary.append(f"Rows: {len(df)}")
summary.append(f"Patients: {df['patient_id'].nunique()}")
summary.append("")
summary.append("Endpoint:")
summary.append("  y=1: DISAPPEARING")
summary.append("  y=0: PERSISTENT_OR_MERGING")
summary.append(df["fate_binary"].value_counts().to_string())
summary.append("")

fold_col = "fold_binary_group5"
folds = sorted(df[fold_col].unique())

def safe_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    out = {
        "n": len(y_true),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "sensitivity_recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else np.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    try:
        out["auroc"] = roc_auc_score(y_true, y_prob)
    except Exception:
        out["auroc"] = np.nan

    try:
        out["auprc"] = average_precision_score(y_true, y_prob)
    except Exception:
        out["auprc"] = np.nan

    return out

def make_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )

feature_sets = {
    "volume_only": {
        "numeric": ["log_volume_bl"],
        "categorical": [],
    },
    "lesion_metadata": {
        "numeric": [
            "log_volume_bl",
            "cog_bl_x",
            "cog_bl_y",
            "cog_bl_z",
        ],
        "categorical": [
            "lesion_type",
            "target_lesion",
        ],
    },
    "patient_aware_metadata": {
        "numeric": [
            "log_volume_bl",
            "cog_bl_x",
            "cog_bl_y",
            "cog_bl_z",
            "patient_n_baseline_lesions",
            "patient_total_baseline_volume",
            "patient_median_baseline_volume",
            "patient_max_baseline_volume",
            "lesion_volume_fraction_of_patient",
            "lesion_volume_rank_within_patient",
        ],
        "categorical": [
            "lesion_type",
            "target_lesion",
        ],
    },
}

models = {
    "dummy_majority": DummyClassifier(strategy="most_frequent"),
    "dummy_stratified": DummyClassifier(strategy="stratified", random_state=2026),
    "logistic_balanced": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=2026,
    ),
    "random_forest_balanced": RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=2026,
        n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')),
    ),
}

all_results = []
all_oof = []

for feature_set_name, feats in feature_sets.items():
    numeric_features = [c for c in feats["numeric"] if c in df.columns]
    categorical_features = [c for c in feats["categorical"] if c in df.columns]

    X_all = df[numeric_features + categorical_features].copy()
    y_all = df["y"].values

    summary.append("-" * 90)
    summary.append(f"Feature set: {feature_set_name}")
    summary.append(f"Numeric: {numeric_features}")
    summary.append(f"Categorical: {categorical_features}")
    summary.append("")

    for model_name, clf in models.items():
        # Avoid using rich feature sets for dummy, but keep output comparable.
        preprocessor = make_preprocessor(numeric_features, categorical_features)

        pipe = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("classifier", clf),
        ])

        oof_prob = np.zeros(len(df), dtype=float)
        oof_pred = np.zeros(len(df), dtype=int)

        fold_rows = []

        for fold in folds:
            train_idx = df.index[df[fold_col] != fold].to_numpy()
            test_idx = df.index[df[fold_col] == fold].to_numpy()

            X_train = X_all.iloc[train_idx]
            y_train = y_all[train_idx]
            X_test = X_all.iloc[test_idx]
            y_test = y_all[test_idx]

            pipe.fit(X_train, y_train)

            if hasattr(pipe.named_steps["classifier"], "predict_proba"):
                prob = pipe.predict_proba(X_test)[:, 1]
            else:
                prob = pipe.decision_function(X_test)
                prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)

            pred = (prob >= 0.5).astype(int)

            oof_prob[test_idx] = prob
            oof_pred[test_idx] = pred

            m = safe_metrics(y_test, pred, prob)
            m.update({
                "feature_set": feature_set_name,
                "model": model_name,
                "fold": int(fold),
            })
            fold_rows.append(m)
            all_results.append(m)

        # Overall OOF metrics.
        overall = safe_metrics(y_all, oof_pred, oof_prob)
        overall.update({
            "feature_set": feature_set_name,
            "model": model_name,
            "fold": "OOF_ALL",
        })
        all_results.append(overall)

        oof_df = df[[
            "patient_id",
            "lesion_id",
            "lesion_type",
            "topology_class",
            "fate_binary",
            "fold_binary_group5",
            "volume_bl",
            "target_lesion",
        ]].copy()
        oof_df["feature_set"] = feature_set_name
        oof_df["model"] = model_name
        oof_df["y_true"] = y_all
        oof_df["y_prob_disappearing"] = oof_prob
        oof_df["y_pred"] = oof_pred
        all_oof.append(oof_df)

        summary.append(f"Model: {model_name}")
        summary.append(
            f"  OOF AUROC={overall['auroc']:.4f} | "
            f"AUPRC={overall['auprc']:.4f} | "
            f"Balanced Acc={overall['balanced_accuracy']:.4f} | "
            f"F1={overall['f1']:.4f} | "
            f"Sensitivity={overall['sensitivity_recall']:.4f} | "
            f"Specificity={overall['specificity']:.4f}"
        )
        summary.append("")

results_df = pd.DataFrame(all_results)
results_path = TABLES / "metadata_baseline_binary_results.csv"
results_df.to_csv(results_path, index=False)

oof_all = pd.concat(all_oof, ignore_index=True)
oof_path = TABLES / "metadata_baseline_binary_oof_predictions.csv"
oof_all.to_csv(oof_path, index=False)

# Compact OOF-only table.
oof_summary = results_df[results_df["fold"].astype(str) == "OOF_ALL"].copy()
oof_summary = oof_summary.sort_values(
    by=["auroc", "balanced_accuracy", "auprc"],
    ascending=False,
)
oof_summary_path = TABLES / "metadata_baseline_binary_oof_summary.csv"
oof_summary.to_csv(oof_summary_path, index=False)

summary.append("=" * 90)
summary.append("OOF model ranking")
summary.append("=" * 90)
cols = [
    "feature_set", "model", "n", "positives", "negatives",
    "auroc", "auprc", "balanced_accuracy", "accuracy", "f1",
    "precision", "sensitivity_recall", "specificity", "tn", "fp", "fn", "tp"
]
summary.append(oof_summary[cols].to_string(index=False))
summary.append("")
summary.append("Saved files:")
summary.append(str(results_path))
summary.append(str(oof_summary_path))
summary.append(str(oof_path))
summary.append("=" * 90)
summary.append("METADATA BASELINE COMPLETE")
summary.append("=" * 90)

summary_path = TABLES / "04_metadata_baseline_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
