from pathlib import Path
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
FEATURES = BASE / "results" / "features" / "baseline_ct_lesion_handcrafted_features.csv"
PATCH_INDEX = BASE / "results" / "patches" / "dis_vs_unchanged_64x64x32" / "patch_index_dis_vs_unchanged.csv"
CNN_OOF = BASE / "results" / "deep_learning" / "small3dcnn_dis_vs_unchanged_oof_predictions.csv"
OUT = BASE / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FEATURES)
patch = pd.read_csv(PATCH_INDEX)
cnn = pd.read_csv(CNN_OOF)

df = df[df["feature_status"] == "ok"].copy()
df = df[df["topology_class"].isin(["DISAPPEARING", "UNCHANGED"])].copy()
df["y"] = (df["topology_class"] == "DISAPPEARING").astype(int)

# Bring fold from patch index.
fold_cols = patch[["patient_id", "lesion_id", "fold_dis_vs_unchanged"]].copy()
df = df.merge(fold_cols, on=["patient_id", "lesion_id"], how="left")

# Bring CNN OOF probability.
cnn_cols = cnn[["patient_id", "lesion_id", "y_prob_disappearing"]].copy()
cnn_cols = cnn_cols.rename(columns={"y_prob_disappearing": "cnn_prob"})
df = df.merge(cnn_cols, on=["patient_id", "lesion_id"], how="left")

df = df.dropna(subset=["fold_dis_vs_unchanged", "cnn_prob"]).copy()
df["fold_dis_vs_unchanged"] = df["fold_dis_vs_unchanged"].astype(int)

for c in df.columns:
    if c.startswith(("hu_", "bbox_", "pca_", "shape_", "mask_")) or c in [
        "log_volume_bl", "cog_bl_x", "cog_bl_y", "cog_bl_z",
        "patient_n_baseline_lesions", "patient_total_baseline_volume",
        "patient_median_baseline_volume", "patient_max_baseline_volume",
        "lesion_volume_fraction_of_patient", "lesion_volume_rank_within_patient"
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

def get_metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auroc": roc_auc_score(y, prob),
        "auprc": average_precision_score(y, prob),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def make_pipe(num_cols, cat_cols, model):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ], remainder="drop", sparse_threshold=0.0)
    return Pipeline([("prep", prep), ("clf", clone(model))])

volume = ["log_volume_bl"]

metadata_num = [
    "log_volume_bl", "cog_bl_x", "cog_bl_y", "cog_bl_z",
    "patient_n_baseline_lesions", "patient_total_baseline_volume",
    "patient_median_baseline_volume", "patient_max_baseline_volume",
    "lesion_volume_fraction_of_patient", "lesion_volume_rank_within_patient"
]
metadata_num = [c for c in metadata_num if c in df.columns]
metadata_cat = [c for c in ["lesion_type", "target_lesion"] if c in df.columns]

intensity = [c for c in df.columns if c.startswith("hu_")]
shape = [c for c in df.columns if c.startswith(("bbox_", "pca_", "shape_", "mask_"))]

feature_sets = {
    "volume_only": {"num": volume, "cat": []},
    "metadata_patient": {"num": metadata_num, "cat": metadata_cat},
    "ct_intensity_metadata": {"num": list(dict.fromkeys(metadata_num + intensity)), "cat": metadata_cat},
    "ct_shape_intensity_full": {"num": list(dict.fromkeys(metadata_num + shape + intensity)), "cat": metadata_cat},
}

models = {
    "logistic_balanced": LogisticRegression(
        max_iter=3000, class_weight="balanced", solver="lbfgs", random_state=2026
    ),
    "extra_trees": ExtraTreesClassifier(
        n_estimators=800, max_features="sqrt", min_samples_leaf=2,
        class_weight="balanced", random_state=2026, n_jobs=8
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=0.05, class_weight="balanced", early_stopping=True,
        random_state=2026
    ),
}

folds = sorted(df["fold_dis_vs_unchanged"].unique())
y = df["y"].values

records = []
oof_tables = []

# CNN standalone.
m = get_metrics(y, df["cnn_prob"].values)
m.update({"source": "cnn_only", "feature_set": "patch_ct_mask", "model": "small3dcnn", "weight_cnn": 1.0})
records.append(m)

for fs_name, fs in feature_sets.items():
    num_cols = [c for c in fs["num"] if c in df.columns]
    cat_cols = [c for c in fs["cat"] if c in df.columns]
    X = df[num_cols + cat_cols].copy()

    for model_name, model in models.items():
        print(f"Training tabular OOF: {fs_name} | {model_name}", flush=True)

        prob = np.zeros(len(df), dtype=float)

        for fold in folds:
            train_idx = df.index[df["fold_dis_vs_unchanged"] != fold].to_numpy()
            test_idx = df.index[df["fold_dis_vs_unchanged"] == fold].to_numpy()

            pipe = make_pipe(num_cols, cat_cols, model)
            pipe.fit(X.loc[train_idx], y[train_idx])
            prob[test_idx] = pipe.predict_proba(X.loc[test_idx])[:, 1]

        # Tabular standalone.
        m = get_metrics(y, prob)
        m.update({"source": "tabular_only", "feature_set": fs_name, "model": model_name, "weight_cnn": 0.0})
        records.append(m)

        # Honest fold-wise weight tuning using training folds only.
        fused = np.zeros(len(df), dtype=float)
        weights = []

        for fold in folds:
            train_mask = df["fold_dis_vs_unchanged"] != fold
            test_mask = df["fold_dis_vs_unchanged"] == fold

            y_train = y[train_mask.values]
            p_tab_train = prob[train_mask.values]
            p_cnn_train = df.loc[train_mask, "cnn_prob"].values

            best_w = 0.0
            best_auc = -1.0

            for w in np.linspace(0, 1, 101):
                p_train = w * p_cnn_train + (1 - w) * p_tab_train
                auc = roc_auc_score(y_train, p_train)
                if auc > best_auc:
                    best_auc = auc
                    best_w = float(w)

            weights.append(best_w)
            fused[test_mask.values] = best_w * df.loc[test_mask, "cnn_prob"].values + (1 - best_w) * prob[test_mask.values]

        m = get_metrics(y, fused)
        m.update({
            "source": "late_fusion_train_weighted",
            "feature_set": fs_name,
            "model": model_name + "_plus_small3dcnn",
            "weight_cnn": float(np.mean(weights)),
        })
        records.append(m)

        oof = df[[
            "patient_id", "lesion_id", "lesion_type", "topology_class",
            "y", "fold_dis_vs_unchanged"
        ]].copy()
        oof["feature_set"] = fs_name
        oof["model"] = model_name
        oof["tabular_prob"] = prob
        oof["cnn_prob"] = df["cnn_prob"].values
        oof["fused_prob"] = fused
        oof_tables.append(oof)

res = pd.DataFrame(records)
res = res.sort_values(["auroc", "balanced_accuracy", "auprc"], ascending=False)
res_path = OUT / "12_clean_endpoint_tabular_cnn_fusion_results.csv"
res.to_csv(res_path, index=False)

oof_all = pd.concat(oof_tables, ignore_index=True)
oof_path = OUT / "12_clean_endpoint_tabular_cnn_fusion_oof_predictions.csv"
oof_all.to_csv(oof_path, index=False)

summary = []
summary.append("=" * 100)
summary.append("Clean endpoint tabular + CNN late fusion")
summary.append("=" * 100)
summary.append(f"Endpoint: DISAPPEARING vs UNCHANGED")
summary.append(f"Rows: {len(df)}")
summary.append(f"Patients: {df['patient_id'].nunique()}")
summary.append("")
summary.append("Top results:")
summary.append(res.head(30).to_string(index=False))
summary.append("")
summary.append(f"Saved: {res_path}")
summary.append(f"Saved: {oof_path}")
summary.append("=" * 100)

summary_path = OUT / "12_clean_endpoint_tabular_cnn_fusion_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
