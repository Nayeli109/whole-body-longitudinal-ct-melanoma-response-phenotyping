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
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
FEATURES = BASE / "results" / "features"
TABLES = BASE / "results" / "tables"

df0 = pd.read_csv(FEATURES / "baseline_ct_lesion_handcrafted_features.csv")
df0 = df0[df0["feature_status"] == "ok"].copy()

for c in df0.columns:
    if c.startswith(("hu_", "bbox_", "pca_", "shape_", "mask_")) or c in [
        "log_volume_bl", "cog_bl_x", "cog_bl_y", "cog_bl_z",
        "patient_n_baseline_lesions", "patient_total_baseline_volume",
        "patient_median_baseline_volume", "patient_max_baseline_volume",
        "lesion_volume_fraction_of_patient", "lesion_volume_rank_within_patient"
    ]:
        df0[c] = pd.to_numeric(df0[c], errors="coerce")

volume = ["log_volume_bl"]

metadata_num = [
    "log_volume_bl", "cog_bl_x", "cog_bl_y", "cog_bl_z",
    "patient_n_baseline_lesions", "patient_total_baseline_volume",
    "patient_median_baseline_volume", "patient_max_baseline_volume",
    "lesion_volume_fraction_of_patient", "lesion_volume_rank_within_patient"
]
metadata_num = [c for c in metadata_num if c in df0.columns]

metadata_cat = [c for c in ["lesion_type", "target_lesion"] if c in df0.columns]

intensity = [c for c in df0.columns if c.startswith("hu_")]
shape = [
    c for c in df0.columns
    if c.startswith(("bbox_", "pca_", "shape_", "mask_"))
]

feature_sets = {
    "volume_only": {
        "num": volume,
        "cat": [],
    },
    "metadata_patient": {
        "num": metadata_num,
        "cat": metadata_cat,
    },
    "ct_intensity_plus_metadata": {
        "num": list(dict.fromkeys(metadata_num + intensity)),
        "cat": metadata_cat,
    },
    "ct_shape_intensity_full": {
        "num": list(dict.fromkeys(metadata_num + shape + intensity)),
        "cat": metadata_cat,
    },
}

models = {
    "logistic_balanced": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=2026,
    ),
    "extra_trees": ExtraTreesClassifier(
        n_estimators=600,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=2026,
        n_jobs=8,
    ),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=0.05,
        class_weight="balanced",
        early_stopping=True,
        random_state=2026,
    ),
}

def make_pipe(num_cols, cat_cols, model):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ], remainder="drop", sparse_threshold=0.0)

    return Pipeline([
        ("prep", prep),
        ("clf", clone(model)),
    ])

def eval_dataset(name, dfx):
    rows = []

    dfx = dfx.copy()
    dfx["y"] = (dfx["topology_class"] == "DISAPPEARING").astype(int)

    n = len(dfx)
    n_pat = dfx["patient_id"].nunique()
    pos = int(dfx["y"].sum())
    neg = int(n - pos)

    if n < 150 or n_pat < 30 or pos < 40 or neg < 40:
        return [{
            "screen": name,
            "feature_set": "SKIPPED",
            "model": "SKIPPED",
            "n": n,
            "patients": n_pat,
            "positives": pos,
            "negatives": neg,
            "auroc": np.nan,
            "auprc": np.nan,
            "balanced_accuracy": np.nan,
            "f1": np.nan,
            "note": "too_small_or_unbalanced"
        }]

    y = dfx["y"].values
    groups = dfx["patient_id"].values

    try:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
        splits = list(splitter.split(dfx, y, groups))
        split_name = "StratifiedGroupKFold"
    except Exception:
        splitter = GroupKFold(n_splits=5)
        splits = list(splitter.split(dfx, y, groups))
        split_name = "GroupKFold"

    for fs_name, fs in feature_sets.items():
        num_cols = [c for c in fs["num"] if c in dfx.columns]
        cat_cols = [c for c in fs["cat"] if c in dfx.columns]

        X = dfx[num_cols + cat_cols].copy()

        for model_name, model in models.items():
            prob = np.zeros(n)
            pred = np.zeros(n, dtype=int)

            for tr, te in splits:
                pipe = make_pipe(num_cols, cat_cols, model)
                pipe.fit(X.iloc[tr], y[tr])
                p = pipe.predict_proba(X.iloc[te])[:, 1]
                prob[te] = p
                pred[te] = (p >= 0.5).astype(int)

            try:
                auroc = roc_auc_score(y, prob)
            except Exception:
                auroc = np.nan

            try:
                auprc = average_precision_score(y, prob)
            except Exception:
                auprc = np.nan

            rows.append({
                "screen": name,
                "feature_set": fs_name,
                "model": model_name,
                "n": n,
                "patients": n_pat,
                "positives": pos,
                "negatives": neg,
                "auroc": auroc,
                "auprc": auprc,
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "f1": f1_score(y, pred, zero_division=0),
                "note": split_name,
            })

    return rows

screens = {}

# Current endpoint: disappearing vs persistent/merging.
screens["all_DISAPPEARING_vs_PERSISTENT_OR_MERGING"] = df0[
    df0["topology_class"].isin(["DISAPPEARING", "UNCHANGED", "MERGING"])
].copy()

# Cleaner endpoint: exclude merging.
screens["all_DISAPPEARING_vs_UNCHANGED_only"] = df0[
    df0["topology_class"].isin(["DISAPPEARING", "UNCHANGED"])
].copy()

# Target lesions only.
screens["target_lesions_DISAPPEARING_vs_UNCHANGED"] = df0[
    (df0["target_lesion"] == True) &
    (df0["topology_class"].isin(["DISAPPEARING", "UNCHANGED"]))
].copy()

# Non-target lesions.
screens["non_target_DISAPPEARING_vs_UNCHANGED"] = df0[
    (df0["target_lesion"] == False) &
    (df0["topology_class"].isin(["DISAPPEARING", "UNCHANGED"]))
].copy()

# Organ-specific screens.
for organ in ["Lung", "Liver", "Lymph node", "Soft tissue / Skin", "Spleen", "Skeleton"]:
    key = organ.replace(" ", "_").replace("/", "").lower()
    screens[f"{key}_DISAPPEARING_vs_UNCHANGED"] = df0[
        (df0["lesion_type"] == organ) &
        (df0["topology_class"].isin(["DISAPPEARING", "UNCHANGED"]))
    ].copy()

all_rows = []
for name, dfx in screens.items():
    print(f"Running screen: {name} | n={len(dfx)} | patients={dfx['patient_id'].nunique()}", flush=True)
    all_rows.extend(eval_dataset(name, dfx))

res = pd.DataFrame(all_rows)
res_path = TABLES / "08_endpoint_subgroup_screening_results.csv"
res.to_csv(res_path, index=False)

rank = res.dropna(subset=["auroc"]).sort_values(
    by=["auroc", "balanced_accuracy", "auprc"],
    ascending=False
)
rank_path = TABLES / "08_endpoint_subgroup_screening_ranking.csv"
rank.to_csv(rank_path, index=False)

summary = []
summary.append("=" * 100)
summary.append("Endpoint/subgroup screening")
summary.append("=" * 100)
summary.append("Top models by AUROC:")
summary.append(rank.head(40).to_string(index=False))
summary.append("")
summary.append("Skipped / small screens:")
skipped = res[res["feature_set"] == "SKIPPED"]
summary.append(skipped.to_string(index=False) if len(skipped) else "None")
summary.append("")
summary.append(f"Saved: {res_path}")
summary.append(f"Saved: {rank_path}")

summary_path = TABLES / "08_endpoint_subgroup_screening_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
