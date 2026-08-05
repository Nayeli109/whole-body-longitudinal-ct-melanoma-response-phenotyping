from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
OUT = BASE / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

def metrics(y, p, threshold=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "auroc": roc_auc_score(y, p),
        "auroc_inverted": roc_auc_score(y, 1 - p),
        "auprc": average_precision_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def patient_bootstrap_auc(y, p, patients, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    patients = np.asarray(patients).astype(str)
    unique_patients = np.unique(patients)

    aucs = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate([np.where(patients == pid)[0] for pid in sampled])
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))

    aucs = np.asarray(aucs)
    return {
        "cluster_boot_auc_mean": float(np.mean(aucs)),
        "cluster_boot_auc_ci_low": float(np.percentile(aucs, 2.5)),
        "cluster_boot_auc_ci_high": float(np.percentile(aucs, 97.5)),
        "cluster_boot_n_valid": int(len(aucs)),
    }

records = []

# 1) Previous general best: fusion from script 12.
p12 = OUT / "12_clean_endpoint_tabular_cnn_fusion_oof_predictions.csv"
if p12.exists():
    df = pd.read_csv(p12)
    df = df[
        (df["feature_set"] == "ct_intensity_metadata") &
        (df["model"] == "logistic_balanced")
    ].copy()
    y = df["y"].astype(int).values
    p = df["fused_prob"].astype(float).values
    rec = {"model": "prev_general_best_ct_intensity_metadata_logistic_plus_small3dcnn"}
    rec.update(metrics(y, p))
    rec.update(patient_bootstrap_auc(y, p, df["patient_id"].values))
    records.append(rec)

# 2) Recreate previous liver best: volume-only logistic, OOF by existing patient folds.
features = pd.read_csv(BASE / "results" / "features" / "baseline_ct_lesion_handcrafted_features.csv")
patch = pd.read_csv(BASE / "results" / "patches" / "dis_vs_unchanged_64x64x32" / "patch_index_dis_vs_unchanged.csv")

dfl = features[
    (features["feature_status"] == "ok") &
    (features["lesion_type"] == "Liver") &
    (features["topology_class"].isin(["DISAPPEARING", "UNCHANGED"]))
].copy()

dfl["y"] = (dfl["topology_class"] == "DISAPPEARING").astype(int)
dfl = dfl.merge(
    patch[["patient_id", "lesion_id", "fold_dis_vs_unchanged"]],
    on=["patient_id", "lesion_id"],
    how="inner"
)
dfl["log_volume_bl"] = pd.to_numeric(dfl["log_volume_bl"], errors="coerce")

prob = np.zeros(len(dfl), dtype=float)
for fold in sorted(dfl["fold_dis_vs_unchanged"].unique()):
    tr = dfl["fold_dis_vs_unchanged"] != fold
    te = dfl["fold_dis_vs_unchanged"] == fold

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs", random_state=2026))
    ])

    pipe.fit(dfl.loc[tr, ["log_volume_bl"]], dfl.loc[tr, "y"])
    prob[te.values] = pipe.predict_proba(dfl.loc[te, ["log_volume_bl"]])[:, 1]

dfl["prob_volume_logistic"] = prob
dfl[["patient_id", "lesion_id", "lesion_type", "topology_class", "y", "fold_dis_vs_unchanged", "prob_volume_logistic"]].to_csv(
    OUT / "16_liver_volume_logistic_oof_predictions.csv",
    index=False
)

rec = {"model": "prev_liver_best_recomputed_volume_logistic"}
rec.update(metrics(dfl["y"].values, prob))
rec.update(patient_bootstrap_auc(dfl["y"].values, prob, dfl["patient_id"].values))
records.append(rec)

# 3) New hybrid all.
p_hall = BASE / "results" / "deep_learning" / "hybrid_3dresnet_attention_all" / "hybrid3dresnet_attention_all_oof_predictions.csv"
if p_hall.exists():
    df = pd.read_csv(p_hall)
    y = df["y_true"].astype(int).values
    p = df["y_prob_disappearing"].astype(float).values
    rec = {"model": "new_hybrid_all_3dresnet_attention"}
    rec.update(metrics(y, p))
    rec.update(patient_bootstrap_auc(y, p, df["patient_id"].values))
    records.append(rec)

# 4) New hybrid liver.
p_hliv = BASE / "results" / "deep_learning" / "hybrid_3dresnet_attention_liver" / "hybrid3dresnet_attention_liver_oof_predictions.csv"
if p_hliv.exists():
    df = pd.read_csv(p_hliv)
    y = df["y_true"].astype(int).values
    p = df["y_prob_disappearing"].astype(float).values
    rec = {"model": "new_hybrid_liver_3dresnet_attention"}
    rec.update(metrics(y, p))
    rec.update(patient_bootstrap_auc(y, p, df["patient_id"].values))
    records.append(rec)

res = pd.DataFrame(records)
res = res.sort_values("auroc", ascending=False)

out_csv = OUT / "16_sanitycheck_cluster_bootstrap_summary.csv"
out_txt = OUT / "16_sanitycheck_cluster_bootstrap_summary.txt"

res.to_csv(out_csv, index=False)

with open(out_txt, "w") as f:
    f.write("=" * 100 + "\n")
    f.write("Sanity check + patient-cluster bootstrap for headline models\n")
    f.write("=" * 100 + "\n\n")
    f.write(res.to_string(index=False))
    f.write("\n\nInterpretation rule:\n")
    f.write("- If auroc_inverted is much higher than auroc, inspect label/probability direction.\n")
    f.write("- If cluster-bootstrap CIs are wide, avoid strong claims from small subgroups.\n")
    f.write("\n")
    f.write("=" * 100 + "\n")

print(open(out_txt).read())
print(f"Saved: {out_csv}")
print(f"Saved: {out_txt}")
