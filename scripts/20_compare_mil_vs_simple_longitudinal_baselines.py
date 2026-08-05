from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
LONG = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"
OUT = BASE / "results" / "longitudinal_mil"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(LONG)

for c in ["volume_bl_state", "volume_fu_state", "delta_log_volume", "relative_volume_change"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["topology_class"] = df["topology_class"].astype(str).str.upper()
df["lesion_type"] = df["lesion_type"].astype(str)

def safe_auc(y, p):
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)

def metrics(y, p, threshold=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = recall_score(y, pred, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "auroc": safe_auc(y, p),
        "auprc": average_precision_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "sensitivity": sens,
        "specificity": spec,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def bootstrap_patient_auc(y, p, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    aucs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.choice(np.arange(n), size=n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    aucs = np.asarray(aucs)
    return {
        "auc_boot_mean": float(np.mean(aucs)),
        "auc_ci_low": float(np.percentile(aucs, 2.5)),
        "auc_ci_high": float(np.percentile(aucs, 97.5)),
        "n_boot": int(len(aucs)),
    }

# -----------------------------
# Build patient-level table
# -----------------------------
rows = []

for pid, g in df.groupby("patient_id"):
    topo = g["topology_class"].value_counts().to_dict()

    n_dis = topo.get("DISAPPEARING", 0)
    n_unch = topo.get("UNCHANGED", 0)
    n_merge = topo.get("MERGING", 0)
    n_new = topo.get("NEWLYAPPEARING", 0)
    n_total = len(g)

    matched = g[g["topology_class"].isin(["UNCHANGED", "DISAPPEARING"])].copy()
    matched_bl = matched["volume_bl_state"].sum()
    matched_fu = matched["volume_fu_state"].sum()
    matched_rel_change = (matched_fu - matched_bl) / matched_bl if matched_bl > 0 else np.nan

    delta = g["delta_log_volume"].replace([np.inf, -np.inf], np.nan)
    rel = g["relative_volume_change"].replace([np.inf, -np.inf], np.nan)

    # Endpoints used in MIL script.
    y_mixed = int((n_dis > 0) and ((n_unch + n_merge + n_new) > 0))
    y_incident = int((n_new > 0) or (np.isfinite(matched_rel_change) and matched_rel_change >= 0.20))

    # Simple deterministic longitudinal rules.
    rule_mixed = int((n_dis > 0) and ((n_unch + n_merge + n_new) > 0))
    rule_incident = int((n_new > 0) or (np.isfinite(matched_rel_change) and matched_rel_change >= 0.20))

    rows.append({
        "patient_id": pid,
        "y_mixed_response": y_mixed,
        "y_incident_or_progression": y_incident,

        "rule_mixed_response": rule_mixed,
        "rule_incident_or_progression": rule_incident,

        "n_lesions": n_total,
        "n_organs": g["lesion_type"].nunique(),

        "n_disappearing": n_dis,
        "n_unchanged": n_unch,
        "n_merging": n_merge,
        "n_newlyappearing": n_new,

        "frac_disappearing": n_dis / n_total if n_total else 0,
        "frac_unchanged": n_unch / n_total if n_total else 0,
        "frac_merging": n_merge / n_total if n_total else 0,
        "frac_newlyappearing": n_new / n_total if n_total else 0,

        "matched_total_volume_bl": matched_bl,
        "matched_total_volume_fu": matched_fu,
        "matched_relative_burden_change": matched_rel_change,

        "total_volume_bl_all_rows": g["volume_bl_state"].sum(),
        "total_volume_fu_all_rows": g["volume_fu_state"].sum(),

        "mean_delta_log_volume": delta.mean(),
        "median_delta_log_volume": delta.median(),
        "std_delta_log_volume": delta.std(),
        "min_delta_log_volume": delta.min(),
        "max_delta_log_volume": delta.max(),

        "mean_relative_volume_change": rel.mean(),
        "median_relative_volume_change": rel.median(),
        "std_relative_volume_change": rel.std(),
        "min_relative_volume_change": rel.min(),
        "max_relative_volume_change": rel.max(),

        "frac_fu_zero": float((g["volume_fu_state"] == 0).mean()),
        "frac_bl_zero": float((g["volume_bl_state"] == 0).mean()),
    })

pt = pd.DataFrame(rows)
pt.to_csv(OUT / "20_patient_level_longitudinal_features_for_baselines.csv", index=False)

feature_sets = {
    "burden_only_no_topology_counts": [
        "n_lesions", "n_organs",
        "matched_total_volume_bl", "matched_total_volume_fu",
        "matched_relative_burden_change",
        "total_volume_bl_all_rows", "total_volume_fu_all_rows",
        "mean_delta_log_volume", "median_delta_log_volume", "std_delta_log_volume",
        "min_delta_log_volume", "max_delta_log_volume",
        "mean_relative_volume_change", "median_relative_volume_change",
        "std_relative_volume_change", "min_relative_volume_change",
        "max_relative_volume_change", "frac_fu_zero", "frac_bl_zero",
    ],
    "topology_counts_oracle_features": [
        "n_lesions", "n_organs",
        "n_disappearing", "n_unchanged", "n_merging", "n_newlyappearing",
        "frac_disappearing", "frac_unchanged", "frac_merging", "frac_newlyappearing",
        "matched_relative_burden_change",
    ],
}

models = {
    "logistic_balanced": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=2026))
    ]),
    "random_forest_balanced": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=2026,
            n_jobs=-1,
        ))
    ]),
}

def oof_model_predictions(endpoint_col, features, model):
    y = pt[endpoint_col].astype(int).values
    X = pt[features].copy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    prob = np.zeros(len(pt), dtype=float)

    for train_idx, test_idx in skf.split(X, y):
        model.fit(X.iloc[train_idx], y[train_idx])
        prob[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]

    return y, prob

records = []
oof_store = []

endpoints = {
    "mixed_response": "y_mixed_response",
    "incident_or_progression": "y_incident_or_progression",
}

# Rule baselines.
for endpoint_name, y_col in endpoints.items():
    y = pt[y_col].astype(int).values

    if endpoint_name == "mixed_response":
        p_rule = pt["rule_mixed_response"].astype(float).values
    else:
        p_rule = pt["rule_incident_or_progression"].astype(float).values

    rec = {
        "endpoint": endpoint_name,
        "model": "deterministic_rule_same_definition",
        "feature_set": "oracle_rule",
    }
    rec.update(metrics(y, p_rule))
    rec.update(bootstrap_patient_auc(y, p_rule))
    records.append(rec)

# ML baselines.
for endpoint_name, y_col in endpoints.items():
    for fs_name, features in feature_sets.items():
        for model_name, model in models.items():
            y, p = oof_model_predictions(y_col, features, model)
            rec = {
                "endpoint": endpoint_name,
                "model": model_name,
                "feature_set": fs_name,
            }
            rec.update(metrics(y, p))
            rec.update(bootstrap_patient_auc(y, p))
            records.append(rec)

            tmp = pd.DataFrame({
                "patient_id": pt["patient_id"],
                "endpoint": endpoint_name,
                "model": model_name,
                "feature_set": fs_name,
                "y_true": y,
                "y_prob": p,
            })
            oof_store.append(tmp)

# MIL OOF results from script 19.
mil_files = {
    "mixed_response": OUT / "attention_mil_mixed_response" / "19_attention_mil_mixed_response_patient_oof_predictions.csv",
    "incident_or_progression": OUT / "attention_mil_incident_or_progression" / "19_attention_mil_incident_or_progression_patient_oof_predictions.csv",
}

for endpoint_name, path in mil_files.items():
    if path.exists():
        mil = pd.read_csv(path)
        y = mil["y_true"].astype(int).values
        p = mil["y_prob"].astype(float).values

        rec = {
            "endpoint": endpoint_name,
            "model": "attention_mil",
            "feature_set": "longitudinal_lesion_bag",
        }
        rec.update(metrics(y, p))
        rec.update(bootstrap_patient_auc(y, p))
        records.append(rec)

        tmp = pd.DataFrame({
            "patient_id": mil["patient_id"],
            "endpoint": endpoint_name,
            "model": "attention_mil",
            "feature_set": "longitudinal_lesion_bag",
            "y_true": y,
            "y_prob": p,
        })
        oof_store.append(tmp)

res = pd.DataFrame(records)
res = res.sort_values(["endpoint", "auroc"], ascending=[True, False])
res.to_csv(OUT / "20_mil_vs_simple_longitudinal_baselines_summary.csv", index=False)

if oof_store:
    pd.concat(oof_store, ignore_index=True).to_csv(
        OUT / "20_mil_vs_simple_longitudinal_baselines_oof_predictions.csv",
        index=False
    )

summary = []
summary.append("=" * 110)
summary.append("MIL vs simple longitudinal baselines")
summary.append("=" * 110)
summary.append("")
summary.append("Purpose:")
summary.append("This analysis tests whether Attention-MIL provides value beyond simple longitudinal rules/features.")
summary.append("The deterministic rule is expected to be near-perfect because it matches the endpoint definition.")
summary.append("")
summary.append(res.to_string(index=False))
summary.append("")
summary.append("Interpretation guide:")
summary.append("- If deterministic_rule_same_definition is perfect, the endpoint is algorithmically defined from the same longitudinal fields.")
summary.append("- If burden_only baselines are close to MIL, the paper should not claim MIL as the sole novelty.")
summary.append("- In that case, the manuscript should be framed as a longitudinal monitoring/phenotyping pipeline with interpretable MIL as one component.")
summary.append("=" * 110)

summary_path = OUT / "20_mil_vs_simple_longitudinal_baselines_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
