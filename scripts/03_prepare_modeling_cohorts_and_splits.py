from pathlib import Path
import pandas as pd
import numpy as np
import re

from sklearn.model_selection import StratifiedGroupKFold, GroupKFold

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
AUDIT = BASE / "results" / "audit"
OUT = BASE / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

meta_path = AUDIT / "all_lesion_metadata_combined.csv"
meta = pd.read_csv(meta_path)

summary = []
summary.append("=" * 90)
summary.append("Modeling cohort and patient-level split preparation")
summary.append("=" * 90)
summary.append(f"Input metadata: {meta_path}")
summary.append(f"Raw rows: {len(meta)}")
summary.append(f"Raw patients: {meta['patient_id'].nunique()}")
summary.append("")

def as_bool(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return np.nan

for col in ["use_for_challenge", "linking_unclear", "target_lesion"]:
    if col in meta.columns:
        meta[col] = meta[col].map(as_bool)

meta["topology_class"] = meta["topology_class"].astype(str).str.upper().str.strip()
meta["lesion_type"] = meta["lesion_type"].astype(str).str.strip()

# Clean cohort: official-like usable linkage.
clean = meta.copy()
clean = clean[clean["use_for_challenge"] == True]
clean = clean[clean["linking_unclear"] == False]

summary.append("Clean cohort:")
summary.append("  Criteria: use_for_challenge == True and linking_unclear == False")
summary.append(f"  Rows: {len(clean)}")
summary.append(f"  Patients: {clean['patient_id'].nunique()}")
summary.append("")
summary.append("Clean topology_class:")
summary.append(clean["topology_class"].value_counts(dropna=False).to_string())
summary.append("")

# Baseline lesion cohort:
# NEWLYAPPEARING is excluded because the lesion has no baseline instance.
baseline_classes = ["DISAPPEARING", "UNCHANGED", "MERGING"]
cohort = clean[clean["topology_class"].isin(baseline_classes)].copy()

summary.append("-" * 90)
summary.append("Baseline-lesion modeling cohort:")
summary.append("  Included topology_class: DISAPPEARING, UNCHANGED, MERGING")
summary.append("  Excluded topology_class: NEWLYAPPEARING")
summary.append(f"  Rows: {len(cohort)}")
summary.append(f"  Patients: {cohort['patient_id'].nunique()}")
summary.append("")
summary.append("Baseline cohort topology_class:")
summary.append(cohort["topology_class"].value_counts(dropna=False).to_string())
summary.append("")

# Primary binary endpoint.
cohort["fate_binary"] = np.where(
    cohort["topology_class"] == "DISAPPEARING",
    "DISAPPEARING",
    "PERSISTENT_OR_MERGING"
)

# Secondary three-class endpoint.
cohort["fate_3class"] = cohort["topology_class"]

summary.append("Primary binary endpoint:")
summary.append(cohort["fate_binary"].value_counts(dropna=False).to_string())
summary.append("")

summary.append("Secondary three-class endpoint:")
summary.append(cohort["fate_3class"].value_counts(dropna=False).to_string())
summary.append("")

# Numeric baseline-only features.
cohort["volume_bl"] = pd.to_numeric(cohort["volume_bl"], errors="coerce")
cohort["log_volume_bl"] = np.log1p(cohort["volume_bl"])

# Parse baseline center of gravity.
def parse_xyz(text):
    if pd.isna(text):
        return [np.nan, np.nan, np.nan]
    vals = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(text))
    vals = [float(v) for v in vals[:3]]
    while len(vals) < 3:
        vals.append(np.nan)
    return vals

xyz = cohort["cog_bl"].apply(parse_xyz)
cohort["cog_bl_x"] = [v[0] for v in xyz]
cohort["cog_bl_y"] = [v[1] for v in xyz]
cohort["cog_bl_z"] = [v[2] for v in xyz]

# Patient-context baseline features.
patient_stats = cohort.groupby("patient_id").agg(
    patient_n_baseline_lesions=("lesion_id", "count"),
    patient_total_baseline_volume=("volume_bl", "sum"),
    patient_median_baseline_volume=("volume_bl", "median"),
    patient_max_baseline_volume=("volume_bl", "max"),
).reset_index()

cohort = cohort.merge(patient_stats, on="patient_id", how="left")

cohort["lesion_volume_fraction_of_patient"] = (
    cohort["volume_bl"] / cohort["patient_total_baseline_volume"].replace(0, np.nan)
)

cohort["lesion_volume_rank_within_patient"] = cohort.groupby("patient_id")["volume_bl"].rank(
    method="average",
    ascending=False
)

cohort["target_lesion"] = cohort["target_lesion"].fillna(False).astype(bool)

# Save cohort before folds.
cohort_no_folds_path = OUT / "modeling_cohort_baseline_lesions_no_folds.csv"
cohort.to_csv(cohort_no_folds_path, index=False)

# Patient-level stratified 5-fold split for binary target.
groups = cohort["patient_id"].values
y_binary = cohort["fate_binary"].values

try:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    fold_ids = np.full(len(cohort), -1)
    for fold, (_, test_idx) in enumerate(splitter.split(cohort, y_binary, groups)):
        fold_ids[test_idx] = fold
    split_method = "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)"
except Exception as e:
    splitter = GroupKFold(n_splits=5)
    fold_ids = np.full(len(cohort), -1)
    for fold, (_, test_idx) in enumerate(splitter.split(cohort, y_binary, groups)):
        fold_ids[test_idx] = fold
    split_method = f"Fallback GroupKFold(n_splits=5) because StratifiedGroupKFold failed: {e}"

cohort["fold_binary_group5"] = fold_ids

cohort_path = OUT / "modeling_cohort_baseline_lesions_with_folds.csv"
cohort.to_csv(cohort_path, index=False)

summary.append("-" * 90)
summary.append("Patient-level cross-validation:")
summary.append(split_method)
summary.append("")

fold_summary = cohort.groupby("fold_binary_group5").agg(
    n_lesions=("lesion_id", "count"),
    n_patients=("patient_id", "nunique"),
    disappearing=("fate_binary", lambda x: (x == "DISAPPEARING").sum()),
    persistent_or_merging=("fate_binary", lambda x: (x == "PERSISTENT_OR_MERGING").sum()),
).reset_index()

fold_summary["disappearing_fraction"] = (
    fold_summary["disappearing"] / fold_summary["n_lesions"]
)

fold_summary.to_csv(OUT / "fold_summary_binary_group5.csv", index=False)

summary.append("Fold summary:")
summary.append(fold_summary.to_string(index=False))
summary.append("")

# Class by lesion type.
lesion_type_tab = pd.crosstab(cohort["lesion_type"], cohort["fate_binary"])
lesion_type_tab.to_csv(OUT / "crosstab_lesion_type_by_fate_binary.csv")

summary.append("-" * 90)
summary.append("Lesion type by primary binary endpoint:")
summary.append(lesion_type_tab.to_string())
summary.append("")

summary.append("-" * 90)
summary.append("Saved files:")
summary.append(str(cohort_no_folds_path))
summary.append(str(cohort_path))
summary.append(str(OUT / "fold_summary_binary_group5.csv"))
summary.append(str(OUT / "crosstab_lesion_type_by_fate_binary.csv"))
summary.append("")

summary.append("=" * 90)
summary.append("COHORT PREPARATION COMPLETE")
summary.append("=" * 90)

summary_path = OUT / "03_modeling_cohort_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
