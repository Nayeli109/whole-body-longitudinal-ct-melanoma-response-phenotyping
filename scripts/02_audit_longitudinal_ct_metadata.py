from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
DATA = BASE / "data" / "external" / "Longitudinal_CT_v2"
OUT = BASE / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

summary = []
summary.append("=" * 90)
summary.append("Longitudinal-CT 2026 dataset audit")
summary.append("=" * 90)
summary.append(f"BASE: {BASE}")
summary.append(f"DATA: {DATA}")
summary.append("")

csv_files = sorted(DATA.rglob("*.csv"))
nii_files = sorted(DATA.rglob("*.nii.gz"))
json_files = sorted(DATA.rglob("*.json"))

summary.append(f"CSV files found: {len(csv_files)}")
summary.append(f"NIfTI files found: {len(nii_files)}")
summary.append(f"JSON files found: {len(json_files)}")
summary.append("")

summary.append("NIfTI pattern counts:")
for label, pattern in {
    "BL images": "*_BL_img_*.nii.gz",
    "BL masks": "*_BL_mask_*.nii.gz",
    "FU images": "*_FU_img_*.nii.gz",
    "FU masks": "*_FU_mask_*.nii.gz",
}.items():
    summary.append(f"  {label}: {len(list(DATA.rglob(pattern)))}")
summary.append("")

all_rows = []

for csv_path in csv_files:
    patient_id = csv_path.stem
    df = pd.read_csv(csv_path)
    df["patient_id"] = patient_id
    df["source_csv"] = str(csv_path.relative_to(DATA))
    all_rows.append(df)

meta = pd.concat(all_rows, ignore_index=True, sort=False)
meta.to_csv(OUT / "all_lesion_metadata_combined.csv", index=False)

summary.append("Combined lesion metadata:")
summary.append(f"  Total lesion rows: {len(meta)}")
summary.append(f"  Unique patients: {meta['patient_id'].nunique()}")
summary.append(f"  Columns: {list(meta.columns)}")
summary.append("")

lesions_per_patient = meta.groupby("patient_id").size().sort_values(ascending=False)
lesions_per_patient.to_csv(OUT / "lesions_per_patient.csv")

summary.append("Lesions per patient:")
summary.append(str(lesions_per_patient.describe()))
summary.append("")
summary.append("Top 15 patients by lesion count:")
summary.append(lesions_per_patient.head(15).to_string())
summary.append("")

# Value counts for important columns.
important_cols = [
    "lesion_type",
    "topology_class",
    "target_lesion",
    "use_for_challenge",
    "linking_unclear",
    "img_id_bl",
    "img_id_fu",
]

for col in important_cols:
    if col in meta.columns:
        vc = meta[col].value_counts(dropna=False)
        vc.to_csv(OUT / f"value_counts_{col}.csv")
        summary.append("-" * 90)
        summary.append(f"Value counts: {col}")
        summary.append(vc.to_string())
        summary.append("")

# Clean numeric volume columns.
for col in ["volume_bl", "volume_fu"]:
    if col in meta.columns:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")

if {"volume_bl", "volume_fu"}.issubset(meta.columns):
    valid_vol = meta["volume_bl"].notna() & meta["volume_fu"].notna() & (meta["volume_bl"] > 0)
    vol = meta.loc[valid_vol].copy()

    vol["absolute_volume_change"] = vol["volume_fu"] - vol["volume_bl"]
    vol["relative_volume_change"] = vol["absolute_volume_change"] / vol["volume_bl"]
    vol["percent_volume_change"] = 100.0 * vol["relative_volume_change"]
    vol["log_volume_ratio"] = np.log((vol["volume_fu"] + 1.0) / (vol["volume_bl"] + 1.0))

    # Exploratory volume-response categories.
    # These are NOT final clinical labels yet.
    vol["volume_response_exploratory"] = pd.cut(
        vol["relative_volume_change"],
        bins=[-np.inf, -0.30, 0.20, np.inf],
        labels=[
            "decrease_gt30pct",
            "stable_minus30_to_plus20pct",
            "increase_gt20pct"
        ]
    )

    vol.to_csv(OUT / "metadata_with_volume_change_candidates.csv", index=False)

    summary.append("-" * 90)
    summary.append("Volume availability:")
    summary.append(f"Rows with valid baseline and follow-up volume: {len(vol)}")
    summary.append("")
    summary.append("Baseline volume summary:")
    summary.append(str(vol["volume_bl"].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99])))
    summary.append("")
    summary.append("Follow-up volume summary:")
    summary.append(str(vol["volume_fu"].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99])))
    summary.append("")
    summary.append("Relative volume change summary:")
    summary.append(str(vol["relative_volume_change"].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99])))
    summary.append("")
    summary.append("Exploratory volume-response bins:")
    summary.append(vol["volume_response_exploratory"].value_counts(dropna=False).to_string())
    vol["volume_response_exploratory"].value_counts(dropna=False).to_csv(
        OUT / "value_counts_volume_response_exploratory.csv"
    )
    summary.append("")

    # Crosstab: topology class vs volume-response category.
    if "topology_class" in vol.columns:
        tab = pd.crosstab(vol["topology_class"], vol["volume_response_exploratory"], dropna=False)
        tab.to_csv(OUT / "crosstab_topology_class_by_volume_response.csv")
        summary.append("Crosstab: topology_class by exploratory volume response")
        summary.append(tab.to_string())
        summary.append("")

# Challenge-clean cohort candidate.
clean = meta.copy()

if "linking_unclear" in clean.columns:
    clean = clean[clean["linking_unclear"] == False]

if "use_for_challenge" in clean.columns:
    clean = clean[clean["use_for_challenge"] == True]

clean.to_csv(OUT / "clean_challenge_like_metadata.csv", index=False)

summary.append("-" * 90)
summary.append("Clean challenge-like cohort candidate:")
summary.append("Criteria used if available: linking_unclear == False and use_for_challenge == True")
summary.append(f"Rows: {len(clean)}")
summary.append(f"Patients: {clean['patient_id'].nunique()}")
summary.append("")

if "topology_class" in clean.columns:
    summary.append("Clean cohort topology_class:")
    summary.append(clean["topology_class"].value_counts(dropna=False).to_string())
    summary.append("")

if "lesion_type" in clean.columns:
    summary.append("Clean cohort lesion_type:")
    summary.append(clean["lesion_type"].value_counts(dropna=False).to_string())
    summary.append("")

# Candidate modeling cohorts.
candidate = clean.copy()

# Baseline lesions only: exclude lesions that are newly appearing at FU if topology_class exists.
if "topology_class" in candidate.columns:
    candidate_baseline = candidate[candidate["topology_class"].astype(str).str.upper() != "NEWLYAPPEARING"].copy()
else:
    candidate_baseline = candidate.copy()

candidate_baseline.to_csv(OUT / "candidate_baseline_lesion_modeling_cohort.csv", index=False)

summary.append("-" * 90)
summary.append("Candidate baseline-lesion modeling cohort:")
summary.append("Excludes NEWLYAPPEARING lesions when topology_class is available.")
summary.append(f"Rows: {len(candidate_baseline)}")
summary.append(f"Patients: {candidate_baseline['patient_id'].nunique()}")

if "topology_class" in candidate_baseline.columns:
    summary.append("Candidate baseline cohort topology_class:")
    summary.append(candidate_baseline["topology_class"].value_counts(dropna=False).to_string())
summary.append("")

# Patient-level split feasibility.
summary.append("-" * 90)
summary.append("Patient-level split feasibility:")
n_patients = candidate_baseline["patient_id"].nunique()
summary.append(f"Candidate patients: {n_patients}")
summary.append(f"Candidate lesion rows: {len(candidate_baseline)}")

if "topology_class" in candidate_baseline.columns:
    patient_class = candidate_baseline.groupby("patient_id")["topology_class"].nunique()
    summary.append("Number of topology classes per patient:")
    summary.append(str(patient_class.describe()))
    patient_class.to_csv(OUT / "topology_classes_per_patient.csv")

# Save final summary.
summary.append("")
summary.append("=" * 90)
summary.append("AUDIT COMPLETE")
summary.append("=" * 90)

(OUT / "00_dataset_audit_summary.txt").write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
