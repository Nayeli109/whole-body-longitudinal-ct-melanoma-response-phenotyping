from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
OUT = BASE / "results" / "longitudinal"
OUT.mkdir(parents=True, exist_ok=True)

candidate_files = [
    BASE / "results" / "audit" / "all_lesion_metadata_combined.csv",
    BASE / "results" / "audit" / "clean_challenge_like_metadata.csv",
]

meta_path = None
for p in candidate_files:
    if p.exists():
        meta_path = p
        break

if meta_path is not None:
    df = pd.read_csv(meta_path)
else:
    rows = []
    raw_dir = BASE / "data" / "external" / "Longitudinal_CT_v2" / "inputsTr"
    for csv_path in sorted(raw_dir.glob("*.csv")):
        tmp = pd.read_csv(csv_path)
        tmp["patient_id"] = csv_path.stem
        rows.append(tmp)
    df = pd.concat(rows, ignore_index=True)

if "patient_id" not in df.columns:
    raise RuntimeError("patient_id column not found. Please inspect metadata source.")

for col in ["volume_bl", "volume_fu", "lesion_id", "img_id_bl", "img_id_fu"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

for col in ["use_for_challenge", "linking_unclear", "target_lesion"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        ).fillna(df[col])

df["topology_class"] = df["topology_class"].astype(str).str.upper()
df["lesion_type"] = df["lesion_type"].astype(str)

# Clean cohort for primary longitudinal analysis.
clean = df.copy()
if "use_for_challenge" in clean.columns:
    clean = clean[clean["use_for_challenge"] == True].copy()
if "linking_unclear" in clean.columns:
    clean = clean[clean["linking_unclear"] == False].copy()

# Presence-adjusted volumes.
# Important: this is lesion-row-level; merging may require extra care to avoid FU double counting.
clean["volume_bl_raw"] = pd.to_numeric(clean["volume_bl"], errors="coerce")
clean["volume_fu_raw"] = pd.to_numeric(clean["volume_fu"], errors="coerce")

clean["baseline_present"] = clean["topology_class"] != "NEWLYAPPEARING"
clean["followup_present"] = clean["topology_class"] != "DISAPPEARING"

clean["volume_bl_state"] = clean["volume_bl_raw"]
clean["volume_fu_state"] = clean["volume_fu_raw"]

clean.loc[clean["topology_class"] == "NEWLYAPPEARING", "volume_bl_state"] = 0.0
clean.loc[clean["topology_class"] == "DISAPPEARING", "volume_fu_state"] = 0.0

clean["volume_bl_state"] = clean["volume_bl_state"].fillna(0.0)
clean["volume_fu_state"] = clean["volume_fu_state"].fillna(0.0)

clean["log_volume_bl"] = np.log1p(clean["volume_bl_state"])
clean["log_volume_fu"] = np.log1p(clean["volume_fu_state"])
clean["delta_log_volume"] = clean["log_volume_fu"] - clean["log_volume_bl"]

clean["absolute_volume_change"] = clean["volume_fu_state"] - clean["volume_bl_state"]
clean["relative_volume_change"] = np.where(
    clean["volume_bl_state"] > 0,
    clean["absolute_volume_change"] / clean["volume_bl_state"],
    np.nan
)

def phenotype(row):
    topo = row["topology_class"]
    if topo == "DISAPPEARING":
        return "resolved_disappearing"
    if topo == "NEWLYAPPEARING":
        return "new_lesion"
    if topo == "MERGING":
        return "merging"
    if topo == "UNCHANGED":
        if row["relative_volume_change"] <= -0.30:
            return "persistent_decreasing_gt30pct"
        if row["relative_volume_change"] >= 0.20:
            return "persistent_increasing_gt20pct"
        return "persistent_stable_minus30_to_plus20pct"
    return "other_unclear"

clean["response_phenotype"] = clean.apply(phenotype, axis=1)

# Lesion-level matrix.
lesion_cols = [
    "patient_id", "lesion_id", "lesion_type", "topology_class", "response_phenotype",
    "baseline_present", "followup_present",
    "volume_bl_raw", "volume_fu_raw", "volume_bl_state", "volume_fu_state",
    "log_volume_bl", "log_volume_fu", "delta_log_volume",
    "absolute_volume_change", "relative_volume_change",
]

for c in ["img_id_bl", "img_id_fu", "target_lesion", "merged_into", "linking_unclear", "use_for_challenge"]:
    if c in clean.columns and c not in lesion_cols:
        lesion_cols.append(c)

lesion_matrix = clean[lesion_cols].copy()
lesion_matrix.to_csv(OUT / "17_longitudinal_lesion_response_matrix.csv", index=False)

# Patient-level summary.
def entropy_from_counts(counts):
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if len(counts) <= 1:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(p)))

topo_counts = (
    clean.pivot_table(
        index="patient_id",
        columns="topology_class",
        values="lesion_id",
        aggfunc="count",
        fill_value=0,
    )
    .reset_index()
)

for col in ["DISAPPEARING", "UNCHANGED", "MERGING", "NEWLYAPPEARING"]:
    if col not in topo_counts.columns:
        topo_counts[col] = 0

patient_numeric = clean.groupby("patient_id").agg(
    n_lesion_rows=("lesion_id", "count"),
    n_organs=("lesion_type", "nunique"),
    row_proxy_total_volume_bl=("volume_bl_state", "sum"),
    row_proxy_total_volume_fu=("volume_fu_state", "sum"),
    median_delta_log_volume=("delta_log_volume", "median"),
    mean_delta_log_volume=("delta_log_volume", "mean"),
    median_relative_volume_change=("relative_volume_change", "median"),
    n_target_lesions=("target_lesion", lambda x: int(np.sum(x == True)) if "target_lesion" in clean.columns else 0),
).reset_index()

patient_summary = patient_numeric.merge(topo_counts, on="patient_id", how="left")
patient_summary["row_proxy_delta_total_volume"] = (
    patient_summary["row_proxy_total_volume_fu"] - patient_summary["row_proxy_total_volume_bl"]
)
patient_summary["row_proxy_relative_burden_change"] = np.where(
    patient_summary["row_proxy_total_volume_bl"] > 0,
    patient_summary["row_proxy_delta_total_volume"] / patient_summary["row_proxy_total_volume_bl"],
    np.nan,
)

patient_summary["has_mixed_response"] = (
    (patient_summary["DISAPPEARING"] > 0) &
    ((patient_summary["UNCHANGED"] + patient_summary["MERGING"] + patient_summary["NEWLYAPPEARING"]) > 0)
)

patient_summary["topology_entropy"] = patient_summary[
    ["DISAPPEARING", "UNCHANGED", "MERGING", "NEWLYAPPEARING"]
].apply(lambda r: entropy_from_counts(r.values), axis=1)

def dominant_topology(row):
    cols = ["DISAPPEARING", "UNCHANGED", "MERGING", "NEWLYAPPEARING"]
    vals = row[cols].astype(float)
    return vals.idxmax()

patient_summary["dominant_topology"] = patient_summary.apply(dominant_topology, axis=1)

patient_summary.to_csv(OUT / "17_patient_level_longitudinal_response_summary.csv", index=False)

# Organ-level summary.
organ_summary = clean.groupby("lesion_type").agg(
    n_lesions=("lesion_id", "count"),
    n_patients=("patient_id", "nunique"),
    median_volume_bl=("volume_bl_state", "median"),
    median_volume_fu=("volume_fu_state", "median"),
    median_delta_log_volume=("delta_log_volume", "median"),
    mean_delta_log_volume=("delta_log_volume", "mean"),
    median_relative_volume_change=("relative_volume_change", "median"),
).reset_index()

organ_topo = clean.pivot_table(
    index="lesion_type",
    columns="topology_class",
    values="lesion_id",
    aggfunc="count",
    fill_value=0,
).reset_index()

organ_summary = organ_summary.merge(organ_topo, on="lesion_type", how="left")
for col in ["DISAPPEARING", "UNCHANGED", "MERGING", "NEWLYAPPEARING"]:
    if col not in organ_summary.columns:
        organ_summary[col] = 0
    organ_summary[f"frac_{col.lower()}"] = organ_summary[col] / organ_summary["n_lesions"]

organ_summary = organ_summary.sort_values("n_lesions", ascending=False)
organ_summary.to_csv(OUT / "17_organ_level_longitudinal_response_summary.csv", index=False)

# Patient-organ matrix.
patient_organ = clean.groupby(["patient_id", "lesion_type"]).agg(
    n_lesions=("lesion_id", "count"),
    total_volume_bl=("volume_bl_state", "sum"),
    total_volume_fu=("volume_fu_state", "sum"),
    median_delta_log_volume=("delta_log_volume", "median"),
    n_disappearing=("topology_class", lambda x: int(np.sum(x == "DISAPPEARING"))),
    n_unchanged=("topology_class", lambda x: int(np.sum(x == "UNCHANGED"))),
    n_merging=("topology_class", lambda x: int(np.sum(x == "MERGING"))),
    n_new=("topology_class", lambda x: int(np.sum(x == "NEWLYAPPEARING"))),
).reset_index()

patient_organ["relative_burden_change"] = np.where(
    patient_organ["total_volume_bl"] > 0,
    (patient_organ["total_volume_fu"] - patient_organ["total_volume_bl"]) / patient_organ["total_volume_bl"],
    np.nan,
)

patient_organ.to_csv(OUT / "17_patient_organ_longitudinal_response_matrix.csv", index=False)

# Summary text.
summary = []
summary.append("=" * 100)
summary.append("Longitudinal response matrix construction")
summary.append("=" * 100)
summary.append(f"Metadata source: {meta_path if meta_path is not None else 'raw per-patient CSV files'}")
summary.append(f"Rows before clean filtering: {len(df)}")
summary.append(f"Rows after clean filtering: {len(clean)}")
summary.append(f"Patients: {clean['patient_id'].nunique()}")
summary.append("")
summary.append("Topology counts:")
summary.append(clean["topology_class"].value_counts(dropna=False).to_string())
summary.append("")
summary.append("Response phenotype counts:")
summary.append(clean["response_phenotype"].value_counts(dropna=False).to_string())
summary.append("")
summary.append("Organ-level summary, top organs:")
summary.append(organ_summary.head(20).to_string(index=False))
summary.append("")
summary.append("Patient-level heterogeneity:")
summary.append(f"Patients with mixed response: {int(patient_summary['has_mixed_response'].sum())} / {len(patient_summary)}")
summary.append(f"Median topology entropy: {patient_summary['topology_entropy'].median():.4f}")
summary.append(f"Mean topology entropy: {patient_summary['topology_entropy'].mean():.4f}")
summary.append("")
summary.append("Important caveat:")
summary.append("Patient total volumes are row-level proxies and may double-count follow-up volume in MERGING cases.")
summary.append("For manuscript-grade burden trajectories, merging lesions should be deduplicated or analyzed separately.")
summary.append("")
summary.append("Saved files:")
summary.append(str(OUT / "17_longitudinal_lesion_response_matrix.csv"))
summary.append(str(OUT / "17_patient_level_longitudinal_response_summary.csv"))
summary.append(str(OUT / "17_organ_level_longitudinal_response_summary.csv"))
summary.append(str(OUT / "17_patient_organ_longitudinal_response_matrix.csv"))
summary.append("=" * 100)

summary_path = OUT / "17_longitudinal_response_matrix_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
