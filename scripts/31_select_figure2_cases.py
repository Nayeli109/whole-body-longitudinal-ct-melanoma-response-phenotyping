from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
LESION_PATH = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"
MONITOR_PATH = BASE / "results" / "longitudinal_mil" / "22_patient_burden_trajectory_monitoring.csv"

OUTDIR = BASE / "results" / "figures" / "figure2_ct_examples" / "tables"
OUTDIR.mkdir(parents=True, exist_ok=True)

lesion = pd.read_csv(LESION_PATH)
monitor = pd.read_csv(MONITOR_PATH)

# -----------------------------
# Normalize fields
# -----------------------------
if "target_lesion" in lesion.columns:
    lesion["target_lesion"] = (
        lesion["target_lesion"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes", "t"])
    )

for c in ["volume_bl_state", "volume_fu_state", "relative_volume_change", "delta_log_volume"]:
    if c in lesion.columns:
        lesion[c] = pd.to_numeric(lesion[c], errors="coerce")

# -----------------------------
# Patient-level lesion summary
# -----------------------------
def summarize_patient(g):
    pid = g["patient_id"].iloc[0]

    response = g["response_phenotype"].astype(str)

    return pd.Series({
        "patient_id": pid,
        "n_lesions": len(g),
        "n_targets": int(g["target_lesion"].sum()) if "target_lesion" in g.columns else np.nan,

        "has_new_lesion": int((response == "new_lesion").any()),
        "has_disappearing": int((response == "resolved_disappearing").any()),
        "has_progressing": int((response == "persistent_increasing_gt20pct").any()),
        "has_regressing": int((response == "persistent_decreasing_gt30pct").any()),
        "has_stable": int((response == "persistent_stable_minus30_to_plus20pct").any()),
        "has_merging": int((response == "merging").any()),

        "max_abs_delta_log_volume": (
            np.nanmax(np.abs(g["delta_log_volume"]))
            if "delta_log_volume" in g.columns and g["delta_log_volume"].notna().any()
            else np.nan
        ),

        "max_abs_relative_change": (
            np.nanmax(np.abs(g["relative_volume_change"]))
            if "relative_volume_change" in g.columns and g["relative_volume_change"].notna().any()
            else np.nan
        ),
    })

ps = lesion.groupby("patient_id", group_keys=False).apply(summarize_patient).reset_index(drop=True)

# -----------------------------
# Merge patient monitoring table
# -----------------------------
merged = ps.merge(monitor, on="patient_id", how="left", suffixes=("", "_monitor"))

for c in ["mixed_response", "incident_or_progression"]:
    if c in merged.columns:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0).astype(int)
    else:
        merged[c] = 0

# -----------------------------
# Ranking functions
# -----------------------------
def pick_mixed(df):
    df = df.copy()
    df["priority_score"] = (
        5 * df["mixed_response"] +
        3 * df["has_disappearing"] +
        3 * df["has_progressing"] +
        2 * df["has_new_lesion"] +
        1 * df["has_merging"] +
        0.08 * df["n_lesions"].fillna(0) +
        0.03 * df["max_abs_delta_log_volume"].fillna(0)
    )
    return df.sort_values(["priority_score", "n_targets", "n_lesions"], ascending=False)

def pick_incident(df):
    df = df.copy()
    df["priority_score"] = (
        5 * df["incident_or_progression"] +
        4 * df["has_new_lesion"] +
        3 * df["has_progressing"] +
        1 * df["has_merging"] +
        0.08 * df["n_lesions"].fillna(0) +
        0.03 * df["max_abs_delta_log_volume"].fillna(0)
    )
    return df.sort_values(["priority_score", "n_targets", "n_lesions"], ascending=False)

def pick_regression_or_stable(df):
    df = df.copy()
    df["priority_score"] = (
        4 * df["has_regressing"] +
        2 * df["has_disappearing"] +
        2 * (1 - df["has_new_lesion"]) +
        2 * (1 - df["incident_or_progression"]) +
        1 * df["has_stable"] +
        0.08 * df["n_lesions"].fillna(0)
    )
    return df.sort_values(["priority_score", "n_targets", "n_lesions"], ascending=False)

# -----------------------------
# Candidate pools
# -----------------------------
mixed_pool = merged[merged["mixed_response"] == 1].copy()

incident_pool = merged[
    (merged["incident_or_progression"] == 1) &
    (merged["mixed_response"] == 0)
].copy()

regression_pool = merged[
    (merged["incident_or_progression"] == 0) &
    (merged["mixed_response"] == 0)
].copy()

# Fallbacks if one pool is empty
if len(incident_pool) == 0:
    incident_pool = merged[merged["incident_or_progression"] == 1].copy()

if len(regression_pool) == 0:
    regression_pool = merged[
        (merged["has_regressing"] == 1) |
        (merged["has_disappearing"] == 1)
    ].copy()

selected_parts = []

if len(mixed_pool) > 0:
    x = pick_mixed(mixed_pool).head(1).copy()
    x["case_label"] = "Case 1"
    x["figure_role"] = "Mixed response"
    selected_parts.append(x)

if len(incident_pool) > 0:
    x = pick_incident(incident_pool).head(1).copy()
    x["case_label"] = "Case 2"
    x["figure_role"] = "Incident/progression"
    selected_parts.append(x)

if len(regression_pool) > 0:
    x = pick_regression_or_stable(regression_pool).head(1).copy()
    x["case_label"] = "Case 3"
    x["figure_role"] = "Regression/stable"
    selected_parts.append(x)

selected = pd.concat(selected_parts, ignore_index=True)

# Avoid duplicate patients if a fallback selected the same patient
selected = selected.drop_duplicates(subset=["patient_id"], keep="first").reset_index(drop=True)

# If duplicates reduced the number of cases, fill with next-best unused patients
used = set(selected["patient_id"].tolist())

if len(selected) < 3:
    fallback = merged[~merged["patient_id"].isin(used)].copy()
    fallback = fallback.sort_values(["n_targets", "n_lesions"], ascending=False)
    while len(selected) < 3 and len(fallback) > 0:
        add = fallback.head(1).copy()
        add["case_label"] = f"Case {len(selected)+1}"
        add["figure_role"] = "Additional representative case"
        selected = pd.concat([selected, add], ignore_index=True)
        used.add(add["patient_id"].iloc[0])
        fallback = fallback[~fallback["patient_id"].isin(used)]

# Save outputs
selected.to_csv(OUTDIR / "31_selected_figure2_patients.csv", index=False)

sel_ids = selected["patient_id"].tolist()
lesion_sel = lesion[lesion["patient_id"].isin(sel_ids)].copy()
lesion_sel.to_csv(OUTDIR / "31_selected_figure2_patient_lesions.csv", index=False)

# Also save all candidate ranking table for audit
merged.to_csv(OUTDIR / "31_figure2_all_patient_candidate_scores.csv", index=False)

print("=" * 110)
print("Selected Figure 2 patients")
print("=" * 110)

display_cols = [
    "case_label", "figure_role", "patient_id", "monitoring_state",
    "mixed_response", "incident_or_progression",
    "n_lesions", "n_targets",
    "has_new_lesion", "has_disappearing", "has_progressing",
    "has_regressing", "has_stable", "has_merging",
    "max_abs_delta_log_volume"
]

display_cols = [c for c in display_cols if c in selected.columns]
print(selected[display_cols].to_string(index=False))

print("=" * 110)
print("Saved:")
print(OUTDIR / "31_selected_figure2_patients.csv")
print(OUTDIR / "31_selected_figure2_patient_lesions.csv")
print(OUTDIR / "31_figure2_all_patient_candidate_scores.csv")
print("=" * 110)
