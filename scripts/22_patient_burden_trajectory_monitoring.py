from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
INPUT = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"
OUT = BASE / "results" / "longitudinal_mil"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

for c in [
    "volume_bl_state", "volume_fu_state", "relative_volume_change",
    "delta_log_volume", "absolute_volume_change"
]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["topology_class"] = df["topology_class"].astype(str).str.upper()
df["lesion_type"] = df["lesion_type"].astype(str)

def bootstrap_ci(vals, n_boot=2000, seed=2026):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    if len(vals) == 1:
        return float(vals[0]), float(vals[0]), float(vals[0])

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(vals, size=len(vals), replace=True)
        boots.append(np.mean(sample))

    boots = np.asarray(boots)
    return float(np.mean(vals)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

records = []

for pid, g in df.groupby("patient_id"):
    topo = g["topology_class"].value_counts().to_dict()

    n_dis = int(topo.get("DISAPPEARING", 0))
    n_unch = int(topo.get("UNCHANGED", 0))
    n_merge = int(topo.get("MERGING", 0))
    n_new = int(topo.get("NEWLYAPPEARING", 0))
    n_total = len(g)

    # Matched burden: only baseline-existing, non-merging lesions.
    # This avoids new-lesion baseline zeros and merging double-counting.
    matched = g[g["topology_class"].isin(["UNCHANGED", "DISAPPEARING"])].copy()
    matched_bl = matched["volume_bl_state"].sum()
    matched_fu = matched["volume_fu_state"].sum()
    matched_abs_change = matched_fu - matched_bl
    matched_rel_change = matched_abs_change / matched_bl if matched_bl > 0 else np.nan
    matched_log_change = np.log1p(matched_fu) - np.log1p(matched_bl)

    # Incident lesion burden separated.
    new = g[g["topology_class"] == "NEWLYAPPEARING"].copy()
    new_burden_fu = new["volume_fu_state"].sum()
    new_fraction = n_new / n_total if n_total else 0.0

    # Merging separated as topological event, not trusted burden.
    merging = g[g["topology_class"] == "MERGING"].copy()
    merging_bl_proxy = merging["volume_bl_state"].sum()
    merging_fu_row_proxy = merging["volume_fu_state"].sum()

    # Intra-patient heterogeneity among matched lesions.
    rel_vals = matched["relative_volume_change"].replace([np.inf, -np.inf], np.nan).dropna().values
    log_vals = matched["delta_log_volume"].replace([np.inf, -np.inf], np.nan).dropna().values

    mean_rel, rel_ci_low, rel_ci_high = bootstrap_ci(rel_vals)
    mean_log, log_ci_low, log_ci_high = bootstrap_ci(log_vals)

    lesion_change_std = float(np.nanstd(rel_vals, ddof=1)) if len(rel_vals) > 1 else 0.0
    lesion_change_iqr = float(np.nanpercentile(rel_vals, 75) - np.nanpercentile(rel_vals, 25)) if len(rel_vals) > 1 else 0.0

    has_disappearing = n_dis > 0
    has_active_or_new = (n_unch + n_merge + n_new) > 0
    mixed_response = int(has_disappearing and has_active_or_new)

    incident_or_progression = int(
        (n_new > 0) or
        (np.isfinite(matched_rel_change) and matched_rel_change >= 0.20)
    )

    # Descriptive monitoring index, not calibrated risk.
    # Components:
    # - matched burden growth
    # - incident new lesion burden
    # - heterogeneity
    raw_growth_component = matched_rel_change if np.isfinite(matched_rel_change) else 0.0
    raw_new_component = np.log1p(new_burden_fu)
    raw_heterogeneity_component = lesion_change_std if np.isfinite(lesion_change_std) else 0.0

    records.append({
        "patient_id": pid,
        "n_lesions": n_total,
        "n_matched_lesions": len(matched),
        "n_disappearing": n_dis,
        "n_unchanged": n_unch,
        "n_merging": n_merge,
        "n_newlyappearing": n_new,
        "mixed_response": mixed_response,
        "incident_or_progression": incident_or_progression,

        "matched_burden_bl": matched_bl,
        "matched_burden_fu": matched_fu,
        "matched_absolute_burden_change": matched_abs_change,
        "matched_relative_burden_change": matched_rel_change,
        "matched_log_burden_change": matched_log_change,

        "new_lesion_burden_fu": new_burden_fu,
        "new_lesion_fraction": new_fraction,

        "merging_burden_bl_proxy": merging_bl_proxy,
        "merging_burden_fu_row_proxy": merging_fu_row_proxy,

        "mean_lesion_relative_change": mean_rel,
        "mean_lesion_relative_change_ci_low": rel_ci_low,
        "mean_lesion_relative_change_ci_high": rel_ci_high,
        "mean_lesion_log_change": mean_log,
        "mean_lesion_log_change_ci_low": log_ci_low,
        "mean_lesion_log_change_ci_high": log_ci_high,
        "lesion_change_std": lesion_change_std,
        "lesion_change_iqr": lesion_change_iqr,

        "raw_growth_component": raw_growth_component,
        "raw_new_component": raw_new_component,
        "raw_heterogeneity_component": raw_heterogeneity_component,
    })

traj = pd.DataFrame(records)

# Standardized descriptive monitoring index.
for c in ["raw_growth_component", "raw_new_component", "raw_heterogeneity_component"]:
    mu = traj[c].replace([np.inf, -np.inf], np.nan).mean()
    sd = traj[c].replace([np.inf, -np.inf], np.nan).std()
    if not np.isfinite(sd) or sd == 0:
        sd = 1.0
    traj[c.replace("raw_", "z_")] = (traj[c] - mu) / sd

traj["burden_heterogeneity_monitoring_index"] = (
    traj["z_growth_component"] +
    traj["z_new_component"] +
    0.5 * traj["z_heterogeneity_component"]
)

# Descriptive monitoring states.
def assign_state(row):
    if row["n_newlyappearing"] > 0:
        return "incident_new_lesion_state"
    if np.isfinite(row["matched_relative_burden_change"]) and row["matched_relative_burden_change"] >= 0.20:
        return "matched_burden_progression_state"
    if np.isfinite(row["matched_relative_burden_change"]) and row["matched_relative_burden_change"] <= -0.30:
        if row["mixed_response"] == 1:
            return "mixed_regression_state"
        return "matched_burden_regression_state"
    if row["mixed_response"] == 1:
        return "mixed_stable_state"
    return "stable_burden_state"

traj["monitoring_state"] = traj.apply(assign_state, axis=1)

traj = traj.sort_values("burden_heterogeneity_monitoring_index", ascending=False)

out_csv = OUT / "22_patient_burden_trajectory_monitoring.csv"
traj.to_csv(out_csv, index=False)

state_counts = traj["monitoring_state"].value_counts().rename_axis("monitoring_state").reset_index(name="n")
state_counts["percent"] = 100 * state_counts["n"] / len(traj)
state_counts.to_csv(OUT / "22_monitoring_state_distribution.csv", index=False)

summary = []
summary.append("=" * 100)
summary.append("Patient-level burden trajectory monitoring module")
summary.append("=" * 100)
summary.append(f"Patients: {len(traj)}")
summary.append("")
summary.append("Monitoring state distribution:")
summary.append(state_counts.to_string(index=False))
summary.append("")
summary.append("Trajectory variables:")
summary.append(traj[[
    "matched_relative_burden_change",
    "new_lesion_burden_fu",
    "lesion_change_std",
    "lesion_change_iqr",
    "burden_heterogeneity_monitoring_index",
]].describe().to_string())
summary.append("")
summary.append("Mixed response by monitoring state:")
summary.append(pd.crosstab(traj["monitoring_state"], traj["mixed_response"]).to_string())
summary.append("")
summary.append("Incident/progression by monitoring state:")
summary.append(pd.crosstab(traj["monitoring_state"], traj["incident_or_progression"]).to_string())
summary.append("")
summary.append("Important manuscript wording:")
summary.append("- This is a patient-level longitudinal burden-trajectory monitoring module.")
summary.append("- The monitoring index is descriptive and standardized, not externally calibrated.")
summary.append("- Matched burden excludes NEWLYAPPEARING and MERGING to avoid baseline-zero and merging double-counting artifacts.")
summary.append("- New lesion burden and merging events are modeled as separate longitudinal signals.")
summary.append("")
summary.append(f"Saved: {out_csv}")
summary.append("=" * 100)

summary_path = OUT / "22_patient_burden_trajectory_monitoring_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
