from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path.home() / "BSPC_LongitudinalCT_2026"

TRAJ = BASE / "results" / "longitudinal_mil" / "22_patient_burden_trajectory_monitoring.csv"
DISC = BASE / "results" / "longitudinal_mil" / "25_target_vs_wholebody_discordance.csv"

OUT = BASE / "results" / "validation" / "locked_holdout"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260729
TEST_SIZE = 0.30

traj = pd.read_csv(TRAJ)
disc = pd.read_csv(DISC)

# Basic checks
required_traj = [
    "patient_id",
    "monitoring_state",
    "mixed_response",
    "incident_or_progression",
    "n_lesions",
    "matched_relative_burden_change",
    "new_lesion_burden_fu",
    "lesion_change_std",
    "burden_heterogeneity_monitoring_index",
]
for c in required_traj:
    if c not in traj.columns:
        raise ValueError(f"Missing trajectory column: {c}")

required_disc = [
    "patient_id",
    "has_target_lesions",
    "state_discordant",
    "hidden_wholebody_incident_or_progression",
    "missed_wholebody_mixed_response",
    "missed_new_lesion_signal",
    "missed_non_target_progression_signal",
    "target_monitoring_state",
    "wholebody_monitoring_state",
    "target_incident_or_progression",
    "wholebody_incident_or_progression",
    "target_mixed_response",
    "wholebody_mixed_response",
]
for c in required_disc:
    if c not in disc.columns:
        raise ValueError(f"Missing discordance column: {c}")

traj["patient_id"] = traj["patient_id"].astype(str)
disc["patient_id"] = disc["patient_id"].astype(str)

# Freeze split.
# Stratify by monitoring_state because it encodes the longitudinal phenotype distribution.
patients = traj[["patient_id", "monitoring_state"]].drop_duplicates().copy()

dev_ids, test_ids = train_test_split(
    patients["patient_id"].values,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=patients["monitoring_state"].values,
)

split = pd.DataFrame({
    "patient_id": list(dev_ids) + list(test_ids),
    "split": ["development"] * len(dev_ids) + ["locked_test"] * len(test_ids),
})

split = split.merge(
    traj[[
        "patient_id",
        "monitoring_state",
        "mixed_response",
        "incident_or_progression",
        "n_lesions",
        "matched_relative_burden_change",
        "new_lesion_burden_fu",
        "lesion_change_std",
        "burden_heterogeneity_monitoring_index",
    ]],
    on="patient_id",
    how="left",
)

split_path = OUT / "26_locked_patient_holdout_split.csv"
split.to_csv(split_path, index=False)

traj_split = traj.merge(split[["patient_id", "split"]], on="patient_id", how="left")
disc_split = disc.merge(split[["patient_id", "split"]], on="patient_id", how="left")

traj_split.to_csv(OUT / "26_trajectory_with_locked_split.csv", index=False)
disc_split.to_csv(OUT / "26_target_discordance_with_locked_split.csv", index=False)

def as_bool_series(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0", "t", "yes", "y"])

def bootstrap_rate_ci(values, n_boot=5000, seed=SEED):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(x, size=len(x), replace=True)
        boots.append(sample.mean())
    boots = np.asarray(boots)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

# -------------------------------------------------------
# Split-level monitoring-state summaries
# -------------------------------------------------------
state_rows = []
for split_name, g in traj_split.groupby("split"):
    n = len(g)
    vc = g["monitoring_state"].value_counts()
    for state, count in vc.items():
        state_rows.append({
            "split": split_name,
            "monitoring_state": state,
            "n": int(count),
            "percent": 100 * count / n,
        })

state_summary = pd.DataFrame(state_rows).sort_values(["split", "n"], ascending=[True, False])
state_summary.to_csv(OUT / "26_monitoring_state_distribution_by_split.csv", index=False)

# -------------------------------------------------------
# Split-level trajectory phenotype rates
# -------------------------------------------------------
phenotype_rows = []
for split_name, g in traj_split.groupby("split"):
    for col in ["mixed_response", "incident_or_progression"]:
        mean, lo, hi = bootstrap_rate_ci(g[col].astype(float).values)
        phenotype_rows.append({
            "split": split_name,
            "metric": col,
            "n_patients": len(g),
            "n_cases": int(g[col].sum()),
            "rate_percent": 100 * mean,
            "ci_low_percent": 100 * lo,
            "ci_high_percent": 100 * hi,
        })

phenotype_rates = pd.DataFrame(phenotype_rows)
phenotype_rates.to_csv(OUT / "26_phenotype_rates_by_split.csv", index=False)

# -------------------------------------------------------
# Split-level target-vs-whole-body discordance rates
# -------------------------------------------------------
discordance_metrics = [
    "state_discordant",
    "hidden_wholebody_incident_or_progression",
    "missed_wholebody_mixed_response",
    "missed_new_lesion_signal",
    "missed_non_target_progression_signal",
]

disc_rows = []
for split_name, g0 in disc_split.groupby("split"):
    valid = g0[as_bool_series(g0["has_target_lesions"])].copy()
    for col in discordance_metrics:
        vals = as_bool_series(valid[col]).astype(float).values
        mean, lo, hi = bootstrap_rate_ci(vals)
        disc_rows.append({
            "split": split_name,
            "metric": col,
            "n_valid_patients": len(valid),
            "n_cases": int(np.nansum(vals)),
            "rate_percent": 100 * mean,
            "ci_low_percent": 100 * lo,
            "ci_high_percent": 100 * hi,
        })

disc_rates = pd.DataFrame(disc_rows)
disc_rates.to_csv(OUT / "26_target_vs_wholebody_discordance_rates_by_split.csv", index=False)

# -------------------------------------------------------
# Locked-test crosstabs
# -------------------------------------------------------
locked_disc = disc_split[
    (disc_split["split"] == "locked_test") &
    (as_bool_series(disc_split["has_target_lesions"]))
].copy()

state_crosstab_test = pd.crosstab(
    locked_disc["target_monitoring_state"],
    locked_disc["wholebody_monitoring_state"],
    dropna=False
)
state_crosstab_test.to_csv(OUT / "26_locked_test_target_vs_wholebody_state_crosstab.csv")

incident_crosstab_test = pd.crosstab(
    locked_disc["target_incident_or_progression"],
    locked_disc["wholebody_incident_or_progression"],
    rownames=["target_incident_or_progression"],
    colnames=["wholebody_incident_or_progression"],
    dropna=False
)
incident_crosstab_test.to_csv(OUT / "26_locked_test_incident_progression_crosstab.csv")

mixed_crosstab_test = pd.crosstab(
    locked_disc["target_mixed_response"],
    locked_disc["wholebody_mixed_response"],
    rownames=["target_mixed_response"],
    colnames=["wholebody_mixed_response"],
    dropna=False
)
mixed_crosstab_test.to_csv(OUT / "26_locked_test_mixed_response_crosstab.csv")

# -------------------------------------------------------
# Balance checks
# -------------------------------------------------------
balance_rows = []
for split_name, g in traj_split.groupby("split"):
    balance_rows.append({
        "split": split_name,
        "n_patients": len(g),
        "mixed_response_n": int(g["mixed_response"].sum()),
        "mixed_response_percent": 100 * g["mixed_response"].mean(),
        "incident_or_progression_n": int(g["incident_or_progression"].sum()),
        "incident_or_progression_percent": 100 * g["incident_or_progression"].mean(),
        "median_n_lesions": float(g["n_lesions"].median()),
        "iqr_n_lesions": float(g["n_lesions"].quantile(0.75) - g["n_lesions"].quantile(0.25)),
        "median_matched_relative_burden_change": float(g["matched_relative_burden_change"].median()),
        "median_lesion_change_std": float(g["lesion_change_std"].median()),
        "median_monitoring_index": float(g["burden_heterogeneity_monitoring_index"].median()),
    })

balance = pd.DataFrame(balance_rows)
balance.to_csv(OUT / "26_locked_holdout_balance_check.csv", index=False)

# -------------------------------------------------------
# Summary text
# -------------------------------------------------------
summary = []
summary.append("=" * 110)
summary.append("Frozen patient-level internal holdout validation")
summary.append("=" * 110)
summary.append("")
summary.append(f"Random seed: {SEED}")
summary.append(f"Test size: {TEST_SIZE:.2f}")
summary.append(f"Development patients: {(split['split'] == 'development').sum()}")
summary.append(f"Locked-test patients: {(split['split'] == 'locked_test').sum()}")
summary.append("")
summary.append("Important wording:")
summary.append("- This is a frozen patient-level internal holdout robustness analysis.")
summary.append("- It is not external validation.")
summary.append("- Because the cohort was already explored during method development, it should not be described as prospective/blinded validation.")
summary.append("- From this point onward, the locked-test set should not be used for threshold or method tuning.")
summary.append("")
summary.append("Balance check:")
summary.append(balance.to_string(index=False))
summary.append("")
summary.append("Monitoring state distribution by split:")
summary.append(state_summary.to_string(index=False))
summary.append("")
summary.append("Phenotype rates by split:")
summary.append(phenotype_rates.to_string(index=False))
summary.append("")
summary.append("Target-lesion-restricted vs whole-body discordance rates by split:")
summary.append(disc_rates.to_string(index=False))
summary.append("")
summary.append("Locked-test target vs whole-body monitoring-state crosstab:")
summary.append(state_crosstab_test.to_string())
summary.append("")
summary.append("Locked-test target vs whole-body incident/progression crosstab:")
summary.append(incident_crosstab_test.to_string())
summary.append("")
summary.append("Locked-test target vs whole-body mixed-response crosstab:")
summary.append(mixed_crosstab_test.to_string())
summary.append("")
summary.append(f"Saved split: {split_path}")
summary.append("=" * 110)

summary_path = OUT / "26_locked_holdout_internal_validation_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
