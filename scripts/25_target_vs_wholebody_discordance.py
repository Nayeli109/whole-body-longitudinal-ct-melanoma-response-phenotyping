from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
LONG = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"
TRAJ = BASE / "results" / "longitudinal_mil" / "22_patient_burden_trajectory_monitoring.csv"
OUT = BASE / "results" / "longitudinal_mil"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(LONG)
traj = pd.read_csv(TRAJ)

for c in ["volume_bl_state", "volume_fu_state", "relative_volume_change"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["topology_class"] = df["topology_class"].astype(str).str.upper()
df["lesion_type"] = df["lesion_type"].astype(str)

if "target_lesion" not in df.columns:
    raise ValueError("target_lesion column not found.")

df["target_lesion_bool"] = (
    df["target_lesion"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "t", "yes", "y"])
)

whole = traj.set_index("patient_id")

def to_int01(x):
    """Safely convert binary values, including NaN, to 0/1."""
    try:
        if pd.isna(x):
            return 0
        return int(float(x))
    except Exception:
        return 0

def compute_subset_state(g):
    n_total = len(g)
    if n_total == 0:
        return {
            "n_lesions": 0,
            "n_disappearing": 0,
            "n_unchanged": 0,
            "n_merging": 0,
            "n_newlyappearing": 0,
            "matched_burden_bl": np.nan,
            "matched_burden_fu": np.nan,
            "matched_relative_burden_change": np.nan,
            "mixed_response": np.nan,
            "incident_or_progression": np.nan,
            "monitoring_state": "no_target_lesions",
        }

    topo = g["topology_class"].value_counts().to_dict()
    n_dis = int(topo.get("DISAPPEARING", 0))
    n_unch = int(topo.get("UNCHANGED", 0))
    n_merge = int(topo.get("MERGING", 0))
    n_new = int(topo.get("NEWLYAPPEARING", 0))

    matched = g[g["topology_class"].isin(["UNCHANGED", "DISAPPEARING"])].copy()
    bl = matched["volume_bl_state"].sum()
    fu = matched["volume_fu_state"].sum()
    rel = (fu - bl) / bl if bl > 0 else np.nan

    has_dis = n_dis > 0
    has_active_or_new = (n_unch + n_merge + n_new) > 0
    mixed = int(has_dis and has_active_or_new)

    incident_or_progression = int(
        (n_new > 0) or
        (np.isfinite(rel) and rel >= 0.20)
    )

    if n_new > 0:
        state = "incident_new_lesion_state"
    elif np.isfinite(rel) and rel >= 0.20:
        state = "matched_burden_progression_state"
    elif np.isfinite(rel) and rel <= -0.30:
        if mixed == 1:
            state = "mixed_regression_state"
        else:
            state = "matched_burden_regression_state"
    elif mixed == 1:
        state = "mixed_stable_state"
    else:
        state = "stable_burden_state"

    return {
        "n_lesions": n_total,
        "n_disappearing": n_dis,
        "n_unchanged": n_unch,
        "n_merging": n_merge,
        "n_newlyappearing": n_new,
        "matched_burden_bl": bl,
        "matched_burden_fu": fu,
        "matched_relative_burden_change": rel,
        "mixed_response": mixed,
        "incident_or_progression": incident_or_progression,
        "monitoring_state": state,
    }

records = []

for pid, g in df.groupby("patient_id"):
    target_g = g[g["target_lesion_bool"]].copy()
    nontarget_g = g[~g["target_lesion_bool"]].copy()

    target = compute_subset_state(target_g)
    nontarget = compute_subset_state(nontarget_g)

    if pid not in whole.index:
        continue

    w = whole.loc[pid]

    has_targets = target["n_lesions"] > 0

    target_state = target["monitoring_state"]
    whole_state = w["monitoring_state"]

    state_discordant = bool(has_targets and target_state != whole_state)

    whole_incident = to_int01(w["incident_or_progression"])
    target_incident = to_int01(target["incident_or_progression"])
    nontarget_incident = to_int01(nontarget["incident_or_progression"])

    whole_mixed = to_int01(w["mixed_response"])
    target_mixed = to_int01(target["mixed_response"])

    whole_new = to_int01(w["n_newlyappearing"])
    target_new = to_int01(target["n_newlyappearing"])

    hidden_wholebody_incident_or_progression = bool(
        has_targets and
        whole_incident == 1 and
        target_incident == 0
    )

    missed_wholebody_mixed_response = bool(
        has_targets and
        whole_mixed == 1 and
        target_mixed == 0
    )

    missed_new_lesion_signal = bool(
        has_targets and
        whole_new > 0 and
        target_new == 0
    )

    missed_non_target_progression_signal = bool(
        has_targets and
        nontarget_incident == 1 and
        target_incident == 0
    )

    records.append({
        "patient_id": pid,

        "has_target_lesions": has_targets,
        "n_target_lesions": target["n_lesions"],
        "n_non_target_lesions": nontarget["n_lesions"],
        "n_wholebody_lesions": int(w["n_lesions"]),

        "target_monitoring_state": target_state,
        "wholebody_monitoring_state": whole_state,

        "target_mixed_response": target["mixed_response"],
        "wholebody_mixed_response": int(w["mixed_response"]),

        "target_incident_or_progression": target["incident_or_progression"],
        "wholebody_incident_or_progression": int(w["incident_or_progression"]),

        "target_matched_relative_burden_change": target["matched_relative_burden_change"],
        "wholebody_matched_relative_burden_change": w["matched_relative_burden_change"],

        "target_n_newlyappearing": target["n_newlyappearing"],
        "wholebody_n_newlyappearing": int(w["n_newlyappearing"]),

        "non_target_incident_or_progression": nontarget["incident_or_progression"],
        "non_target_mixed_response": nontarget["mixed_response"],

        "state_discordant": state_discordant,
        "hidden_wholebody_incident_or_progression": hidden_wholebody_incident_or_progression,
        "missed_wholebody_mixed_response": missed_wholebody_mixed_response,
        "missed_new_lesion_signal": missed_new_lesion_signal,
        "missed_non_target_progression_signal": missed_non_target_progression_signal,
    })

res = pd.DataFrame(records)
out_csv = OUT / "25_target_vs_wholebody_discordance.csv"
res.to_csv(out_csv, index=False)

valid = res[res["has_target_lesions"]].copy()

def rate_ci(series, n_boot=5000, seed=2026):
    x = series.astype(float).values
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(x, size=len(x), replace=True)
        boots.append(sample.mean())
    boots = np.asarray(boots)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

rate_rows = []
for col in [
    "state_discordant",
    "hidden_wholebody_incident_or_progression",
    "missed_wholebody_mixed_response",
    "missed_new_lesion_signal",
    "missed_non_target_progression_signal",
]:
    mean, lo, hi = rate_ci(valid[col])
    rate_rows.append({
        "metric": col,
        "n_valid_patients": len(valid),
        "n_cases": int(valid[col].sum()),
        "rate_percent": 100 * mean,
        "ci_low_percent": 100 * lo,
        "ci_high_percent": 100 * hi,
    })

rates = pd.DataFrame(rate_rows)
rates.to_csv(OUT / "25_target_vs_wholebody_discordance_rates.csv", index=False)

state_crosstab = pd.crosstab(
    valid["target_monitoring_state"],
    valid["wholebody_monitoring_state"],
    dropna=False
)
state_crosstab.to_csv(OUT / "25_target_vs_wholebody_state_crosstab.csv")

binary_crosstab = pd.crosstab(
    valid["target_incident_or_progression"],
    valid["wholebody_incident_or_progression"],
    rownames=["target_incident_or_progression"],
    colnames=["wholebody_incident_or_progression"],
    dropna=False
)
binary_crosstab.to_csv(OUT / "25_target_vs_wholebody_incident_progression_crosstab.csv")

mixed_crosstab = pd.crosstab(
    valid["target_mixed_response"],
    valid["wholebody_mixed_response"],
    rownames=["target_mixed_response"],
    colnames=["wholebody_mixed_response"],
    dropna=False
)
mixed_crosstab.to_csv(OUT / "25_target_vs_wholebody_mixed_response_crosstab.csv")

summary = []
summary.append("=" * 110)
summary.append("Target-lesion-restricted vs whole-body longitudinal response discordance")
summary.append("=" * 110)
summary.append("")
summary.append(f"Patients total: {len(res)}")
summary.append(f"Patients with at least one target lesion: {len(valid)}")
summary.append(f"Patients without target lesions: {len(res) - len(valid)}")
summary.append("")
summary.append("Discordance rates among patients with target lesions:")
summary.append(rates.to_string(index=False))
summary.append("")
summary.append("Target vs whole-body monitoring state crosstab:")
summary.append(state_crosstab.to_string())
summary.append("")
summary.append("Target vs whole-body incident/progression crosstab:")
summary.append(binary_crosstab.to_string())
summary.append("")
summary.append("Target vs whole-body mixed-response crosstab:")
summary.append(mixed_crosstab.to_string())
summary.append("")
summary.append("Important manuscript wording:")
summary.append("- This is a target-lesion-restricted volumetric surrogate, not a full RECIST 1.1 implementation.")
summary.append("- The analysis quantifies information loss when monitoring is restricted to target-annotated lesions.")
summary.append("- Whole-body states use all annotated lesions and separate matched burden, new lesions, and merging events.")
summary.append("- Hidden incident/progression means whole-body incident/progression is present while the target-only surrogate is negative.")
summary.append("")
summary.append(f"Saved: {out_csv}")
summary.append("=" * 110)

summary_path = OUT / "25_target_vs_wholebody_discordance_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
