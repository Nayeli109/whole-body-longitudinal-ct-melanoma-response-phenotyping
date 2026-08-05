from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

INFILE = ROOT / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"
OUTDIR = ROOT / "results" / "sensitivity"
FIGDIR = ROOT / "figures" / "supplementary"

OUTDIR.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INFILE)

def detect_col(candidates, required=True, contains_all=None, contains_any=None):
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}

    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]

    if contains_all or contains_any:
        for c in cols:
            lc = c.lower()
            ok_all = all(x in lc for x in (contains_all or []))
            ok_any = True if not contains_any else any(x in lc for x in contains_any)
            if ok_all and ok_any:
                return c

    if required:
        print("\nAvailable columns:")
        for c in cols:
            print(" -", c)
        raise ValueError(f"Could not detect required column from candidates={candidates}")
    return None

patient_col = detect_col(
    ["patient_id", "patient", "case_id", "case", "subject_id"],
    contains_any=["patient", "case", "subject"]
)

topology_col = detect_col(
    ["topology", "topology_class", "lesion_topology", "longitudinal_topology", "class"],
    contains_any=["topology"]
)

target_col = detect_col(
    ["target", "is_target", "target_lesion", "is_target_lesion", "target_flag"],
    required=False,
    contains_any=["target"]
)

bl_vol_col = detect_col(
    ["volume_bl", "volume_baseline", "baseline_volume", "baseline_volume_mm3",
     "volume_bl_mm3", "vol_bl", "bl_volume", "bl_volume_mm3"],
    contains_all=["vol"],
    contains_any=["bl", "baseline"]
)

fu_vol_col = detect_col(
    ["volume_fu", "volume_followup", "followup_volume", "follow_up_volume",
     "followup_volume_mm3", "volume_fu_mm3", "vol_fu", "fu_volume", "fu_volume_mm3"],
    contains_all=["vol"],
    contains_any=["fu", "follow"]
)

if target_col is None:
    raise ValueError("Target-lesion column was not detected. Please inspect column names.")

print("Detected columns")
print("patient_col :", patient_col)
print("topology_col:", topology_col)
print("target_col  :", target_col)
print("bl_vol_col  :", bl_vol_col)
print("fu_vol_col  :", fu_vol_col)

def normalize_topology(x):
    s = str(x).strip().upper()
    s = s.replace(" ", "_").replace("-", "_")
    aliases = {
        "NEWLY_APPEARING": "NEWLYAPPEARING",
        "NEW_APPEARING": "NEWLYAPPEARING",
        "NEW": "NEWLYAPPEARING",
        "DISAPPEARED": "DISAPPEARING",
        "DISAPPEAR": "DISAPPEARING",
        "UNCHANGED": "UNCHANGED",
        "PERSISTENT": "UNCHANGED",
        "MERGED": "MERGING",
        "MERGE": "MERGING",
    }
    return aliases.get(s, s)

def as_bool_target(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float) > 0

    values = s.astype(str).str.strip().str.lower()
    return values.isin([
        "1", "true", "t", "yes", "y",
        "target", "target lesion", "target_lesion",
        "annotated_target", "selected"
    ])

work = df.copy()
work["_topology_norm"] = work[topology_col].apply(normalize_topology)
work["_is_target"] = as_bool_target(work[target_col])

work[bl_vol_col] = pd.to_numeric(work[bl_vol_col], errors="coerce").fillna(0.0)
work[fu_vol_col] = pd.to_numeric(work[fu_vol_col], errors="coerce").fillna(0.0)

EPS = 1e-8
work["_rel_change"] = (work[fu_vol_col] - work[bl_vol_col]) / (work[bl_vol_col] + EPS)
work["_rel_change"] = work["_rel_change"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

def add_phenotypes(frame, dec_thr, inc_thr):
    out = frame.copy()
    phen = []

    for _, row in out.iterrows():
        topo = row["_topology_norm"]
        r = row["_rel_change"]

        if topo == "DISAPPEARING":
            phen.append("resolved_disappearing")
        elif topo == "NEWLYAPPEARING":
            phen.append("new_lesion")
        elif topo == "MERGING":
            phen.append("merging")
        else:
            if r <= -dec_thr:
                phen.append("persistent_decreasing")
            elif r >= inc_thr:
                phen.append("persistent_increasing")
            else:
                phen.append("persistent_stable")

    out["_phenotype_sens"] = phen
    return out

def summarize_patient(g, dec_thr, inc_thr):
    phen = g["_phenotype_sens"]
    topo = g["_topology_norm"]

    any_new = bool((phen == "new_lesion").any())
    any_disappearing = bool((phen == "resolved_disappearing").any())
    any_non_disappearing = bool((phen != "resolved_disappearing").any())

    any_decreasing_or_resolved = bool(phen.isin(["resolved_disappearing", "persistent_decreasing"]).any())
    any_progressive_lesion = bool(phen.isin(["persistent_increasing", "new_lesion"]).any())

    mixed_response = any_disappearing and any_non_disappearing

    matched_mask = ~topo.isin(["NEWLYAPPEARING", "MERGING"])
    b_bl = float(g.loc[matched_mask, bl_vol_col].sum())
    b_fu = float(g.loc[matched_mask, fu_vol_col].sum())
    burden_change = (b_fu - b_bl) / (b_bl + EPS)

    matched_progression = burden_change >= inc_thr
    matched_regression = burden_change <= -dec_thr
    incident_progression = any_new or matched_progression or any_progressive_lesion

    if any_new:
        state = "incident_new_lesion_state"
    elif mixed_response and (matched_regression or any_decreasing_or_resolved):
        state = "mixed_regression_state"
    elif matched_progression:
        state = "matched_burden_progression_state"
    elif matched_regression:
        state = "matched_burden_regression_state"
    elif mixed_response:
        state = "mixed_stable_state"
    else:
        state = "stable_burden_state"

    return pd.Series({
        "state": state,
        "mixed_response": mixed_response,
        "incident_progression": incident_progression,
        "any_new": any_new,
        "matched_progression": matched_progression,
        "any_progressive_lesion": any_progressive_lesion,
        "matched_burden_change": burden_change,
        "n_lesions": len(g),
    })

def compute_metrics(dec_thr, inc_thr):
    d = add_phenotypes(work, dec_thr, inc_thr)

    wb = (
        d.groupby(patient_col, group_keys=False)
        .apply(lambda g: summarize_patient(g, dec_thr, inc_thr))
        .reset_index()
        .rename(columns={
            "state": "wb_state",
            "mixed_response": "wb_mixed_response",
            "incident_progression": "wb_incident_progression",
            "any_new": "wb_any_new",
        })
    )

    target_df = d[d["_is_target"]].copy()
    target = (
        target_df.groupby(patient_col, group_keys=False)
        .apply(lambda g: summarize_patient(g, dec_thr, inc_thr))
        .reset_index()
        .rename(columns={
            "state": "target_state",
            "mixed_response": "target_mixed_response",
            "incident_progression": "target_incident_progression",
            "any_new": "target_any_new",
        })
    )

    eval_df = wb.merge(target, on=patient_col, how="inner")

    non_target = d[~d["_is_target"]].copy()
    nt_prog = (
        non_target.groupby(patient_col)["_phenotype_sens"]
        .apply(lambda x: bool(pd.Series(x).isin(["persistent_increasing", "new_lesion"]).any()))
        .rename("non_target_progression_signal")
        .reset_index()
    )
    eval_df = eval_df.merge(nt_prog, on=patient_col, how="left")
    eval_df["non_target_progression_signal"] = eval_df["non_target_progression_signal"].fillna(False)

    n = len(eval_df)

    eval_df["state_discordant"] = eval_df["target_state"] != eval_df["wb_state"]
    eval_df["hidden_incident_progression"] = (~eval_df["target_incident_progression"]) & (eval_df["wb_incident_progression"])
    eval_df["missed_mixed_response"] = (~eval_df["target_mixed_response"]) & (eval_df["wb_mixed_response"])
    eval_df["missed_new_lesion_signal"] = (~eval_df["target_any_new"]) & (eval_df["wb_any_new"])
    eval_df["missed_non_target_progression_signal"] = (~eval_df["target_incident_progression"]) & (eval_df["non_target_progression_signal"])

    return {
        "decrease_threshold": dec_thr,
        "increase_threshold": inc_thr,
        "n_target_evaluable": n,
        "state_discordance_rate": eval_df["state_discordant"].mean(),
        "hidden_incident_progression_rate": eval_df["hidden_incident_progression"].mean(),
        "missed_mixed_response_rate": eval_df["missed_mixed_response"].mean(),
        "missed_new_lesion_signal_rate": eval_df["missed_new_lesion_signal"].mean(),
        "missed_non_target_progression_signal_rate": eval_df["missed_non_target_progression_signal"].mean(),
        "state_discordance_n": int(eval_df["state_discordant"].sum()),
        "hidden_incident_progression_n": int(eval_df["hidden_incident_progression"].sum()),
        "missed_mixed_response_n": int(eval_df["missed_mixed_response"].sum()),
        "missed_new_lesion_signal_n": int(eval_df["missed_new_lesion_signal"].sum()),
        "missed_non_target_progression_signal_n": int(eval_df["missed_non_target_progression_signal"].sum()),
    }

decrease_thresholds = [0.10, 0.20, 0.30, 0.40]
increase_thresholds = [0.10, 0.20, 0.30, 0.40]

rows = []
for dec_thr in decrease_thresholds:
    for inc_thr in increase_thresholds:
        rows.append(compute_metrics(dec_thr, inc_thr))

res = pd.DataFrame(rows)
res.to_csv(OUTDIR / "33_threshold_sensitivity_information_loss.csv", index=False)

canonical = res[(res["decrease_threshold"] == 0.30) & (res["increase_threshold"] == 0.20)]
print("\nCanonical threshold row (-30%, +20%):")
print(canonical.to_string(index=False))

print("\nSensitivity summary:")
for col in [
    "state_discordance_rate",
    "hidden_incident_progression_rate",
    "missed_mixed_response_rate",
    "missed_new_lesion_signal_rate",
    "missed_non_target_progression_signal_rate",
]:
    print(f"{col}: min={res[col].min():.3f}, median={res[col].median():.3f}, max={res[col].max():.3f}")

# Figure S4
pivot = res.pivot(
    index="decrease_threshold",
    columns="increase_threshold",
    values="state_discordance_rate"
)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

ax = axes[0]
im = ax.imshow(pivot.values * 100, aspect="auto", origin="lower", cmap="Blues")
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([f"+{int(x*100)}%" for x in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([f"-{int(x*100)}%" for x in pivot.index])
ax.set_xlabel("Persistent-increase threshold")
ax.set_ylabel("Persistent-decrease threshold")
ax.set_title("A. State discordance across thresholds")

for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i, j]*100:.1f}%", ha="center", va="center", fontsize=9)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Discordance rate (%)")

ax = axes[1]
canonical_pairs = pd.DataFrame({
    "scenario": [
        "-10/+10",
        "-20/+20",
        "-30/+20\nprimary",
        "-30/+30",
        "-40/+20",
        "-40/+40"
    ],
    "decrease_threshold": [0.10, 0.20, 0.30, 0.30, 0.40, 0.40],
    "increase_threshold": [0.10, 0.20, 0.20, 0.30, 0.20, 0.40],
})

plot_df = canonical_pairs.merge(res, on=["decrease_threshold", "increase_threshold"], how="left")

metrics = [
    ("state_discordance_rate", "State discordance"),
    ("missed_mixed_response_rate", "Missed mixed response"),
    ("missed_new_lesion_signal_rate", "Missed new-lesion signal"),
]

x = np.arange(len(plot_df))
width = 0.25

for k, (metric, label) in enumerate(metrics):
    ax.bar(x + (k - 1) * width, plot_df[metric] * 100, width, label=label)

ax.set_xticks(x)
ax.set_xticklabels(plot_df["scenario"], fontsize=8)
ax.set_ylabel("Rate (%)")
ax.set_title("B. Key information-loss rates")
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, max(60, (plot_df[[m[0] for m in metrics]].max().max() * 100) + 10))

fig.suptitle("Threshold sensitivity of target-lesion information loss", fontsize=13, fontweight="bold")
fig.tight_layout()

fig.savefig(FIGDIR / "FigureS4_threshold_sensitivity_information_loss.png", dpi=300, bbox_inches="tight")
fig.savefig(FIGDIR / "FigureS4_threshold_sensitivity_information_loss.pdf", bbox_inches="tight")

print("\nSaved:")
print(OUTDIR / "33_threshold_sensitivity_information_loss.csv")
print(FIGDIR / "FigureS4_threshold_sensitivity_information_loss.png")
print(FIGDIR / "FigureS4_threshold_sensitivity_information_loss.pdf")
