from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path.home() / "BSPC_LongitudinalCT_2026"

INPUT = (
    BASE
    / "results"
    / "longitudinal"
    / "17_longitudinal_lesion_response_matrix.csv"
)

OUT = (
    BASE
    / "results"
    / "validation"
    / "mil_endpoint_determinism"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)


def to_bool(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)

    return str(x).strip().lower() in {
        "true", "1", "yes", "y"
    }


def binary_metrics(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan

    bacc = 0.5 * (sens + spec)
    acc = (tp + tn) / len(y)

    # For a binary-valued deterministic score,
    # ROC-AUC equals balanced accuracy.
    return {
        "n": len(y),
        "positive_n": int(y.sum()),
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "binary_score_auroc": bacc,
        "sensitivity": sens,
        "specificity": spec,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


df = pd.read_csv(INPUT)

for c in [
    "baseline_present",
    "followup_present",
    "target_lesion",
]:
    df[c] = df[c].map(to_bool)

df["topology_class"] = (
    df["topology_class"]
    .astype(str)
    .str.upper()
)

for c in [
    "volume_bl_state",
    "volume_fu_state",
]:
    df[c] = pd.to_numeric(
        df[c],
        errors="coerce"
    ).fillna(0.0)


rows = []

for pid, g in df.groupby(
    "patient_id",
    sort=True
):
    topo = g["topology_class"]

    # -------------------------------------------------
    # Ground-truth endpoint definitions from script 19
    # -------------------------------------------------

    has_disappearing = (
        topo == "DISAPPEARING"
    ).any()

    has_other_active = topo.isin([
        "UNCHANGED",
        "MERGING",
        "NEWLYAPPEARING",
    ]).any()

    mixed_true = int(
        has_disappearing
        and has_other_active
    )

    matched = g[
        topo.isin([
            "UNCHANGED",
            "DISAPPEARING",
        ])
    ]

    bl_true = matched[
        "volume_bl_state"
    ].sum()

    fu_true = matched[
        "volume_fu_state"
    ].sum()

    rel_true = (
        (fu_true - bl_true) / bl_true
        if bl_true > 0
        else np.nan
    )

    has_new_true = (
        topo == "NEWLYAPPEARING"
    ).any()

    incident_true = int(
        has_new_true
        or (
            np.isfinite(rel_true)
            and rel_true >= 0.20
        )
    )

    # -------------------------------------------------
    # Deterministic rules using ONLY MIL input features
    # -------------------------------------------------

    # followup_present == False identifies disappearing
    # lesions under the matrix construction.
    has_fu_absent = (
        ~g["followup_present"]
    ).any()

    has_fu_present = (
        g["followup_present"]
    ).any()

    mixed_presence_rule = int(
        has_fu_absent
        and has_fu_present
    )

    # baseline_present == False directly identifies
    # newly appearing lesions.
    has_bl_absent = (
        ~g["baseline_present"]
    ).any()

    incident_new_only_rule = int(
        has_bl_absent
    )

    # Feature-only longitudinal burden heuristic:
    # uses only variables directly supplied to MIL.
    #
    # This is intentionally NOT called an exact
    # reconstruction because MERGING and UNCHANGED
    # cannot necessarily be separated from presence
    # flags alone.
    baseline_rows = g[
        g["baseline_present"]
    ]

    bl_feat = baseline_rows[
        "volume_bl_state"
    ].sum()

    fu_feat = baseline_rows[
        "volume_fu_state"
    ].sum()

    rel_feat = (
        (fu_feat - bl_feat) / bl_feat
        if bl_feat > 0
        else np.nan
    )

    incident_feature_rule = int(
        has_bl_absent
        or (
            np.isfinite(rel_feat)
            and rel_feat >= 0.20
        )
    )

    rows.append({
        "patient_id": pid,

        "mixed_true": mixed_true,
        "mixed_presence_rule": mixed_presence_rule,

        "incident_or_progression_true": incident_true,
        "incident_new_only_rule": incident_new_only_rule,
        "incident_feature_rule": incident_feature_rule,

        "has_new_true": int(has_new_true),
        "has_bl_absent": int(has_bl_absent),
        "has_fu_absent": int(has_fu_absent),
        "has_fu_present": int(has_fu_present),

        "true_matched_relative_burden_change": rel_true,
        "feature_only_relative_burden_change": rel_feat,
    })


audit = pd.DataFrame(rows)

patient_csv = (
    OUT
    / "45_mil_endpoint_determinism_patient_level.csv"
)

audit.to_csv(
    patient_csv,
    index=False
)


comparisons = {
    "mixed_presence_rule": (
        "mixed_true",
        "mixed_presence_rule",
    ),

    "incident_new_only_rule": (
        "incident_or_progression_true",
        "incident_new_only_rule",
    ),

    "incident_feature_rule": (
        "incident_or_progression_true",
        "incident_feature_rule",
    ),
}


metric_rows = []

for name, (truth_col, pred_col) in comparisons.items():
    m = binary_metrics(
        audit[truth_col],
        audit[pred_col],
    )

    metric_rows.append({
        "rule": name,
        **m,
        "exact_match_n": int(
            (
                audit[truth_col]
                == audit[pred_col]
            ).sum()
        ),
        "mismatch_n": int(
            (
                audit[truth_col]
                != audit[pred_col]
            ).sum()
        ),
    })


metrics = pd.DataFrame(metric_rows)

metrics_csv = (
    OUT
    / "45_mil_endpoint_determinism_metrics.csv"
)

metrics.to_csv(
    metrics_csv,
    index=False
)


# Additional decomposition for incident/progression.
inc_pos = audit[
    audit["incident_or_progression_true"] == 1
]

n_inc = len(inc_pos)

n_inc_new = int(
    inc_pos["has_new_true"].sum()
)

n_inc_no_new = int(
    (
        inc_pos["has_new_true"] == 0
    ).sum()
)


summary = []

summary.append("=" * 100)
summary.append("MIL endpoint determinism / circularity audit")
summary.append("=" * 100)

summary.append(
    f"Patients: {len(audit)}"
)

summary.append("")

for _, r in metrics.iterrows():
    summary.append(
        f"{r['rule']}: "
        f"exact={int(r['exact_match_n'])}/{int(r['n'])}, "
        f"mismatch={int(r['mismatch_n'])}, "
        f"accuracy={r['accuracy']:.6f}, "
        f"balanced_accuracy={r['balanced_accuracy']:.6f}, "
        f"binary_score_AUROC={r['binary_score_auroc']:.6f}, "
        f"sensitivity={r['sensitivity']:.6f}, "
        f"specificity={r['specificity']:.6f}"
    )

summary.append("")

summary.append(
    "Incident/progression positive decomposition:"
)

summary.append(
    f"positive patients: {n_inc}"
)

summary.append(
    f"with newly appearing lesion: "
    f"{n_inc_new}/{n_inc} "
    f"({n_inc_new/n_inc:.3%})"
)

summary.append(
    f"without newly appearing lesion: "
    f"{n_inc_no_new}/{n_inc} "
    f"({n_inc_no_new/n_inc:.3%})"
)

summary.append("")

summary.append(
    "NOTE: mixed_presence_rule uses only the "
    "followup_present feature supplied to the MIL."
)

summary.append(
    "NOTE: incident_feature_rule is a feature-only "
    "heuristic, not assumed to reproduce the defining "
    "topology-based rule exactly."
)

summary.append("")

summary.append(f"Saved: {patient_csv}")
summary.append(f"Saved: {metrics_csv}")
summary.append("=" * 100)


summary_path = (
    OUT
    / "45_mil_endpoint_determinism_summary.txt"
)

summary_path.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print(
    "\n".join(summary)
)
