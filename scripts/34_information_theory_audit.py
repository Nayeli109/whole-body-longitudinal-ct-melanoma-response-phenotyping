#!/usr/bin/env python3

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(".")
MASTER = BASE / "results/validation/locked_holdout/26_target_discordance_with_locked_split.csv"

OUTDIR = BASE / "results/information_theory"
OUTDIR.mkdir(parents=True, exist_ok=True)

SEED = 2026
N_BOOT = 5000

TARGET_COL = "target_monitoring_state"
WHOLEBODY_COL = "wholebody_monitoring_state"

# Union of nominal states across both representations.
STATE_ALPHABET = [
    "incident_new_lesion_state",
    "matched_burden_progression_state",
    "matched_burden_regression_state",
    "mixed_regression_state",
    "mixed_stable_state",
    "stable_burden_state",
]


# ============================================================
# INFORMATION-THEORETIC HELPERS
# ============================================================

def entropy_bits(values):
    s = pd.Series(values).dropna()
    if len(s) == 0:
        return np.nan

    p = s.value_counts(normalize=True).to_numpy(dtype=float)
    return float(-(p * np.log2(p)).sum())


def conditional_entropy_bits(w, t):
    """
    H(W | T), in bits.
    """
    tmp = pd.DataFrame({"W": w, "T": t}).dropna()
    if len(tmp) == 0:
        return np.nan

    n = len(tmp)
    h = 0.0

    for _, g in tmp.groupby("T", sort=False):
        weight = len(g) / n
        h += weight * entropy_bits(g["W"])

    return float(h)


def compute_metrics(df):
    t = df[TARGET_COL].astype(str)
    w = df[WHOLEBODY_COL].astype(str)

    n = len(df)

    h_w = entropy_bits(w)
    h_t = entropy_bits(t)
    h_w_given_t = conditional_entropy_bits(w, t)

    mutual_information = h_w - h_w_given_t

    # Guard against tiny floating-point negatives.
    if mutual_information < 0 and abs(mutual_information) < 1e-12:
        mutual_information = 0.0

    if h_w > 0:
        retention_ratio = mutual_information / h_w
        residual_fraction = h_w_given_t / h_w
    else:
        retention_ratio = np.nan
        residual_fraction = np.nan

    if h_w > 0 and h_t > 0:
        # Geometric normalization:
        # I(T;W) / sqrt[H(T) H(W)]
        nmi_geometric = mutual_information / math.sqrt(h_t * h_w)
    else:
        nmi_geometric = np.nan

    kappa = cohen_kappa_score(
        t,
        w,
        labels=STATE_ALPHABET,
        weights=None,
    )

    discordance_rate = float((t != w).mean())

    return {
        "n": int(n),
        "H_W_bits": float(h_w),
        "H_T_bits": float(h_t),
        "H_W_given_T_bits": float(h_w_given_t),
        "mutual_information_bits": float(mutual_information),
        "information_retention_ratio": float(retention_ratio),
        "normalized_residual_wholebody_uncertainty": float(residual_fraction),
        "NMI_geometric": float(nmi_geometric),
        "cohen_kappa_unweighted": float(kappa),
        "state_discordance_rate": float(discordance_rate),
    }


# ============================================================
# BOOTSTRAP
# ============================================================

BOOT_METRICS = [
    "H_W_bits",
    "H_T_bits",
    "H_W_given_T_bits",
    "mutual_information_bits",
    "information_retention_ratio",
    "normalized_residual_wholebody_uncertainty",
    "NMI_geometric",
    "cohen_kappa_unweighted",
    "state_discordance_rate",
]


def patient_bootstrap(df, n_boot=N_BOOT, seed=SEED):
    """
    One row = one patient, so resampling rows with replacement is
    patient-level bootstrap.
    """
    rng = np.random.default_rng(seed)
    n = len(df)

    records = []

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = df.iloc[idx]

        m = compute_metrics(boot)
        m["bootstrap_index"] = b
        records.append(m)

    return pd.DataFrame(records)


def percentile_ci(values, alpha=0.05):
    x = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()

    if len(x) == 0:
        return np.nan, np.nan, 0

    low = np.quantile(x, alpha / 2)
    high = np.quantile(x, 1 - alpha / 2)

    return float(low), float(high), int(len(x))


# ============================================================
# LOAD AND AUDIT MASTER FILE
# ============================================================

df = pd.read_csv(MASTER)

assert len(df) == 298, f"Expected 298 rows, found {len(df)}"
assert df["patient_id"].nunique() == 298, "patient_id is not unique"
assert df["patient_id"].duplicated().sum() == 0, "Duplicate patient IDs detected"

# Primary estimand population:
# patients with at least one evaluable target lesion.
ev = df[df["has_target_lesions"] == True].copy()

assert len(ev) == 285, f"Expected 285 target-evaluable patients, found {len(ev)}"

subsets = {
    "full": ev,
    "development": ev[ev["split"] == "development"].copy(),
    "locked_test": ev[ev["split"] == "locked_test"].copy(),
}

assert len(subsets["development"]) == 200
assert len(subsets["locked_test"]) == 85


# ============================================================
# POINT ESTIMATES + BOOTSTRAP
# ============================================================

summary_rows = []
all_boot = []

for subset_name, sub in subsets.items():

    print("\n" + "=" * 110)
    print(subset_name.upper())
    print("=" * 110)

    point = compute_metrics(sub)

    print("\nPoint estimates:")
    for k, v in point.items():
        if k == "n":
            print(f"{k:48s}: {v}")
        else:
            print(f"{k:48s}: {v:.6f}")

    print(f"\nRunning {N_BOOT} patient-level bootstrap resamples...")

    # Offset seed by subset to retain deterministic but independent streams.
    subset_seed = {
        "full": SEED,
        "development": SEED + 1,
        "locked_test": SEED + 2,
    }[subset_name]

    boot = patient_bootstrap(
        sub,
        n_boot=N_BOOT,
        seed=subset_seed,
    )

    boot.insert(0, "subset", subset_name)
    all_boot.append(boot)

    for metric in BOOT_METRICS:
        low, high, n_valid = percentile_ci(boot[metric])

        summary_rows.append({
            "subset": subset_name,
            "n": point["n"],
            "metric": metric,
            "estimate": point[metric],
            "ci95_low": low,
            "ci95_high": high,
            "bootstrap_valid_n": n_valid,
            "bootstrap_resamples_requested": N_BOOT,
        })


# ============================================================
# SAVE OUTPUTS
# ============================================================

summary = pd.DataFrame(summary_rows)
boot_all = pd.concat(all_boot, ignore_index=True)

summary_csv = OUTDIR / "34_information_theory_metrics_with_bootstrap_ci.csv"
boot_csv = OUTDIR / "34_information_theory_bootstrap_replicates.csv"

summary.to_csv(summary_csv, index=False)
boot_all.to_csv(boot_csv, index=False)


# ============================================================
# SAVE CROSSTABS FOR AUDITABILITY
# ============================================================

for subset_name, sub in subsets.items():
    ct = pd.crosstab(
        sub[TARGET_COL],
        sub[WHOLEBODY_COL],
    )

    ct = ct.reindex(
        index=STATE_ALPHABET,
        columns=STATE_ALPHABET,
        fill_value=0,
    )

    ct.to_csv(
        OUTDIR / f"34_{subset_name}_target_vs_wholebody_state_crosstab_union_alphabet.csv"
    )


# ============================================================
# SAVE STATE DEFINITIONS / CONFIG
# ============================================================

config = {
    "master_file": str(MASTER),
    "primary_population": "patients with has_target_lesions == True",
    "n_full": len(subsets["full"]),
    "n_development": len(subsets["development"]),
    "n_locked_test": len(subsets["locked_test"]),
    "target_variable": TARGET_COL,
    "wholebody_reference_variable": WHOLEBODY_COL,
    "state_alphabet": STATE_ALPHABET,
    "bootstrap_unit": "patient",
    "bootstrap_resamples": N_BOOT,
    "bootstrap_seeds": {
        "full": SEED,
        "development": SEED + 1,
        "locked_test": SEED + 2,
    },
    "entropy_log_base": 2,
    "information_retention_definition": "I(T;W) / H(W)",
    "residual_uncertainty_definition": "H(W|T) / H(W)",
    "nmi_definition": "I(T;W) / sqrt(H(T) * H(W))",
    "kappa": "Cohen unweighted kappa over union of nominal state labels",
    "interpretation_guardrail": (
        "Information-theoretic quantities describe retention of the discrete "
        "whole-body monitoring-state representation under the target-restricted "
        "representation. They do not quantify total clinical information loss."
    ),
}

with open(
    OUTDIR / "34_information_theory_analysis_config.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(config, f, indent=2)


# ============================================================
# HUMAN-READABLE SUMMARY
# ============================================================

txt_path = OUTDIR / "34_information_theory_summary.txt"

with open(txt_path, "w", encoding="utf-8") as f:

    f.write("Target-restricted vs whole-body state information audit\n")
    f.write("=" * 72 + "\n\n")

    f.write(
        "Interpretation guardrail:\n"
        "These metrics quantify information retained about the discrete "
        "whole-body monitoring-state representation after observing the "
        "target-lesion-restricted state. They do not quantify all clinical "
        "information contained in CT or RECIST assessment.\n\n"
    )

    for subset_name, sub in subsets.items():
        point = compute_metrics(sub)

        f.write(f"[{subset_name.upper()}]\n")
        f.write(f"N = {point['n']}\n")

        for metric in BOOT_METRICS:
            row = summary[
                (summary["subset"] == subset_name)
                & (summary["metric"] == metric)
            ].iloc[0]

            f.write(
                f"{metric}: "
                f"{row['estimate']:.6f} "
                f"(95% bootstrap CI "
                f"{row['ci95_low']:.6f} to "
                f"{row['ci95_high']:.6f})\n"
            )

        f.write("\n")


print("\n" + "=" * 110)
print("FINAL SUMMARY TABLE")
print("=" * 110)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nSaved:")
print(summary_csv)
print(boot_csv)
print(txt_path)
print(OUTDIR / "34_information_theory_analysis_config.json")
