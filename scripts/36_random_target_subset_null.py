#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(".")

LONG = (
    BASE
    / "results/longitudinal"
    / "17_longitudinal_lesion_response_matrix.csv"
)

TRAJ = (
    BASE
    / "results/longitudinal_mil"
    / "22_patient_burden_trajectory_monitoring.csv"
)

MASTER = (
    BASE
    / "results/validation/locked_holdout"
    / "26_target_discordance_with_locked_split.csv"
)

INFO34 = (
    BASE
    / "results/information_theory"
    / "34_information_theory_metrics_with_bootstrap_ci.csv"
)

OUTDIR = BASE / "results/random_subset_null"
OUTDIR.mkdir(parents=True, exist_ok=True)

N_PERM = 10000
SEED = 20260921

STATE_ALPHABET = [
    "incident_new_lesion_state",
    "matched_burden_progression_state",
    "matched_burden_regression_state",
    "mixed_regression_state",
    "mixed_stable_state",
    "stable_burden_state",
]

STATE_TO_CODE = {
    state: i
    for i, state in enumerate(STATE_ALPHABET)
}

N_STATES = len(STATE_ALPHABET)


# ============================================================
# HELPERS
# ============================================================

def as_bool(s):
    return (
        s.astype(str)
        .str.lower()
        .isin(["true", "1", "t", "yes", "y"])
    )


def compute_subset_state_arrays(topology, volume_bl, volume_fu):
    """
    Exact state logic used by script 25, applied to an arbitrary
    lesion subset.

    The random-selection pool is restricted to baseline-observable
    lesions, so NEWLYAPPEARING lesions should not enter randomized
    target subsets.
    """

    topology = np.asarray(topology, dtype=str)
    volume_bl = np.asarray(volume_bl, dtype=float)
    volume_fu = np.asarray(volume_fu, dtype=float)

    n_total = len(topology)

    if n_total == 0:
        return "no_target_lesions"

    n_dis = int(np.sum(topology == "DISAPPEARING"))
    n_unch = int(np.sum(topology == "UNCHANGED"))
    n_merge = int(np.sum(topology == "MERGING"))
    n_new = int(np.sum(topology == "NEWLYAPPEARING"))

    matched = np.isin(
        topology,
        ["UNCHANGED", "DISAPPEARING"],
    )

    # pandas.DataFrame.sum() in script 25 skips NaN;
    # np.nansum reproduces that behavior.
    bl = float(np.nansum(volume_bl[matched]))
    fu = float(np.nansum(volume_fu[matched]))

    rel = (
        (fu - bl) / bl
        if bl > 0
        else np.nan
    )

    has_dis = n_dis > 0
    has_active_or_new = (
        n_unch + n_merge + n_new
    ) > 0

    mixed = int(
        has_dis
        and has_active_or_new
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

    return state


# ============================================================
# INFORMATION-THEORY METRICS
# ============================================================

def information_metrics(t_codes, w_codes):
    """
    Information-theoretic comparison of target-restricted state T
    against whole-body state W.

    All logarithms use base 2, so entropy and mutual information
    are reported in bits.
    """

    t_codes = np.asarray(t_codes, dtype=int)
    w_codes = np.asarray(w_codes, dtype=int)

    n = len(t_codes)

    joint_counts = np.bincount(
        t_codes * N_STATES + w_codes,
        minlength=N_STATES * N_STATES,
    ).reshape(N_STATES, N_STATES)

    p_joint = joint_counts / n
    p_t = p_joint.sum(axis=1)
    p_w = p_joint.sum(axis=0)

    nz_w = p_w > 0
    h_w = float(
        -np.sum(
            p_w[nz_w] * np.log2(p_w[nz_w])
        )
    )

    nz_t = p_t > 0
    h_t = float(
        -np.sum(
            p_t[nz_t] * np.log2(p_t[nz_t])
        )
    )

    mi = 0.0

    for i in range(N_STATES):
        for j in range(N_STATES):

            p_ij = p_joint[i, j]

            if p_ij <= 0:
                continue

            mi += p_ij * np.log2(
                p_ij / (p_t[i] * p_w[j])
            )

    mi = float(mi)

    h_w_given_t = float(h_w - mi)

    retention = (
        float(mi / h_w)
        if h_w > 0
        else np.nan
    )

    residual = (
        float(h_w_given_t / h_w)
        if h_w > 0
        else np.nan
    )

    return {
        "H_W_bits": h_w,
        "H_T_bits": h_t,
        "mutual_information_bits": mi,
        "H_W_given_T_bits": h_w_given_t,
        "information_retention_ratio": retention,
        "normalized_residual_wholebody_uncertainty": residual,
    }


def state_codes(states):
    states = np.asarray(states, dtype=str)

    unknown = sorted(
        set(states) - set(STATE_ALPHABET)
    )

    if unknown:
        raise ValueError(
            f"Unknown monitoring states: {unknown}"
        )

    return np.asarray(
        [STATE_TO_CODE[x] for x in states],
        dtype=int,
    )


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(LONG)
traj = pd.read_csv(TRAJ)
master = pd.read_csv(MASTER)
info34 = pd.read_csv(INFO34)

df["patient_id"] = df["patient_id"].astype(str)
traj["patient_id"] = traj["patient_id"].astype(str)
master["patient_id"] = master["patient_id"].astype(str)

df["target_bool"] = as_bool(df["target_lesion"])
df["baseline_bool"] = as_bool(df["baseline_present"])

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
        errors="coerce",
    )

master_target_bool = as_bool(
    master["has_target_lesions"]
)

master_ev = (
    master.loc[master_target_bool]
    .copy()
    .reset_index(drop=True)
)

assert len(df) == 4439
assert df["patient_id"].nunique() == 298

assert len(master_ev) == 285
assert master_ev["patient_id"].nunique() == 285

# Confirm temporal eligibility identity.
nonnew = (
    df["topology_class"]
    != "NEWLYAPPEARING"
)

assert (
    df["baseline_bool"] == nonnew
).all()

assert not (
    df["target_bool"]
    & ~df["baseline_bool"]
).any()


# ============================================================
# PREPARE PATIENT-LEVEL STRUCTURES
# ============================================================

traj_index = traj.set_index("patient_id")

patient_records = []
observed_target_states = []
wholebody_states = []

reconstruction_rows = []

for _, row in master_ev.iterrows():

    pid = str(row["patient_id"])

    g = df[df["patient_id"] == pid].copy()

    if len(g) == 0:
        raise ValueError(
            f"No lesion rows found for patient {pid}"
        )

    target_g = g[g["target_bool"]].copy()

    pool_g = g[g["baseline_bool"]].copy()

    k_i = int(len(target_g))

    if k_i < 1:
        raise ValueError(
            f"Target-evaluable patient {pid} has k_i={k_i}"
        )

    if len(pool_g) < k_i:
        raise ValueError(
            f"Patient {pid}: baseline pool "
            f"{len(pool_g)} < k_i={k_i}"
        )

    observed_state = compute_subset_state_arrays(
        target_g["topology_class"],
        target_g["volume_bl_state"],
        target_g["volume_fu_state"],
    )

    if pid not in traj_index.index:
        raise ValueError(
            f"Patient {pid} missing from trajectory table"
        )

    whole_state = str(
        traj_index.loc[
            pid,
            "monitoring_state"
        ]
    )

    # Exact reconstruction against master outputs.
    expected_target = str(
        row["target_monitoring_state"]
    )

    expected_whole = str(
        row["wholebody_monitoring_state"]
    )

    if observed_state != expected_target:
        raise AssertionError(
            f"Target-state reconstruction mismatch "
            f"for {pid}: "
            f"{observed_state} != {expected_target}"
        )

    if whole_state != expected_whole:
        raise AssertionError(
            f"Whole-body-state mismatch "
            f"for {pid}: "
            f"{whole_state} != {expected_whole}"
        )

    patient_records.append({
        "patient_id": pid,
        "split": str(row["split"]),
        "k_targets": k_i,
        "pool_size": int(len(pool_g)),
        "pool_topology": (
            pool_g["topology_class"]
            .to_numpy(copy=True)
        ),
        "pool_bl": (
            pool_g["volume_bl_state"]
            .to_numpy(
                dtype=float,
                copy=True,
            )
        ),
        "pool_fu": (
            pool_g["volume_fu_state"]
            .to_numpy(
                dtype=float,
                copy=True,
            )
        ),
    })

    observed_target_states.append(
        observed_state
    )

    wholebody_states.append(
        whole_state
    )

    reconstruction_rows.append({
        "patient_id": pid,
        "split": str(row["split"]),
        "k_targets": k_i,
        "baseline_eligible_pool_size": int(len(pool_g)),
        "observed_target_state": observed_state,
        "wholebody_state": whole_state,
        "state_discordant": (
            observed_state != whole_state
        ),
    })


# ============================================================
# OBSERVED METRICS
# ============================================================

observed_target_codes = state_codes(
    observed_target_states
)

wholebody_codes = state_codes(
    wholebody_states
)

splits = np.asarray(
    [x["split"] for x in patient_records],
    dtype=str,
)

subset_masks = {
    "full": np.ones(
        len(patient_records),
        dtype=bool,
    ),
    "development": (
        splits == "development"
    ),
    "locked_test": (
        splits == "locked_test"
    ),
}

expected_n = {
    "full": 285,
    "development": 200,
    "locked_test": 85,
}

observed = {}

for subset_name, mask in subset_masks.items():

    t = observed_target_codes[mask]
    w = wholebody_codes[mask]

    d = float(np.mean(t != w))

    info = information_metrics(t, w)

    observed[subset_name] = {
        "n": int(mask.sum()),
        "state_discordance_rate": d,
        **info,
    }

    assert int(mask.sum()) == expected_n[subset_name]


# ============================================================
# HARD REPRODUCIBILITY CHECKS
# ============================================================

assert abs(
    observed["full"]["state_discordance_rate"]
    - (151 / 285)
) < 1e-12

ref_retention = float(
    info34[
        (info34["subset"] == "full")
        & (
            info34["metric"]
            == "information_retention_ratio"
        )
    ]["estimate"].iloc[0]
)

assert abs(
    observed["full"]["information_retention_ratio"]
    - ref_retention
) < 1e-12

assert abs(
    observed["full"]["information_retention_ratio"]
    - 0.341934
) < 1e-6


print("=" * 110)
print("RANDOM TARGET-SUBSET NULL CONTROL")
print("=" * 110)

print("\nObserved analysis successfully reconstructed.")

for subset_name in [
    "full",
    "development",
    "locked_test",
]:
    m = observed[subset_name]

    print(
        f"\n[{subset_name.upper()}] "
        f"N={m['n']}"
    )

    print(
        "State discordance: "
        f"{m['state_discordance_rate']:.6f}"
    )

    print(
        "H(W): "
        f"{m['H_W_bits']:.6f} bits"
    )

    print(
        "I(T;W): "
        f"{m['mutual_information_bits']:.6f} bits"
    )

    print(
        "H(W|T): "
        f"{m['H_W_given_T_bits']:.6f} bits"
    )

    print(
        "Information retention: "
        f"{m['information_retention_ratio']:.6f}"
    )


# ============================================================
# RANDOM-SUBSET NULL
# ============================================================

rng = np.random.default_rng(SEED)

permutation_rows = []

print(
    f"\nRunning {N_PERM} random-subset permutations..."
)

for b in range(N_PERM):

    random_states = []

    for rec in patient_records:

        m_i = rec["pool_size"]
        k_i = rec["k_targets"]

        selected = rng.choice(
            m_i,
            size=k_i,
            replace=False,
        )

        random_state = compute_subset_state_arrays(
            rec["pool_topology"][selected],
            rec["pool_bl"][selected],
            rec["pool_fu"][selected],
        )

        random_states.append(
            random_state
        )

    random_codes = state_codes(
        random_states
    )

    for subset_name, mask in subset_masks.items():

        t = random_codes[mask]
        w = wholebody_codes[mask]

        discordance = float(
            np.mean(t != w)
        )

        info = information_metrics(
            t,
            w,
        )

        permutation_rows.append({
            "permutation": b,
            "subset": subset_name,
            "n": int(mask.sum()),
            "state_discordance_rate": discordance,
            "H_W_bits": info["H_W_bits"],
            "H_T_bits": info["H_T_bits"],
            "mutual_information_bits": (
                info["mutual_information_bits"]
            ),
            "H_W_given_T_bits": (
                info["H_W_given_T_bits"]
            ),
            "information_retention_ratio": (
                info["information_retention_ratio"]
            ),
            "normalized_residual_wholebody_uncertainty": (
                info[
                    "normalized_residual_wholebody_uncertainty"
                ]
            ),
        })

    if (b + 1) % 100 == 0:
        print(
            f"Completed {b + 1}/{N_PERM} permutations",
            flush=True,
        )


null_df = pd.DataFrame(
    permutation_rows
)


# ============================================================
# EMPIRICAL INFERENCE
# ============================================================

summary_rows = []

for subset_name in [
    "full",
    "development",
    "locked_test",
]:

    sub = null_df[
        null_df["subset"] == subset_name
    ].copy()

    # ----------------------------------------
    # Discordance:
    # Alternative = observed targets produce
    # MORE discordance than random subsets.
    # ----------------------------------------

    obs_d = observed[
        subset_name
    ]["state_discordance_rate"]

    null_d = sub[
        "state_discordance_rate"
    ].to_numpy(dtype=float)

    extreme_d = int(
        np.sum(null_d >= obs_d)
    )

    p_d = (
        1 + extreme_d
    ) / (
        N_PERM + 1
    )

    summary_rows.append({
        "subset": subset_name,
        "statistic": "state_discordance_rate",
        "alternative": (
            "observed_greater_than_random"
        ),
        "observed": obs_d,
        "null_mean": float(np.mean(null_d)),
        "null_median": float(np.median(null_d)),
        "null_sd": float(
            np.std(null_d, ddof=1)
        ),
        "null_q025": float(
            np.quantile(null_d, 0.025)
        ),
        "null_q975": float(
            np.quantile(null_d, 0.975)
        ),
        "observed_minus_null_mean": float(
            obs_d - np.mean(null_d)
        ),
        "null_percentile_of_observed": float(
            np.mean(null_d <= obs_d)
        ),
        "extreme_permutations": extreme_d,
        "n_permutations": N_PERM,
        "empirical_p_directional": p_d,
    })

    # ----------------------------------------
    # Information retention:
    # Alternative = observed targets retain
    # LESS whole-body state information than
    # random subsets of identical size.
    # ----------------------------------------

    obs_r = observed[
        subset_name
    ]["information_retention_ratio"]

    null_r = sub[
        "information_retention_ratio"
    ].to_numpy(dtype=float)

    extreme_r = int(
        np.sum(null_r <= obs_r)
    )

    p_r = (
        1 + extreme_r
    ) / (
        N_PERM + 1
    )

    summary_rows.append({
        "subset": subset_name,
        "statistic": "information_retention_ratio",
        "alternative": (
            "observed_less_than_random"
        ),
        "observed": obs_r,
        "null_mean": float(np.mean(null_r)),
        "null_median": float(np.median(null_r)),
        "null_sd": float(
            np.std(null_r, ddof=1)
        ),
        "null_q025": float(
            np.quantile(null_r, 0.025)
        ),
        "null_q975": float(
            np.quantile(null_r, 0.975)
        ),
        "observed_minus_null_mean": float(
            obs_r - np.mean(null_r)
        ),
        "null_percentile_of_observed": float(
            np.mean(null_r <= obs_r)
        ),
        "extreme_permutations": extreme_r,
        "n_permutations": N_PERM,
        "empirical_p_directional": p_r,
    })


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

distribution_path = (
    OUTDIR
    / "36_random_target_subset_null_distribution.csv"
)

summary_path = (
    OUTDIR
    / "36_random_target_subset_null_summary.csv"
)

audit_path = (
    OUTDIR
    / "36_patient_target_pool_audit.csv"
)

config_path = (
    OUTDIR
    / "36_random_target_subset_null_config.json"
)

txt_path = (
    OUTDIR
    / "36_random_target_subset_null_summary.txt"
)

null_df.to_csv(
    distribution_path,
    index=False,
)

summary.to_csv(
    summary_path,
    index=False,
)

pd.DataFrame(
    reconstruction_rows
).to_csv(
    audit_path,
    index=False,
)


config = {
    "analysis": (
        "patient-conditioned random target-subset null control"
    ),
    "source_lesion_matrix": str(LONG),
    "wholebody_state_source": str(TRAJ),
    "master_patient_file": str(MASTER),
    "eligible_pool_definition": (
        "baseline_present == True"
    ),
    "eligibility_identity_verified": (
        "baseline_present == True is exactly equivalent "
        "to topology_class != NEWLYAPPEARING"
    ),
    "n_lesion_rows": int(len(df)),
    "n_patients_total": int(
        df["patient_id"].nunique()
    ),
    "n_target_evaluable_patients": int(
        len(patient_records)
    ),
    "n_permutations": N_PERM,
    "seed": SEED,
    "sampling": (
        "within each patient, sample without replacement "
        "exactly k_i lesions from the baseline-observable "
        "pool, where k_i equals the patient's observed "
        "number of target lesions"
    ),
    "primary_statistic_1": (
        "state discordance D^(b)"
    ),
    "primary_statistic_2": (
        "information retention R_info^(b) = I(T^(b);W)/H(W)"
    ),
    "discordance_empirical_p": (
        "(1 + number of null D >= observed D) "
        "/ (B + 1)"
    ),
    "retention_empirical_p": (
        "(1 + number of null R_info <= observed R_info) "
        "/ (B + 1)"
    ),
    "entropy_log_base": 2,
    "null_interval": (
        "2.5th to 97.5th percentiles of the permutation "
        "distribution; this is a null interval, not a "
        "confidence interval"
    ),
    "interpretation_guardrail": (
        "This control tests whether the observed target-lesion "
        "selection loses more whole-body state information than "
        "uniformly random baseline-observable lesion subsets of "
        "identical patient-specific cardinality. It does not "
        "establish clinical superiority of whole-body assessment."
    ),
}

config_path.write_text(
    json.dumps(
        config,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# HUMAN-READABLE SUMMARY
# ============================================================

with open(
    txt_path,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "Random target-subset null control\n"
    )

    f.write(
        "=" * 72 + "\n\n"
    )

    f.write(
        f"Permutations: {N_PERM}\n"
        f"Seed: {SEED}\n"
        f"Target-evaluable patients: "
        f"{len(patient_records)}\n\n"
    )

    f.write(
        "Null construction:\n"
        "For each patient, exactly the observed number k_i "
        "of target lesions was sampled without replacement "
        "from lesions observable at baseline. "
        "NEWLYAPPEARING lesions were therefore ineligible "
        "by construction.\n\n"
    )

    f.write(
        "Interpretation:\n"
        "The null isolates lesion-subset cardinality from "
        "the identity of the lesions selected as targets.\n\n"
    )

    for subset_name in [
        "full",
        "development",
        "locked_test",
    ]:

        f.write(
            f"[{subset_name.upper()}]\n"
        )

        rows = summary[
            summary["subset"] == subset_name
        ]

        for _, r in rows.iterrows():

            f.write(
                f"{r['statistic']}\n"
                f"  observed: "
                f"{r['observed']:.6f}\n"
                f"  null mean: "
                f"{r['null_mean']:.6f}\n"
                f"  null median: "
                f"{r['null_median']:.6f}\n"
                f"  95% null interval: "
                f"{r['null_q025']:.6f} to "
                f"{r['null_q975']:.6f}\n"
                f"  observed - null mean: "
                f"{r['observed_minus_null_mean']:.6f}\n"
                f"  empirical directional p: "
                f"{r['empirical_p_directional']:.6f}\n"
                f"  extreme permutations: "
                f"{int(r['extreme_permutations'])}/"
                f"{N_PERM}\n\n"
            )


print("\n" + "=" * 110)
print("FINAL RANDOM-SUBSET NULL SUMMARY")
print("=" * 110)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nSaved:")
print(distribution_path)
print(summary_path)
print(audit_path)
print(config_path)
print(txt_path)
