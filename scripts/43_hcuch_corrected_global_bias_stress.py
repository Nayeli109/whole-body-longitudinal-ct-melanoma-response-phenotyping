#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE = Path(".")

LESION_PATH = (
    BASE
    / "results/validation/recist_like_internal"
    / "27_lesion_recist_like_diameters.csv"
)

PATIENT_PATH = (
    BASE
    / "results/validation/recist_like_internal"
    / "27_patient_recist_like_internal_response.csv"
)

HCUCH_METRICS_PATH = (
    BASE
    / "results/external_validation/hcuch_recist"
    / "40_hcuch_corrected_agreement_metrics.csv"
)

HCUCH_BOOT_PATH = (
    BASE
    / "results/external_validation/hcuch_recist"
    / "40_hcuch_corrected_cluster_bootstrap_replicates.csv"
)

OUTDIR = (
    BASE
    / "results/validation/hcuch_bias_corrected_global_stress"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# HELPERS
# ============================================================

def as_bool(s):
    return (
        s.astype(str)
        .str.lower()
        .isin(["true", "1", "t", "yes", "y"])
    )


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def recist_reduced_state(cls):
    if cls == "PD":
        return "PD_like"

    if cls in ["CR", "PR"]:
        return "PR_like"

    if cls == "SD":
        return "SD_like"

    return "not_evaluable"


def classify_recist_like(
    sum_bl,
    sum_fu,
    any_new,
    selected_n,
):
    """
    Exact classification logic from script 27.
    """

    if (
        selected_n == 0
        or not np.isfinite(sum_bl)
        or sum_bl <= 0
    ):
        return "not_evaluable"

    absolute_change = sum_fu - sum_bl
    relative_change = absolute_change / sum_bl

    if any_new:
        return "PD"

    if sum_fu <= 0:
        return "CR"

    if relative_change <= -0.30:
        return "PR"

    if (
        relative_change >= 0.20
        and absolute_change >= 5.0
    ):
        return "PD"

    return "SD"


def select_recist_targets(g, mode):
    """
    Exact baseline selection rule from script 27.

    IMPORTANT:
    This function is used only to reconstruct the originally
    selected lesions. Selection is then frozen for all bias
    perturbations.
    """

    base = g[
        (
            g["topology_class"]
            != "NEWLYAPPEARING"
        )
        &
        (
            g["diameter_bl_mm"]
            .fillna(0)
            > 0
        )
    ].copy()

    if mode == "annotated_target_capped":
        base = base[
            base["target_lesion_bool"]
        ].copy()

    elif mode == "auto_largest5_capped":
        pass

    else:
        raise ValueError(
            f"Unknown mode: {mode}"
        )

    if len(base) == 0:
        return base

    base = base.sort_values(
        "diameter_bl_mm",
        ascending=False,
    )

    selected_idx = []
    organ_counts = defaultdict(int)

    for idx, r in base.iterrows():

        organ = str(
            r["lesion_type"]
        )

        if organ_counts[organ] >= 2:
            continue

        selected_idx.append(idx)

        organ_counts[organ] += 1

        if len(selected_idx) >= 5:
            break

    return base.loc[
        selected_idx
    ].copy()


def correct_diameters(
    values,
    sources,
    bias_mm,
):
    """
    Correct only mask-derived automated diameter measurements.

    Structural zeros and volume-equivalent fallbacks are not
    modified because the HCUCH agreement audit validated the
    automated axial-diameter extraction component.

    HCUCH error definition:
        error = automated - reference

    Therefore:
        reference-scale sensitivity estimate
        = automated - bias

    Values are clipped at zero.
    """

    values = np.asarray(
        values,
        dtype=float,
    ).copy()

    sources = np.asarray(
        sources,
        dtype=str,
    )

    mask = (
        sources
        == "mask_axial_diameter"
    )

    before = values.copy()

    values[mask] = np.maximum(
        values[mask] - bias_mm,
        0.0,
    )

    clipped = (
        mask
        & (before > 0)
        & (values <= 0)
    )

    return values, clipped


# ============================================================
# LOAD DATA
# ============================================================

lesion = pd.read_csv(
    LESION_PATH,
)

patient = pd.read_csv(
    PATIENT_PATH,
)

hcuch_metrics = pd.read_csv(
    HCUCH_METRICS_PATH,
)

hcuch_boot = pd.read_csv(
    HCUCH_BOOT_PATH,
)


# ============================================================
# NORMALIZE LESION TABLE
# ============================================================

lesion["patient_id"] = (
    lesion["patient_id"]
    .astype(str)
)

lesion["topology_class"] = (
    lesion["topology_class"]
    .astype(str)
    .str.upper()
)

lesion["target_lesion_bool"] = (
    as_bool(
        lesion["target_lesion"]
    )
)

for c in [
    "diameter_bl_mm",
    "diameter_fu_mm",
]:
    lesion[c] = pd.to_numeric(
        lesion[c],
        errors="coerce",
    )

patient["patient_id"] = (
    patient["patient_id"]
    .astype(str)
)


# ============================================================
# HCUCH POINT ESTIMATES
# ============================================================

def get_hcuch_metric(name):
    row = hcuch_metrics[
        hcuch_metrics["metric"] == name
    ]

    if len(row) != 1:
        raise ValueError(
            f"Expected exactly one HCUCH metric row "
            f"for {name}; found {len(row)}"
        )

    return float(
        row["estimate"].iloc[0]
    )


BIAS_POINT = get_hcuch_metric(
    "mean_bias_mm"
)

LOA_LOW = get_hcuch_metric(
    "bland_altman_loa_low_mm"
)

LOA_HIGH = get_hcuch_metric(
    "bland_altman_loa_high_mm"
)


assert abs(
    BIAS_POINT - 2.677608
) < 1e-6

assert abs(
    LOA_LOW - (-14.266303)
) < 1e-6

assert abs(
    LOA_HIGH - 19.621519
) < 1e-6


boot_full = hcuch_boot[
    hcuch_boot["stratum"] == "full"
].copy()

assert len(boot_full) == 5000

boot_bias = pd.to_numeric(
    boot_full["mean_bias_mm"],
    errors="coerce",
).dropna().to_numpy(float)

assert len(boot_bias) == 5000

# Corrected HCUCH bootstrap legitimately crosses zero.
# Negative bias replicates must be propagated without truncation.
assert int((boot_bias < 0).sum()) == 147


# ============================================================
# RECONSTRUCT ORIGINAL FIXED TARGET SETS
# ============================================================

records = []

for mode in [
    "annotated_target_capped",
    "auto_largest5_capped",
]:

    p_mode = patient[
        patient["selection_mode"] == mode
    ].copy()

    assert (
        p_mode["patient_id"].nunique()
        == len(p_mode)
    )

    for _, prow in p_mode.iterrows():

        pid = str(
            prow["patient_id"]
        )

        g = lesion[
            lesion["patient_id"] == pid
        ].copy()

        if len(g) == 0:
            raise ValueError(
                f"No lesion rows for patient {pid}"
            )

        selected = select_recist_targets(
            g,
            mode,
        )

        selected_n = len(selected)

        # ----------------------------------------------------
        # Exact original reconstruction
        # ----------------------------------------------------

        sum_bl = (
            float(
                selected[
                    "diameter_bl_mm"
                ].sum()
            )
            if selected_n
            else np.nan
        )

        sum_fu = (
            float(
                selected[
                    "diameter_fu_mm"
                ].sum()
            )
            if selected_n
            else np.nan
        )

        any_new = bool(
            (
                g["topology_class"]
                == "NEWLYAPPEARING"
            ).any()
        )

        cls_target_only = (
            classify_recist_like(
                sum_bl,
                sum_fu,
                False,
                selected_n,
            )
        )

        cls_with_new = (
            classify_recist_like(
                sum_bl,
                sum_fu,
                any_new,
                selected_n,
            )
        )

        # Compare sums against script 27.
        expected_bl = safe_float(
            prow[
                "sum_diameter_bl_mm"
            ]
        )

        expected_fu = safe_float(
            prow[
                "sum_diameter_fu_mm"
            ]
        )

        if np.isfinite(expected_bl):
            assert np.isclose(
                sum_bl,
                expected_bl,
                rtol=0,
                atol=1e-8,
            )
        else:
            assert not np.isfinite(
                sum_bl
            )

        if np.isfinite(expected_fu):
            assert np.isclose(
                sum_fu,
                expected_fu,
                rtol=0,
                atol=1e-8,
            )
        else:
            assert not np.isfinite(
                sum_fu
            )

        assert (
            cls_target_only
            ==
            str(
                prow[
                    "target_diameter_only_class"
                ]
            )
        )

        assert (
            cls_with_new
            ==
            str(
                prow[
                    "recist_like_class_with_new_lesions"
                ]
            )
        )

        whole_state = str(
            prow[
                "wholebody_reduced_state"
            ]
        )

        # Original reduced states.
        target_red_orig = (
            recist_reduced_state(
                cls_target_only
            )
        )

        new_red_orig = (
            recist_reduced_state(
                cls_with_new
            )
        )

        orig_disc_target = bool(
            target_red_orig
            != whole_state
            and
            target_red_orig
            != "not_evaluable"
        )

        orig_disc_new = bool(
            new_red_orig
            != whole_state
            and
            new_red_orig
            != "not_evaluable"
        )

        assert (
            orig_disc_target
            ==
            bool(
                prow[
                    "target_diameter_only_state_discordant"
                ]
            )
        )

        assert (
            orig_disc_new
            ==
            bool(
                prow[
                    "recist_state_discordant_with_new"
                ]
            )
        )

        records.append({
            "patient_id": pid,
            "selection_mode": mode,
            "split": str(
                prow["split"]
            ),
            "selected_n": selected_n,
            "any_new": any_new,
            "wholebody_reduced_state":
                whole_state,

            "orig_target_class":
                cls_target_only,
            "orig_with_new_class":
                cls_with_new,

            "orig_target_reduced":
                target_red_orig,
            "orig_with_new_reduced":
                new_red_orig,

            "orig_target_discordant":
                orig_disc_target,
            "orig_with_new_discordant":
                orig_disc_new,

            "bl_values":
                selected[
                    "diameter_bl_mm"
                ].to_numpy(
                    dtype=float,
                    copy=True,
                ),

            "fu_values":
                selected[
                    "diameter_fu_mm"
                ].to_numpy(
                    dtype=float,
                    copy=True,
                ),

            "bl_sources":
                selected[
                    "diameter_bl_source"
                ].astype(str)
                .to_numpy(
                    copy=True,
                ),

            "fu_sources":
                selected[
                    "diameter_fu_source"
                ].astype(str)
                .to_numpy(
                    copy=True,
                ),
        })


# ============================================================
# HARD ORIGINAL CHECKS
# ============================================================

rec_df = pd.DataFrame([
    {
        "selection_mode":
            r["selection_mode"],
        "split":
            r["split"],
        "orig_target_class":
            r["orig_target_class"],
        "orig_with_new_class":
            r["orig_with_new_class"],
        "orig_target_discordant":
            r["orig_target_discordant"],
        "orig_with_new_discordant":
            r["orig_with_new_discordant"],
    }
    for r in records
])


ann = rec_df[
    rec_df["selection_mode"]
    == "annotated_target_capped"
]

ann_eval_new = ann[
    ann["orig_with_new_class"]
    != "not_evaluable"
]

ann_eval_target = ann[
    ann["orig_target_class"]
    != "not_evaluable"
]

assert len(ann_eval_new) == 285
assert len(ann_eval_target) == 285

assert int(
    ann_eval_new[
        "orig_with_new_discordant"
    ].sum()
) == 170

assert int(
    ann_eval_target[
        "orig_target_discordant"
    ].sum()
) == 194


# ============================================================
# APPLY ONE BIAS VALUE
# ============================================================

def evaluate_bias(
    bias_mm,
    scenario,
):
    rows = []

    for r in records:

        bl_corr, bl_clipped = (
            correct_diameters(
                r["bl_values"],
                r["bl_sources"],
                bias_mm,
            )
        )

        fu_corr, fu_clipped = (
            correct_diameters(
                r["fu_values"],
                r["fu_sources"],
                bias_mm,
            )
        )

        selected_n = int(
            r["selected_n"]
        )

        sum_bl = (
            float(
                np.nansum(
                    bl_corr
                )
            )
            if selected_n
            else np.nan
        )

        sum_fu = (
            float(
                np.nansum(
                    fu_corr
                )
            )
            if selected_n
            else np.nan
        )

        target_cls = (
            classify_recist_like(
                sum_bl,
                sum_fu,
                False,
                selected_n,
            )
        )

        new_cls = (
            classify_recist_like(
                sum_bl,
                sum_fu,
                r["any_new"],
                selected_n,
            )
        )

        target_red = (
            recist_reduced_state(
                target_cls
            )
        )

        new_red = (
            recist_reduced_state(
                new_cls
            )
        )

        target_eval = (
            target_red
            != "not_evaluable"
        )

        new_eval = (
            new_red
            != "not_evaluable"
        )

        target_disc = bool(
            target_eval
            and
            target_red
            != r[
                "wholebody_reduced_state"
            ]
        )

        new_disc = bool(
            new_eval
            and
            new_red
            != r[
                "wholebody_reduced_state"
            ]
        )

        rel_change = (
            (
                sum_fu - sum_bl
            )
            / sum_bl
            if (
                np.isfinite(sum_bl)
                and sum_bl > 0
                and np.isfinite(sum_fu)
            )
            else np.nan
        )

        rows.append({
            "scenario": scenario,
            "bias_mm": bias_mm,
            "patient_id":
                r["patient_id"],
            "selection_mode":
                r["selection_mode"],
            "split":
                r["split"],
            "selected_n":
                selected_n,

            "corrected_sum_bl_mm":
                sum_bl,
            "corrected_sum_fu_mm":
                sum_fu,
            "corrected_relative_change":
                rel_change,

            "n_bl_mask_clipped_to_zero":
                int(
                    np.sum(
                        bl_clipped
                    )
                ),
            "n_fu_mask_clipped_to_zero":
                int(
                    np.sum(
                        fu_clipped
                    )
                ),

            "orig_target_class":
                r[
                    "orig_target_class"
                ],
            "corrected_target_class":
                target_cls,

            "orig_with_new_class":
                r[
                    "orig_with_new_class"
                ],
            "corrected_with_new_class":
                new_cls,

            "orig_target_discordant":
                r[
                    "orig_target_discordant"
                ],
            "corrected_target_discordant":
                target_disc,

            "orig_with_new_discordant":
                r[
                    "orig_with_new_discordant"
                ],
            "corrected_with_new_discordant":
                new_disc,

            "target_class_changed":
                (
                    target_cls
                    != r[
                        "orig_target_class"
                    ]
                ),

            "with_new_class_changed":
                (
                    new_cls
                    != r[
                        "orig_with_new_class"
                    ]
                ),

            "target_became_not_evaluable":
                (
                    r[
                        "orig_target_class"
                    ]
                    != "not_evaluable"
                    and
                    target_cls
                    == "not_evaluable"
                ),

            "with_new_became_not_evaluable":
                (
                    r[
                        "orig_with_new_class"
                    ]
                    != "not_evaluable"
                    and
                    new_cls
                    == "not_evaluable"
                ),
        })

    return pd.DataFrame(
        rows
    )


# ============================================================
# POINT-BIAS PROPAGATION
# ============================================================

point_df = evaluate_bias(
    BIAS_POINT,
    "hcuch_mean_bias",
)


# ============================================================
# SUMMARY FUNCTION
# ============================================================

def summarize_scenario(
    df,
    subset,
    mode,
    endpoint,
):

    if subset == "full":
        g = df[
            df["selection_mode"]
            == mode
        ].copy()

    else:
        g = df[
            (
                df["selection_mode"]
                == mode
            )
            &
            (
                df["split"]
                == subset
            )
        ].copy()

    if endpoint == "with_new":

        orig_class_col = (
            "orig_with_new_class"
        )

        corr_class_col = (
            "corrected_with_new_class"
        )

        orig_disc_col = (
            "orig_with_new_discordant"
        )

        corr_disc_col = (
            "corrected_with_new_discordant"
        )

        changed_col = (
            "with_new_class_changed"
        )

        ne_col = (
            "with_new_became_not_evaluable"
        )

    elif endpoint == "target_only":

        orig_class_col = (
            "orig_target_class"
        )

        corr_class_col = (
            "corrected_target_class"
        )

        orig_disc_col = (
            "orig_target_discordant"
        )

        corr_disc_col = (
            "corrected_target_discordant"
        )

        changed_col = (
            "target_class_changed"
        )

        ne_col = (
            "target_became_not_evaluable"
        )

    else:
        raise ValueError(endpoint)

    orig_eval = (
        g[orig_class_col]
        != "not_evaluable"
    )

    corr_eval = (
        g[corr_class_col]
        != "not_evaluable"
    )

    common_eval = (
        orig_eval
        & corr_eval
    )

    n_orig_eval = int(
        orig_eval.sum()
    )

    n_corr_eval = int(
        corr_eval.sum()
    )

    n_common = int(
        common_eval.sum()
    )

    orig_disc_n = int(
        g.loc[
            orig_eval,
            orig_disc_col,
        ].sum()
    )

    corr_disc_n = int(
        g.loc[
            corr_eval,
            corr_disc_col,
        ].sum()
    )

    orig_common_disc_n = int(
        g.loc[
            common_eval,
            orig_disc_col,
        ].sum()
    )

    corr_common_disc_n = int(
        g.loc[
            common_eval,
            corr_disc_col,
        ].sum()
    )

    return {
        "subset": subset,
        "selection_mode": mode,
        "endpoint": endpoint,

        "n_rows": len(g),

        "original_evaluable_n":
            n_orig_eval,
        "corrected_evaluable_n":
            n_corr_eval,
        "common_evaluable_n":
            n_common,

        "became_not_evaluable_n":
            int(
                g[ne_col].sum()
            ),

        "class_changed_n":
            int(
                g[changed_col].sum()
            ),

        "class_changed_rate_all_rows":
            float(
                g[changed_col].mean()
            ),

        "original_discordant_n":
            orig_disc_n,
        "original_discordance_rate":
            (
                orig_disc_n
                / n_orig_eval
                if n_orig_eval
                else np.nan
            ),

        "corrected_discordant_n":
            corr_disc_n,
        "corrected_discordance_rate":
            (
                corr_disc_n
                / n_corr_eval
                if n_corr_eval
                else np.nan
            ),

        "discordance_rate_difference":
            (
                (
                    corr_disc_n
                    / n_corr_eval
                )
                -
                (
                    orig_disc_n
                    / n_orig_eval
                )
                if (
                    n_orig_eval
                    and n_corr_eval
                )
                else np.nan
            ),

        "original_common_discordance_rate":
            (
                orig_common_disc_n
                / n_common
                if n_common
                else np.nan
            ),

        "corrected_common_discordance_rate":
            (
                corr_common_disc_n
                / n_common
                if n_common
                else np.nan
            ),

        "common_evaluable_discordance_difference":
            (
                (
                    corr_common_disc_n
                    - orig_common_disc_n
                )
                / n_common
                if n_common
                else np.nan
            ),

        "bl_mask_clipped_to_zero_total":
            int(
                g[
                    "n_bl_mask_clipped_to_zero"
                ].sum()
            ),

        "fu_mask_clipped_to_zero_total":
            int(
                g[
                    "n_fu_mask_clipped_to_zero"
                ].sum()
            ),
    }


# ============================================================
# POINT SUMMARY
# ============================================================

point_summary_rows = []

for mode in [
    "annotated_target_capped",
    "auto_largest5_capped",
]:
    for subset in [
        "full",
        "development",
        "locked_test",
    ]:
        for endpoint in [
            "with_new",
            "target_only",
        ]:
            row = summarize_scenario(
                point_df,
                subset,
                mode,
                endpoint,
            )

            row["bias_mm"] = (
                BIAS_POINT
            )

            point_summary_rows.append(
                row
            )

point_summary = pd.DataFrame(
    point_summary_rows
)


# ============================================================
# BOOTSTRAP PROPAGATION
# ============================================================

bootstrap_rows = []

print(
    "=" * 110
)

print(
    "CORRECTED HCUCH GLOBAL ADDITIVE-BIAS STRESS TEST"
)

print(
    "=" * 110
)

print(
    f"HCUCH mean bias: "
    f"{BIAS_POINT:.6f} mm"
)

print(
    f"HCUCH LoA: "
    f"{LOA_LOW:.6f} to "
    f"{LOA_HIGH:.6f} mm"
)

print(
    f"Bias bootstrap replicates: "
    f"{len(boot_bias)}"
)

print(
    "\nOriginal annotated-target comparator "
    "successfully reconstructed:"
)

print(
    "  with new lesions: 170/285"
)

print(
    "  target diameter only: 194/285"
)

print(
    "\nRunning bias-bootstrap propagation..."
)


for b_idx, bias_mm in enumerate(
    boot_bias
):

    pert = evaluate_bias(
        float(bias_mm),
        f"bootstrap_{b_idx}",
    )

    for mode in [
        "annotated_target_capped",
        "auto_largest5_capped",
    ]:

        for subset in [
            "full",
            "development",
            "locked_test",
        ]:

            for endpoint in [
                "with_new",
                "target_only",
            ]:

                s = summarize_scenario(
                    pert,
                    subset,
                    mode,
                    endpoint,
                )

                bootstrap_rows.append({
                    "bootstrap_index":
                        b_idx,
                    "bias_mm":
                        float(
                            bias_mm
                        ),
                    **s,
                })

    if (
        b_idx == 0
        or
        (b_idx + 1) % 500 == 0
    ):
        print(
            f"Completed "
            f"{b_idx + 1}/"
            f"{len(boot_bias)}",
            flush=True,
        )


boot_summary = pd.DataFrame(
    bootstrap_rows
)


# ============================================================
# BOOTSTRAP DISTRIBUTION SUMMARY
# ============================================================

distribution_rows = []

group_cols = [
    "selection_mode",
    "subset",
    "endpoint",
]

metrics_to_summarize = [
    "corrected_evaluable_n",
    "became_not_evaluable_n",
    "class_changed_n",
    "class_changed_rate_all_rows",
    "corrected_discordance_rate",
    "discordance_rate_difference",
    "corrected_common_discordance_rate",
    "common_evaluable_discordance_difference",
    "bl_mask_clipped_to_zero_total",
    "fu_mask_clipped_to_zero_total",
]

for keys, g in boot_summary.groupby(
    group_cols
):

    mode, subset, endpoint = keys

    for metric in metrics_to_summarize:

        x = pd.to_numeric(
            g[metric],
            errors="coerce",
        ).dropna().to_numpy(float)

        distribution_rows.append({
            "selection_mode":
                mode,
            "subset":
                subset,
            "endpoint":
                endpoint,
            "metric":
                metric,
            "bootstrap_valid_n":
                len(x),
            "bootstrap_mean":
                float(
                    np.mean(x)
                ),
            "bootstrap_median":
                float(
                    np.median(x)
                ),
            "bootstrap_q025":
                float(
                    np.quantile(
                        x,
                        0.025,
                    )
                ),
            "bootstrap_q975":
                float(
                    np.quantile(
                        x,
                        0.975,
                    )
                ),
            "bootstrap_min":
                float(
                    np.min(x)
                ),
            "bootstrap_max":
                float(
                    np.max(x)
                ),
        })


distribution_summary = pd.DataFrame(
    distribution_rows
)


# ============================================================
# OPTIONAL CORRELATED LoA STRESS TESTS
# ============================================================

# These are NOT confidence limits for the mean bias.
# They are deterministic correlated-error stress scenarios
# applying the LoA value uniformly to all mask-derived
# measurements.

loa_low_df = evaluate_bias(
    LOA_LOW,
    "loa_low_correlated_stress",
)

loa_high_df = evaluate_bias(
    LOA_HIGH,
    "loa_high_correlated_stress",
)

loa_rows = []

for scenario_df, label, bval in [
    (
        loa_low_df,
        "loa_low_correlated_stress",
        LOA_LOW,
    ),
    (
        loa_high_df,
        "loa_high_correlated_stress",
        LOA_HIGH,
    ),
]:

    for mode in [
        "annotated_target_capped",
        "auto_largest5_capped",
    ]:

        for subset in [
            "full",
            "development",
            "locked_test",
        ]:

            for endpoint in [
                "with_new",
                "target_only",
            ]:

                s = summarize_scenario(
                    scenario_df,
                    subset,
                    mode,
                    endpoint,
                )

                loa_rows.append({
                    "scenario":
                        label,
                    "bias_mm":
                        bval,
                    **s,
                })


loa_summary = pd.DataFrame(
    loa_rows
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

point_patient_path = (
    OUTDIR
    / "43_corrected_global_point_bias_patient_level.csv"
)

point_summary_path = (
    OUTDIR
    / "43_corrected_global_point_bias_summary.csv"
)

boot_path = (
    OUTDIR
    / "43_corrected_global_bias_bootstrap_propagation.csv"
)

boot_dist_path = (
    OUTDIR
    / "43_corrected_global_bias_bootstrap_distribution_summary.csv"
)

loa_path = (
    OUTDIR
    / "38_loa_correlated_stress_summary.csv"
)

config_path = (
    OUTDIR
    / "43_corrected_global_bias_stress_config.json"
)

txt_path = (
    OUTDIR
    / "43_corrected_global_bias_stress_summary.txt"
)


point_df.to_csv(
    point_patient_path,
    index=False,
)

point_summary.to_csv(
    point_summary_path,
    index=False,
)

boot_summary.to_csv(
    boot_path,
    index=False,
)

distribution_summary.to_csv(
    boot_dist_path,
    index=False,
)

loa_summary.to_csv(
    loa_path,
    index=False,
)


config = {
    "analysis":
        "Corrected HCUCH global additive-bias stress test",
    "hcuch_error_definition":
        "automated_minus_reference",
    "point_mean_bias_mm":
        BIAS_POINT,
    "bland_altman_loa_low_mm":
        LOA_LOW,
    "bland_altman_loa_high_mm":
        LOA_HIGH,
    "bootstrap_bias_replicates":
        int(len(boot_bias)),
    "primary_correction":
        "max(mask_axial_diameter_mm - bias_mm, 0)",
    "fixed_target_selection":
        True,
    "selection_guardrail":
        (
            "Lesion identities selected by the original "
            "RECIST-like comparator are held fixed. "
            "Bias correction does not trigger target "
            "re-selection."
        ),
    "corrected_sources":
        [
            "mask_axial_diameter"
        ],
    "uncorrected_sources":
        [
            "volume_equivalent_fallback_after_mask",
            "zero_newlyappearing_baseline",
            "zero_disappearing_followup",
        ],
    "bootstrap_interpretation":
        (
            "Corrected patient-cluster bootstrap uncertainty in the "
            "estimated mean HCUCH additive bias is propagated "
            "through the internal fixed-selection comparator."
        ),
    "loa_guardrail":
        (
            "Bland-Altman LoA scenarios are deterministic "
            "correlated-error stress tests only; they are not "
            "confidence intervals for mean bias."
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
# HUMAN-READABLE PRIMARY SUMMARY
# ============================================================

primary = point_summary[
    point_summary[
        "selection_mode"
    ]
    == "annotated_target_capped"
].copy()


with open(
    txt_path,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "Corrected HCUCH global additive-bias stress-test audit\n"
    )

    f.write(
        "=" * 76 + "\n\n"
    )

    f.write(
        "HCUCH error definition: "
        "automated - reference\n"
    )

    f.write(
        f"Mean bias: "
        f"+{BIAS_POINT:.6f} mm\n"
    )

    f.write(
        f"Bland-Altman LoA: "
        f"{LOA_LOW:.6f} to "
        f"{LOA_HIGH:.6f} mm\n"
    )

    f.write(
        f"Patient-cluster bootstrap bias replicates: "
        f"{len(boot_bias)}\n\n"
    )

    f.write(
        "Primary sensitivity transformation:\n"
        "d* = max(d_auto - bias, 0) for "
        "mask_axial_diameter measurements only.\n"
        "Structural zeros and volume-derived fallback "
        "diameters are left unchanged.\n"
        "Originally selected lesion identities remain fixed.\n\n"
    )

    for _, r in primary.iterrows():

        f.write(
            f"[{r['subset'].upper()} | "
            f"{r['endpoint']}]\n"
        )

        f.write(
            f"Original evaluable: "
            f"{int(r['original_evaluable_n'])}\n"
        )

        f.write(
            f"Corrected evaluable: "
            f"{int(r['corrected_evaluable_n'])}\n"
        )

        f.write(
            f"Became not evaluable: "
            f"{int(r['became_not_evaluable_n'])}\n"
        )

        f.write(
            f"Class changed: "
            f"{int(r['class_changed_n'])}/"
            f"{int(r['n_rows'])}\n"
        )

        f.write(
            "Original discordance rate: "
            f"{r['original_discordance_rate']:.6f}\n"
        )

        f.write(
            "Corrected discordance rate: "
            f"{r['corrected_discordance_rate']:.6f}\n"
        )

        f.write(
            "Difference: "
            f"{r['discordance_rate_difference']:.6f}\n"
        )

        f.write(
            "Common-evaluable discordance difference: "
            f"{r['common_evaluable_discordance_difference']:.6f}\n"
        )

        f.write(
            "BL selected mask diameters clipped to zero: "
            f"{int(r['bl_mask_clipped_to_zero_total'])}\n"
        )

        f.write(
            "FU selected mask diameters clipped to zero: "
            f"{int(r['fu_mask_clipped_to_zero_total'])}\n\n"
        )


# ============================================================
# PRINT PRIMARY RESULTS
# ============================================================

print(
    "\n" + "=" * 110
)

print(
    "POINT-BIAS SUMMARY — ANNOTATED TARGETS"
)

print(
    "=" * 110
)

print(
    primary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nSaved:"
)

for p in [
    point_patient_path,
    point_summary_path,
    boot_path,
    boot_dist_path,
    loa_path,
    config_path,
    txt_path,
]:
    print(p)
