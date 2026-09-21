#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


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

HCUCH_VAL_PATH = (
    BASE
    / "results/external_validation/hcuch_recist"
    / "40_hcuch_corrected_measurement_external_validation.csv"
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
    / "results/validation/hcuch_bias_corrected_support_restricted"
)
OUTDIR.mkdir(parents=True, exist_ok=True)


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def classify_recist_like(sum_bl, sum_fu, any_new, selected_n):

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


def reduced_state(cls):

    if cls == "PD":
        return "PD_like"

    if cls in ["CR", "PR"]:
        return "PR_like"

    if cls == "SD":
        return "SD_like"

    return "not_evaluable"


# ============================================================
# LOAD
# ============================================================

lesion = pd.read_csv(LESION_PATH)
patient = pd.read_csv(PATIENT_PATH)
hcuch = pd.read_csv(HCUCH_VAL_PATH)
metrics = pd.read_csv(HCUCH_METRICS_PATH)
boot = pd.read_csv(HCUCH_BOOT_PATH)

lesion["patient_id"] = lesion["patient_id"].astype(str)
lesion["lesion_id"] = lesion["lesion_id"].astype(str)

patient["patient_id"] = patient["patient_id"].astype(str)

for c in ["diameter_bl_mm", "diameter_fu_mm"]:
    lesion[c] = pd.to_numeric(
        lesion[c],
        errors="coerce",
    )


# ============================================================
# HCUCH SUPPORT + BIAS
# ============================================================

hcuch_auto = pd.to_numeric(
    hcuch["auto_recist_like_corrected_mm"],
    errors="coerce",
).dropna()

AUTO_MIN = float(hcuch_auto.min())
AUTO_MAX = float(hcuch_auto.max())

bias_row = metrics[
    metrics["metric"] == "mean_bias_mm"
]

assert len(bias_row) == 1

BIAS_POINT = float(
    bias_row["estimate"].iloc[0]
)

boot_full = boot[
    boot["stratum"] == "full"
].copy()

assert len(boot_full) == 5000

boot_bias = pd.to_numeric(
    boot_full["mean_bias_mm"],
    errors="coerce",
).dropna().to_numpy(float)

assert len(boot_bias) == 5000

assert abs(
    BIAS_POINT - 2.677608
) < 1e-6

assert abs(
    AUTO_MIN - 8.836779
) < 1e-5

assert abs(
    AUTO_MAX - 92.786886
) < 1e-5


# ============================================================
# FIXED ANNOTATED-TARGET SETS
# ============================================================

ann = patient[
    patient["selection_mode"]
    == "annotated_target_capped"
].copy()

assert len(ann) == 298
assert ann["patient_id"].nunique() == 298

records = []

for _, prow in ann.iterrows():

    pid = str(prow["patient_id"])
    selected_n = int(prow["selected_n"])

    g = lesion[
        lesion["patient_id"] == pid
    ].copy()

    raw_ids = str(
        prow["selected_lesion_ids"]
    )

    if (
        selected_n == 0
        or raw_ids in ["", "nan", "None"]
    ):
        selected = g.iloc[0:0].copy()

    else:
        ids = raw_ids.split(";")

        selected = g[
            g["lesion_id"].isin(ids)
        ].copy()

        if len(selected) != selected_n:
            raise AssertionError(
                f"{pid}: selected_n={selected_n}, "
                f"matched rows={len(selected)}, "
                f"ids={ids}"
            )

    orig_sum_bl = (
        float(
            selected[
                "diameter_bl_mm"
            ].sum()
        )
        if selected_n
        else np.nan
    )

    orig_sum_fu = (
        float(
            selected[
                "diameter_fu_mm"
            ].sum()
        )
        if selected_n
        else np.nan
    )

    expected_bl = safe_float(
        prow["sum_diameter_bl_mm"]
    )

    expected_fu = safe_float(
        prow["sum_diameter_fu_mm"]
    )

    if np.isfinite(expected_bl):
        assert np.isclose(
            orig_sum_bl,
            expected_bl,
            atol=1e-8,
            rtol=0,
        )

    if np.isfinite(expected_fu):
        assert np.isclose(
            orig_sum_fu,
            expected_fu,
            atol=1e-8,
            rtol=0,
        )

    any_new = bool(
        int(
            prow[
                "any_new_lesion_wholebody"
            ]
        )
    )

    orig_target_cls = classify_recist_like(
        orig_sum_bl,
        orig_sum_fu,
        False,
        selected_n,
    )

    orig_new_cls = classify_recist_like(
        orig_sum_bl,
        orig_sum_fu,
        any_new,
        selected_n,
    )

    assert (
        orig_target_cls
        ==
        prow[
            "target_diameter_only_class"
        ]
    )

    assert (
        orig_new_cls
        ==
        prow[
            "recist_like_class_with_new_lesions"
        ]
    )

    whole_state = str(
        prow["wholebody_reduced_state"]
    )

    records.append({
        "patient_id": pid,
        "split": str(prow["split"]),
        "selected_n": selected_n,
        "any_new": any_new,
        "whole_state": whole_state,

        "orig_target_cls":
            orig_target_cls,
        "orig_new_cls":
            orig_new_cls,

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
            .to_numpy(copy=True),

        "fu_sources":
            selected[
                "diameter_fu_source"
            ].astype(str)
            .to_numpy(copy=True),
    })


# ============================================================
# HARD ORIGINAL RECONSTRUCTION
# ============================================================

orig_rows = []

for r in records:

    target_red = reduced_state(
        r["orig_target_cls"]
    )

    new_red = reduced_state(
        r["orig_new_cls"]
    )

    orig_rows.append({
        "patient_id":
            r["patient_id"],
        "split":
            r["split"],
        "target_cls":
            r["orig_target_cls"],
        "new_cls":
            r["orig_new_cls"],
        "target_disc":
            (
                target_red
                != "not_evaluable"
                and
                target_red
                != r["whole_state"]
            ),
        "new_disc":
            (
                new_red
                != "not_evaluable"
                and
                new_red
                != r["whole_state"]
            ),
    })

orig = pd.DataFrame(orig_rows)

orig_eval = orig[
    orig["new_cls"]
    != "not_evaluable"
]

assert len(orig_eval) == 285
assert int(orig_eval["new_disc"].sum()) == 170

orig_target_eval = orig[
    orig["target_cls"]
    != "not_evaluable"
]

assert len(orig_target_eval) == 285
assert int(
    orig_target_eval[
        "target_disc"
    ].sum()
) == 194


# ============================================================
# SUPPORT-RESTRICTED CORRECTION
# ============================================================

def correct_supported(values, sources, bias_mm):

    values = np.asarray(
        values,
        dtype=float,
    ).copy()

    sources = np.asarray(
        sources,
        dtype=str,
    )

    eligible = (
        (sources == "mask_axial_diameter")
        &
        (values >= AUTO_MIN)
        &
        (values <= AUTO_MAX)
    )

    original = values.copy()

    values[eligible] = np.maximum(
        values[eligible] - bias_mm,
        0.0,
    )

    clipped = (
        eligible
        &
        (original > 0)
        &
        (values <= 0)
    )

    return (
        values,
        eligible,
        clipped,
    )


def evaluate_bias(bias_mm):

    rows = []

    for r in records:

        bl, bl_supported, bl_clip = (
            correct_supported(
                r["bl_values"],
                r["bl_sources"],
                bias_mm,
            )
        )

        fu, fu_supported, fu_clip = (
            correct_supported(
                r["fu_values"],
                r["fu_sources"],
                bias_mm,
            )
        )

        n = r["selected_n"]

        sum_bl = (
            float(np.nansum(bl))
            if n
            else np.nan
        )

        sum_fu = (
            float(np.nansum(fu))
            if n
            else np.nan
        )

        target_cls = classify_recist_like(
            sum_bl,
            sum_fu,
            False,
            n,
        )

        new_cls = classify_recist_like(
            sum_bl,
            sum_fu,
            r["any_new"],
            n,
        )

        target_red = reduced_state(
            target_cls
        )

        new_red = reduced_state(
            new_cls
        )

        rows.append({
            "patient_id":
                r["patient_id"],
            "split":
                r["split"],
            "selected_n":
                n,

            "target_cls":
                target_cls,
            "new_cls":
                new_cls,

            "orig_target_cls":
                r["orig_target_cls"],
            "orig_new_cls":
                r["orig_new_cls"],

            "target_class_changed":
                target_cls
                != r["orig_target_cls"],

            "new_class_changed":
                new_cls
                != r["orig_new_cls"],

            "target_disc":
                (
                    target_red
                    != "not_evaluable"
                    and
                    target_red
                    != r["whole_state"]
                ),

            "new_disc":
                (
                    new_red
                    != "not_evaluable"
                    and
                    new_red
                    != r["whole_state"]
                ),

            "target_eval":
                target_red
                != "not_evaluable",

            "new_eval":
                new_red
                != "not_evaluable",

            "n_bl_supported_corrected":
                int(
                    bl_supported.sum()
                ),

            "n_fu_supported_corrected":
                int(
                    fu_supported.sum()
                ),

            "n_bl_clipped":
                int(
                    bl_clip.sum()
                ),

            "n_fu_clipped":
                int(
                    fu_clip.sum()
                ),
        })

    return pd.DataFrame(rows)


# ============================================================
# SUMMARY
# ============================================================

def summarize(df, subset, endpoint):

    if subset == "full":
        g = df.copy()
        o = orig.copy()
    else:
        g = df[
            df["split"] == subset
        ].copy()

        o = orig[
            orig["split"] == subset
        ].copy()

    if endpoint == "with_new":

        cls_col = "new_cls"
        orig_cls_col = "new_cls"
        disc_col = "new_disc"
        eval_col = "new_eval"
        changed_col = "new_class_changed"

    else:

        cls_col = "target_cls"
        orig_cls_col = "target_cls"
        disc_col = "target_disc"
        eval_col = "target_eval"
        changed_col = "target_class_changed"

    orig_evaluable = (
        o[orig_cls_col]
        != "not_evaluable"
    )

    corr_evaluable = (
        g[eval_col]
    )

    orig_disc_n = int(
        o.loc[
            orig_evaluable,
            disc_col,
        ].sum()
    )

    corr_disc_n = int(
        g.loc[
            corr_evaluable,
            disc_col,
        ].sum()
    )

    n_orig = int(
        orig_evaluable.sum()
    )

    n_corr = int(
        corr_evaluable.sum()
    )

    return {
        "subset":
            subset,
        "endpoint":
            endpoint,

        "n_rows":
            len(g),

        "original_evaluable_n":
            n_orig,
        "corrected_evaluable_n":
            n_corr,

        "class_changed_n":
            int(
                g[changed_col].sum()
            ),

        "original_discordant_n":
            orig_disc_n,
        "corrected_discordant_n":
            corr_disc_n,

        "original_discordance_rate":
            orig_disc_n / n_orig,

        "corrected_discordance_rate":
            (
                corr_disc_n / n_corr
                if n_corr
                else np.nan
            ),

        "discordance_rate_difference":
            (
                corr_disc_n / n_corr
                -
                orig_disc_n / n_orig
                if n_corr
                else np.nan
            ),

        "supported_bl_measurements_corrected":
            int(
                g[
                    "n_bl_supported_corrected"
                ].sum()
            ),

        "supported_fu_measurements_corrected":
            int(
                g[
                    "n_fu_supported_corrected"
                ].sum()
            ),

        "bl_clipped_to_zero":
            int(
                g[
                    "n_bl_clipped"
                ].sum()
            ),

        "fu_clipped_to_zero":
            int(
                g[
                    "n_fu_clipped"
                ].sum()
            ),
    }


# ============================================================
# POINT BIAS
# ============================================================

point = evaluate_bias(
    BIAS_POINT
)

point_rows = []

for subset in [
    "full",
    "development",
    "locked_test",
]:
    for endpoint in [
        "with_new",
        "target_only",
    ]:
        point_rows.append(
            summarize(
                point,
                subset,
                endpoint,
            )
        )

point_summary = pd.DataFrame(
    point_rows
)


# ============================================================
# BOOTSTRAP BIAS PROPAGATION
# ============================================================

boot_rows = []

print("=" * 100)
print("CORRECTED HCUCH SUPPORT-RESTRICTED BIAS PROPAGATION")
print("=" * 100)

print(
    f"Automated support: "
    f"{AUTO_MIN:.6f} to "
    f"{AUTO_MAX:.6f} mm"
)

print(
    f"Point mean bias: "
    f"{BIAS_POINT:.6f} mm"
)

print(
    f"Bootstrap biases: "
    f"{len(boot_bias)}"
)

print(
    "\nOriginal comparator reconstructed:"
)
print(
    "  with new lesions = 170/285"
)
print(
    "  target diameter only = 194/285"
)


for b, bias in enumerate(
    boot_bias
):

    pert = evaluate_bias(
        float(bias)
    )

    for subset in [
        "full",
        "development",
        "locked_test",
    ]:
        for endpoint in [
            "with_new",
            "target_only",
        ]:

            s = summarize(
                pert,
                subset,
                endpoint,
            )

            boot_rows.append({
                "bootstrap_index":
                    b,
                "bias_mm":
                    float(bias),
                **s,
            })

    if (
        b == 0
        or
        (b + 1) % 500 == 0
    ):
        print(
            f"Completed "
            f"{b + 1}/"
            f"{len(boot_bias)}",
            flush=True,
        )


boot_df = pd.DataFrame(
    boot_rows
)


# ============================================================
# DISTRIBUTION SUMMARY
# ============================================================

dist_rows = []

for (
    subset,
    endpoint
), g in boot_df.groupby(
    ["subset", "endpoint"]
):

    for metric in [
        "corrected_evaluable_n",
        "class_changed_n",
        "corrected_discordance_rate",
        "discordance_rate_difference",
        "bl_clipped_to_zero",
        "fu_clipped_to_zero",
    ]:

        x = pd.to_numeric(
            g[metric],
            errors="coerce",
        ).dropna().to_numpy(float)

        dist_rows.append({
            "subset":
                subset,
            "endpoint":
                endpoint,
            "metric":
                metric,
            "bootstrap_valid_n":
                len(x),
            "mean":
                float(
                    np.mean(x)
                ),
            "median":
                float(
                    np.median(x)
                ),
            "q025":
                float(
                    np.quantile(
                        x,
                        0.025,
                    )
                ),
            "q975":
                float(
                    np.quantile(
                        x,
                        0.975,
                    )
                ),
            "min":
                float(
                    np.min(x)
                ),
            "max":
                float(
                    np.max(x)
                ),
        })


dist = pd.DataFrame(
    dist_rows
)


# ============================================================
# SAVE
# ============================================================

point.to_csv(
    OUTDIR
    / "42_corrected_support_restricted_point_patient.csv",
    index=False,
)

point_summary.to_csv(
    OUTDIR
    / "42_corrected_support_restricted_point_summary.csv",
    index=False,
)

boot_df.to_csv(
    OUTDIR
    / "42_corrected_support_restricted_bootstrap.csv",
    index=False,
)

dist.to_csv(
    OUTDIR
    / "42_corrected_support_restricted_bootstrap_summary.csv",
    index=False,
)


config = {
    "hcuch_automated_support_mm": [
        AUTO_MIN,
        AUTO_MAX,
    ],
    "hcuch_mean_bias_mm":
        BIAS_POINT,
    "bootstrap_replicates":
        len(boot_bias),
    "selection_mode":
        "annotated_target_capped",
    "target_selection_fixed":
        True,
    "correction_rule": (
        "For mask_axial_diameter measurements only, "
        "subtract the HCUCH bias if the original automated "
        "diameter lies within the empirical HCUCH automated "
        "measurement range; otherwise leave unchanged."
    ),
    "guardrail": (
        "This support-restricted analysis avoids extrapolating "
        "the HCUCH additive bias outside the external "
        "measurement range."
    ),
}

(
    OUTDIR
    / "42_corrected_support_restricted_config.json"
).write_text(
    json.dumps(
        config,
        indent=2,
    ),
    encoding="utf-8",
)


print(
    "\n" + "=" * 100
)

print(
    "POINT-BIAS SUPPORT-RESTRICTED SUMMARY"
)

print(
    "=" * 100
)

print(
    point_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nSaved outputs in:")
print(OUTDIR)
