#!/usr/bin/env python3

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# CONFIG
# ============================================================

BASE = Path(".")

INPUT = (
    BASE
    / "results/external_validation/hcuch_recist"
    / "28_hcuch_recist_measurement_external_validation.csv"
)

OUTDIR = (
    BASE
    / "results/external_validation/hcuch_recist"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

N_BOOT = 5000

SEEDS = {
    "full": 20260921,
    "tumor_like": 20260922,
    "adenopathy_like": 20260923,
}

REFERENCE_COL = "recist_reported_mm"
OLD_AUTO_COL = "auto_recist_like_mm"
MAJOR_COL = "auto_major_axis_mm"
MINOR_COL = "auto_minor_axis_mm"
CLUSTER_COL = "patient_id"


# ============================================================
# BASIC STATISTICAL FUNCTIONS
# ============================================================

def lin_ccc(x, y):
    """
    Lin concordance correlation coefficient.

    Exact convention used in script 35:
    sample variances and covariance (ddof=1).

    x = reference RECIST-reported diameter
    y = automated RECIST-like diameter
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[keep]
    y = y[keep]

    if len(x) < 2:
        return np.nan

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    var_x = np.var(
        x,
        ddof=1,
    )

    var_y = np.var(
        y,
        ddof=1,
    )

    cov_xy = np.cov(
        x,
        y,
        ddof=1,
    )[0, 1]

    denominator = (
        var_x
        + var_y
        + (mean_x - mean_y) ** 2
    )

    if denominator <= 0:
        return np.nan

    return float(
        2.0
        * cov_xy
        / denominator
    )


def safe_pearson(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[keep]
    y = y[keep]

    if len(x) < 3:
        return np.nan

    if (
        np.std(x) == 0
        or np.std(y) == 0
    ):
        return np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        r = stats.pearsonr(
            x,
            y,
        )[0]

    return (
        float(r)
        if np.isfinite(r)
        else np.nan
    )


def safe_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[keep]
    y = y[keep]

    if len(x) < 3:
        return np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        rho = stats.spearmanr(
            x,
            y,
        )[0]

    return (
        float(rho)
        if np.isfinite(rho)
        else np.nan
    )


# ============================================================
# ICC(A,1)
# ============================================================

def icc_absolute_agreement_single(x, y):
    """
    Single-measure absolute-agreement ICC using the
    McGraw-Wong ICC(A,1) mean-square formulation.

    Rows = measurement pairs / lesions.
    Columns = two fixed measurement methods:
              reference and automated.

    Analytic independence-based CI is intentionally NOT used.
    Uncertainty is obtained by patient-cluster bootstrap.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    z = np.column_stack(
        [
            x[keep],
            y[keep],
        ]
    )

    n, k = z.shape

    if n < 2 or k < 2:
        return np.nan

    grand_mean = float(
        np.mean(z)
    )

    row_means = np.mean(
        z,
        axis=1,
    )

    col_means = np.mean(
        z,
        axis=0,
    )

    ss_rows = (
        k
        * np.sum(
            (
                row_means
                - grand_mean
            ) ** 2
        )
    )

    ss_cols = (
        n
        * np.sum(
            (
                col_means
                - grand_mean
            ) ** 2
        )
    )

    residual = (
        z
        - row_means[:, None]
        - col_means[None, :]
        + grand_mean
    )

    ss_error = float(
        np.sum(
            residual ** 2
        )
    )

    df_rows = n - 1
    df_cols = k - 1
    df_error = (
        (n - 1)
        * (k - 1)
    )

    ms_rows = (
        ss_rows
        / df_rows
    )

    ms_cols = (
        ss_cols
        / df_cols
    )

    ms_error = (
        ss_error
        / df_error
    )

    denominator = (
        ms_rows
        + (k - 1) * ms_error
        + (k / n)
        * (
            ms_cols
            - ms_error
        )
    )

    if (
        not np.isfinite(denominator)
        or denominator == 0
    ):
        return np.nan

    return float(
        (
            ms_rows
            - ms_error
        )
        / denominator
    )


def icc_components(x, y):
    """
    Mean-square components for reproducibility/audit.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    z = np.column_stack(
        [
            x[keep],
            y[keep],
        ]
    )

    n, k = z.shape

    if n < 2:
        return {
            "icc_n": n,
            "icc_k": k,
            "icc_ms_rows": np.nan,
            "icc_ms_columns": np.nan,
            "icc_ms_error": np.nan,
        }

    grand = float(
        np.mean(z)
    )

    row_mean = np.mean(
        z,
        axis=1,
    )

    col_mean = np.mean(
        z,
        axis=0,
    )

    ss_rows = (
        k
        * np.sum(
            (row_mean - grand) ** 2
        )
    )

    ss_cols = (
        n
        * np.sum(
            (col_mean - grand) ** 2
        )
    )

    resid = (
        z
        - row_mean[:, None]
        - col_mean[None, :]
        + grand
    )

    ss_error = np.sum(
        resid ** 2
    )

    return {
        "icc_n": int(n),
        "icc_k": int(k),

        "icc_ms_rows":
            float(
                ss_rows / (n - 1)
            ),

        "icc_ms_columns":
            float(
                ss_cols / (k - 1)
            ),

        "icc_ms_error":
            float(
                ss_error
                / (
                    (n - 1)
                    * (k - 1)
                )
            ),
    }


# ============================================================
# CORRECTED MEASUREMENT RULE
# ============================================================

df = pd.read_csv(
    INPUT
)

required = {
    CLUSTER_COL,
    "label_description",
    REFERENCE_COL,
    OLD_AUTO_COL,
    MAJOR_COL,
    MINOR_COL,
}

missing = (
    required
    .difference(
        df.columns
    )
)

if missing:
    raise ValueError(
        f"Missing columns: "
        f"{sorted(missing)}"
    )


for c in [
    REFERENCE_COL,
    OLD_AUTO_COL,
    MAJOR_COL,
    MINOR_COL,
]:
    df[c] = pd.to_numeric(
        df[c],
        errors="coerce",
    )


lab = (
    df["label_description"]
    .astype(str)
    .str.strip()
    .str.lower()
)

is_node = (
    lab.str.startswith(
        "n,"
    )
)

is_tumor = (
    lab.str.startswith(
        "m,"
    )
    |
    lab.str.startswith(
        "t,"
    )
)


# Hard guardrails for this dataset.
assert (
    is_node
    | is_tumor
).all()

assert int(
    is_node.sum()
) == 23

assert int(
    is_tumor.sum()
) == 59


df["phenotype_corrected"] = np.where(
    is_node,
    "adenopathy_like",
    "tumor_like",
)


df[
    "auto_recist_like_corrected_mm"
] = np.where(
    is_node,
    df[MINOR_COL],
    df[MAJOR_COL],
)


df[
    "selected_axis_rule_corrected"
] = np.where(
    is_node,
    "minor_axis_for_adenopathy_like",
    "major_axis_for_tumor_like",
)


df["signed_error_corrected_mm"] = (
    df[
        "auto_recist_like_corrected_mm"
    ]
    - df[REFERENCE_COL]
)


df["absolute_error_corrected_mm"] = (
    np.abs(
        df[
            "signed_error_corrected_mm"
        ]
    )
)


df["pair_mean_corrected_mm"] = (
    (
        df[REFERENCE_COL]
        + df[
            "auto_recist_like_corrected_mm"
        ]
    )
    / 2.0
)


CORRECTED_COL = (
    "auto_recist_like_corrected_mm"
)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(g):

    x = g[
        REFERENCE_COL
    ].to_numpy(
        dtype=float
    )

    y = g[
        CORRECTED_COL
    ].to_numpy(
        dtype=float
    )

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[keep]
    y = y[keep]

    if len(x) == 0:
        raise ValueError(
            "No valid pairs."
        )

    error = y - x

    absolute_error = (
        np.abs(error)
    )

    pair_mean = (
        (x + y)
        / 2.0
    )

    bias = float(
        np.mean(error)
    )

    sd_difference = float(
        np.std(
            error,
            ddof=1,
        )
    )

    return {
        "n_measurements":
            int(len(x)),

        "n_patients":
            int(
                g[
                    CLUSTER_COL
                ].nunique()
            ),

        "lin_ccc":
            lin_ccc(
                x,
                y,
            ),

        "icc_absolute_agreement_single":
            icc_absolute_agreement_single(
                x,
                y,
            ),

        "pearson_r":
            safe_pearson(
                x,
                y,
            ),

        "spearman_rho":
            safe_spearman(
                x,
                y,
            ),

        "mean_bias_mm":
            bias,

        "mae_mm":
            float(
                np.mean(
                    absolute_error
                )
            ),

        "median_absolute_error_mm":
            float(
                np.median(
                    absolute_error
                )
            ),

        "rmse_mm":
            float(
                np.sqrt(
                    np.mean(
                        error ** 2
                    )
                )
            ),

        "sd_difference_mm":
            sd_difference,

        "bland_altman_loa_low_mm":
            float(
                bias
                - 1.96
                * sd_difference
            ),

        "bland_altman_loa_high_mm":
            float(
                bias
                + 1.96
                * sd_difference
            ),

        # Heteroscedasticity diagnostics:
        # larger rho => absolute error tends to grow
        # with lesion size.
        "rho_abs_error_vs_reference":
            safe_spearman(
                absolute_error,
                x,
            ),

        "rho_abs_error_vs_pair_mean":
            safe_spearman(
                absolute_error,
                pair_mean,
            ),

        # Distinct from heteroscedasticity:
        # assesses size-dependent signed/proportional bias.
        "rho_signed_error_vs_pair_mean":
            safe_spearman(
                error,
                pair_mean,
            ),
    }


# ============================================================
# OLD VS CORRECTED FULL COHORT
# ============================================================

def compute_old_metrics(g):

    x = g[
        REFERENCE_COL
    ].to_numpy(float)

    y = g[
        OLD_AUTO_COL
    ].to_numpy(float)

    keep = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[keep]
    y = y[keep]

    e = y - x

    bias = float(
        np.mean(e)
    )

    sd = float(
        np.std(
            e,
            ddof=1,
        )
    )

    return {
        "n_measurements":
            len(x),

        "lin_ccc":
            lin_ccc(x, y),

        "icc_absolute_agreement_single":
            icc_absolute_agreement_single(
                x,
                y,
            ),

        "pearson_r":
            safe_pearson(
                x,
                y,
            ),

        "spearman_rho":
            safe_spearman(
                x,
                y,
            ),

        "mean_bias_mm":
            bias,

        "mae_mm":
            float(
                np.mean(
                    np.abs(e)
                )
            ),

        "rmse_mm":
            float(
                np.sqrt(
                    np.mean(
                        e ** 2
                    )
                )
            ),

        "bland_altman_loa_low_mm":
            float(
                bias
                - 1.96 * sd
            ),

        "bland_altman_loa_high_mm":
            float(
                bias
                + 1.96 * sd
            ),
    }


old_metrics = compute_old_metrics(
    df
)

corrected_full = compute_metrics(
    df
)


old_vs_corrected_rows = []

for metric in [
    "lin_ccc",
    "icc_absolute_agreement_single",
    "pearson_r",
    "spearman_rho",
    "mean_bias_mm",
    "mae_mm",
    "rmse_mm",
    "bland_altman_loa_low_mm",
    "bland_altman_loa_high_mm",
]:

    old = float(
        old_metrics[metric]
    )

    new = float(
        corrected_full[metric]
    )

    old_vs_corrected_rows.append({
        "metric":
            metric,
        "old_value":
            old,
        "corrected_value":
            new,
        "corrected_minus_old":
            new - old,
    })


old_vs_corrected = pd.DataFrame(
    old_vs_corrected_rows
)


# ============================================================
# POINT ESTIMATES: FULL + PHENOTYPE
# ============================================================

strata = {
    "full":
        df.copy(),

    "tumor_like":
        df[
            df[
                "phenotype_corrected"
            ]
            == "tumor_like"
        ].copy(),

    "adenopathy_like":
        df[
            df[
                "phenotype_corrected"
            ]
            == "adenopathy_like"
        ].copy(),
}


point_rows = []

icc_component_rows = []

for stratum, g in strata.items():

    m = compute_metrics(
        g
    )

    point_rows.append({
        "stratum":
            stratum,
        **m,
    })

    comp = icc_components(
        g[REFERENCE_COL],
        g[CORRECTED_COL],
    )

    icc_component_rows.append({
        "stratum":
            stratum,
        **comp,
    })


point = pd.DataFrame(
    point_rows
)

icc_components_df = pd.DataFrame(
    icc_component_rows
)


# ============================================================
# PATIENT-CLUSTER BOOTSTRAP
# ============================================================

BOOT_METRICS = [
    "lin_ccc",
    "icc_absolute_agreement_single",
    "pearson_r",
    "spearman_rho",
    "mean_bias_mm",
    "mae_mm",
    "median_absolute_error_mm",
    "rmse_mm",
    "sd_difference_mm",
    "bland_altman_loa_low_mm",
    "bland_altman_loa_high_mm",
    "rho_abs_error_vs_reference",
    "rho_abs_error_vs_pair_mean",
    "rho_signed_error_vs_pair_mean",
]


def patient_cluster_bootstrap(
    g,
    stratum,
    seed,
):

    rng = np.random.default_rng(
        seed
    )

    patient_ids = (
        pd.Series(
            g[CLUSTER_COL]
            .unique()
        )
        .tolist()
    )

    n_clusters = len(
        patient_ids
    )

    out = []

    for b in range(
        N_BOOT
    ):

        sampled = rng.choice(
            patient_ids,
            size=n_clusters,
            replace=True,
        )

        pieces = []

        # Each repeated patient represents a distinct
        # resampled cluster.
        for draw_index, pid in enumerate(
            sampled
        ):

            part = g[
                g[CLUSTER_COL]
                == pid
            ].copy()

            part[
                "_bootstrap_cluster"
            ] = (
                f"{draw_index}::{pid}"
            )

            pieces.append(
                part
            )

        boot_df = pd.concat(
            pieces,
            ignore_index=True,
        )

        m = compute_metrics(
            boot_df
        )

        out.append({
            "stratum":
                stratum,

            "bootstrap_index":
                b,

            "seed":
                seed,

            "n_sampled_patient_clusters":
                n_clusters,

            "n_measurements_bootstrap":
                len(
                    boot_df
                ),

            **{
                metric:
                    m[metric]
                for metric
                in BOOT_METRICS
            },
        })

    return pd.DataFrame(
        out
    )


bootstrap_parts = []

for stratum, g in strata.items():

    print(
        "=" * 100
    )

    print(
        f"BOOTSTRAP: {stratum}"
    )

    print(
        f"Measurements: {len(g)}"
    )

    print(
        f"Patient clusters: "
        f"{g[CLUSTER_COL].nunique()}"
    )

    print(
        f"Replicates: {N_BOOT}"
    )

    print(
        f"Seed: {SEEDS[stratum]}"
    )

    boot_g = (
        patient_cluster_bootstrap(
            g,
            stratum,
            SEEDS[stratum],
        )
    )

    bootstrap_parts.append(
        boot_g
    )


bootstrap = pd.concat(
    bootstrap_parts,
    ignore_index=True,
)


# ============================================================
# BOOTSTRAP CI SUMMARY
# ============================================================

ci_rows = []

for stratum, g in bootstrap.groupby(
    "stratum"
):

    for metric in BOOT_METRICS:

        x = pd.to_numeric(
            g[metric],
            errors="coerce",
        )

        valid = (
            x[
                np.isfinite(x)
            ]
            .to_numpy(float)
        )

        if len(valid) == 0:

            ci_rows.append({
                "stratum":
                    stratum,
                "metric":
                    metric,
                "bootstrap_valid_n":
                    0,
                "bootstrap_mean":
                    np.nan,
                "bootstrap_median":
                    np.nan,
                "ci95_low":
                    np.nan,
                "ci95_high":
                    np.nan,
                "bootstrap_min":
                    np.nan,
                "bootstrap_max":
                    np.nan,
            })

            continue

        ci_rows.append({
            "stratum":
                stratum,

            "metric":
                metric,

            "bootstrap_valid_n":
                len(valid),

            "bootstrap_mean":
                float(
                    np.mean(
                        valid
                    )
                ),

            "bootstrap_median":
                float(
                    np.median(
                        valid
                    )
                ),

            "ci95_low":
                float(
                    np.quantile(
                        valid,
                        0.025,
                    )
                ),

            "ci95_high":
                float(
                    np.quantile(
                        valid,
                        0.975,
                    )
                ),

            "bootstrap_min":
                float(
                    np.min(
                        valid
                    )
                ),

            "bootstrap_max":
                float(
                    np.max(
                        valid
                    )
                ),
        })


bootstrap_ci = pd.DataFrame(
    ci_rows
)


# ============================================================
# SIZE-ERROR DESCRIPTIVE BINS
# ============================================================

valid_full = df[
    np.isfinite(
        df[REFERENCE_COL]
    )
    &
    np.isfinite(
        df[CORRECTED_COL]
    )
].copy()


q1 = float(
    valid_full[
        REFERENCE_COL
    ].quantile(
        1 / 3
    )
)

q2 = float(
    valid_full[
        REFERENCE_COL
    ].quantile(
        2 / 3
    )
)


valid_full[
    "reference_size_tertile"
] = pd.cut(
    valid_full[
        REFERENCE_COL
    ],
    bins=[
        -np.inf,
        q1,
        q2,
        np.inf,
    ],
    labels=[
        "small",
        "middle",
        "large",
    ],
    include_lowest=True,
)


size_bin_rows = []

for size_bin, g in valid_full.groupby(
    "reference_size_tertile",
    observed=True,
):

    e = g[
        "signed_error_corrected_mm"
    ].to_numpy(float)

    ae = np.abs(e)

    size_bin_rows.append({
        "reference_size_tertile":
            str(size_bin),

        "n_measurements":
            len(g),

        "n_patients":
            g[
                CLUSTER_COL
            ].nunique(),

        "reference_min_mm":
            float(
                g[
                    REFERENCE_COL
                ].min()
            ),

        "reference_max_mm":
            float(
                g[
                    REFERENCE_COL
                ].max()
            ),

        "mean_bias_mm":
            float(
                np.mean(e)
            ),

        "sd_error_mm":
            float(
                np.std(
                    e,
                    ddof=1,
                )
            ),

        "mae_mm":
            float(
                np.mean(ae)
            ),

        "median_absolute_error_mm":
            float(
                np.median(ae)
            ),

        "rmse_mm":
            float(
                np.sqrt(
                    np.mean(
                        e ** 2
                    )
                )
            ),
    })


size_bins = pd.DataFrame(
    size_bin_rows
)


# ============================================================
# HETERO / SIZE-ERROR DIAGNOSTIC TABLE
# ============================================================

hetero_rows = []

for stratum, g in strata.items():

    p = point[
        point["stratum"]
        == stratum
    ].iloc[0]

    for metric in [
        "rho_abs_error_vs_reference",
        "rho_abs_error_vs_pair_mean",
        "rho_signed_error_vs_pair_mean",
    ]:

        ci = bootstrap_ci[
            (
                bootstrap_ci["stratum"]
                == stratum
            )
            &
            (
                bootstrap_ci["metric"]
                == metric
            )
        ].iloc[0]

        hetero_rows.append({
            "stratum":
                stratum,

            "diagnostic":
                metric,

            "point_estimate":
                float(
                    p[metric]
                ),

            "cluster_bootstrap_ci95_low":
                float(
                    ci["ci95_low"]
                ),

            "cluster_bootstrap_ci95_high":
                float(
                    ci["ci95_high"]
                ),

            "bootstrap_valid_n":
                int(
                    ci[
                        "bootstrap_valid_n"
                    ]
                ),
        })


hetero = pd.DataFrame(
    hetero_rows
)


# ============================================================
# LONG-FORM FULL METRICS FOR DOWNSTREAM USE
# ============================================================

full_long_rows = []

full_point = point[
    point["stratum"]
    == "full"
].iloc[0]

for metric in [
    "lin_ccc",
    "icc_absolute_agreement_single",
    "pearson_r",
    "spearman_rho",
    "mean_bias_mm",
    "mae_mm",
    "median_absolute_error_mm",
    "rmse_mm",
    "sd_difference_mm",
    "bland_altman_loa_low_mm",
    "bland_altman_loa_high_mm",
]:

    ci = bootstrap_ci[
        (
            bootstrap_ci["stratum"]
            == "full"
        )
        &
        (
            bootstrap_ci["metric"]
            == metric
        )
    ].iloc[0]

    full_long_rows.append({
        "metric":
            metric,

        "estimate":
            float(
                full_point[
                    metric
                ]
            ),

        "ci95_low":
            float(
                ci[
                    "ci95_low"
                ]
            ),

        "ci95_high":
            float(
                ci[
                    "ci95_high"
                ]
            ),

        "bootstrap_valid_n":
            int(
                ci[
                    "bootstrap_valid_n"
                ]
            ),

        "bootstrap_unit":
            "patient_cluster",
    })


full_long = pd.DataFrame(
    full_long_rows
)


# ============================================================
# SAVE
# ============================================================

corrected_path = (
    OUTDIR
    / "40_hcuch_corrected_measurement_external_validation.csv"
)

point_path = (
    OUTDIR
    / "40_hcuch_corrected_agreement_point_estimates.csv"
)

full_long_path = (
    OUTDIR
    / "40_hcuch_corrected_agreement_metrics.csv"
)

icc_comp_path = (
    OUTDIR
    / "40_hcuch_corrected_icc_components.csv"
)

boot_path = (
    OUTDIR
    / "40_hcuch_corrected_cluster_bootstrap_replicates.csv"
)

boot_ci_path = (
    OUTDIR
    / "40_hcuch_corrected_cluster_bootstrap_summary.csv"
)

hetero_path = (
    OUTDIR
    / "40_hcuch_corrected_heteroscedasticity_diagnostics.csv"
)

size_bin_path = (
    OUTDIR
    / "40_hcuch_corrected_size_tertile_summary.csv"
)

old_vs_new_path = (
    OUTDIR
    / "40_hcuch_old_vs_corrected_comparison.csv"
)

config_path = (
    OUTDIR
    / "40_hcuch_corrected_agreement_config.json"
)

summary_path = (
    OUTDIR
    / "40_hcuch_corrected_agreement_summary.txt"
)


df.to_csv(
    corrected_path,
    index=False,
)

point.to_csv(
    point_path,
    index=False,
)

full_long.to_csv(
    full_long_path,
    index=False,
)

icc_components_df.to_csv(
    icc_comp_path,
    index=False,
)

bootstrap.to_csv(
    boot_path,
    index=False,
)

bootstrap_ci.to_csv(
    boot_ci_path,
    index=False,
)

hetero.to_csv(
    hetero_path,
    index=False,
)

size_bins.to_csv(
    size_bin_path,
    index=False,
)

old_vs_corrected.to_csv(
    old_vs_new_path,
    index=False,
)


config = {
    "analysis":
        "Corrected HCUCH technical measurement agreement audit",

    "reference_measurement":
        REFERENCE_COL,

    "corrected_automated_measurement":
        CORRECTED_COL,

    "phenotype_rule": {
        "adenopathy_like":
            "label_description begins with 'n,'",
        "tumor_like":
            "label_description begins with 'm,' or 't,'",
    },

    "axis_rule": {
        "adenopathy_like":
            "auto_minor_axis_mm",
        "tumor_like":
            "auto_major_axis_mm",
    },

    "lin_ccc_variance_convention":
        "sample variance/covariance, ddof=1",

    "icc_model":
        (
            "single-measure absolute-agreement ICC using "
            "McGraw-Wong ICC(A,1) mean-square formulation"
        ),

    "icc_uncertainty":
        (
            "percentile 95% patient-cluster bootstrap; "
            "no independence-based analytic ICC CI"
        ),

    "bootstrap_replicates":
        N_BOOT,

    "seeds":
        SEEDS,

    "heteroscedasticity_primary_diagnostics": [
        "Spearman(|error|, reference diameter)",
        "Spearman(|error|, pair mean diameter)",
    ],

    "proportional_bias_diagnostic":
        "Spearman(signed error, pair mean diameter)",

    "adenopathy_guardrail":
        (
            "Adenopathy stratum contains only 5 patient clusters; "
            "subgroup agreement and bootstrap intervals are exploratory."
        ),

    "validation_guardrail":
        (
            "Technical measurement agreement only; not independent "
            "clinical validation of melanoma response."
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
    summary_path,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "Corrected HCUCH technical measurement agreement audit\n"
    )

    f.write(
        "=" * 78
        + "\n\n"
    )

    f.write(
        "Corrected lesion-axis rule:\n"
        "- n,* labels -> minor axis (adenopathy-like)\n"
        "- m,* or t,* labels -> major axis (tumor-like)\n\n"
    )

    f.write(
        "IMPORTANT:\n"
        "The adenopathy subgroup contains 23 measurements from "
        "only 5 patient clusters. Subgroup intervals are exploratory.\n\n"
    )

    for _, r in point.iterrows():

        stratum = r["stratum"]

        f.write(
            f"[{stratum.upper()}]\n"
        )

        f.write(
            f"N measurements: "
            f"{int(r['n_measurements'])}\n"
        )

        f.write(
            f"N patients: "
            f"{int(r['n_patients'])}\n"
        )

        for metric in [
            "lin_ccc",
            "icc_absolute_agreement_single",
            "pearson_r",
            "spearman_rho",
            "mean_bias_mm",
            "mae_mm",
            "median_absolute_error_mm",
            "rmse_mm",
            "bland_altman_loa_low_mm",
            "bland_altman_loa_high_mm",
            "rho_abs_error_vs_reference",
            "rho_abs_error_vs_pair_mean",
            "rho_signed_error_vs_pair_mean",
        ]:

            ci = bootstrap_ci[
                (
                    bootstrap_ci["stratum"]
                    == stratum
                )
                &
                (
                    bootstrap_ci["metric"]
                    == metric
                )
            ]

            estimate = float(
                r[metric]
            )

            if len(ci) == 1:

                lo = float(
                    ci[
                        "ci95_low"
                    ].iloc[0]
                )

                hi = float(
                    ci[
                        "ci95_high"
                    ].iloc[0]
                )

                valid_n = int(
                    ci[
                        "bootstrap_valid_n"
                    ].iloc[0]
                )

                f.write(
                    f"{metric}: "
                    f"{estimate:.6f} "
                    f"[cluster-bootstrap 95% CI "
                    f"{lo:.6f}, {hi:.6f}; "
                    f"valid B={valid_n}]\n"
                )

            else:

                f.write(
                    f"{metric}: "
                    f"{estimate:.6f}\n"
                )

        f.write("\n")


print(
    "=" * 110
)

print(
    "CORRECTED HCUCH AGREEMENT AUDIT"
)

print(
    "=" * 110
)

print(
    "\nPOINT ESTIMATES"
)

print(
    point.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nOLD vs CORRECTED — FULL COHORT"
)

print(
    old_vs_corrected.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nHETEROSCEDASTICITY / SIZE-ERROR DIAGNOSTICS"
)

print(
    hetero.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nREFERENCE-SIZE TERTILES"
)

print(
    size_bins.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nSaved:"
)

for p in [
    corrected_path,
    point_path,
    full_long_path,
    icc_comp_path,
    boot_path,
    boot_ci_path,
    hetero_path,
    size_bin_path,
    old_vs_new_path,
    config_path,
    summary_path,
]:
    print(p)
