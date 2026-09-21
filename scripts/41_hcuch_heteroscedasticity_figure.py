#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE = Path(".")

INPUT = (
    BASE
    / "results/external_validation/hcuch_recist"
    / "40_hcuch_corrected_measurement_external_validation.csv"
)

HETERO = (
    BASE
    / "results/external_validation/hcuch_recist"
    / "40_hcuch_corrected_heteroscedasticity_diagnostics.csv"
)

OUTDIR = (
    BASE
    / "results/external_validation/hcuch_recist"
)

PNG = (
    OUTDIR
    / "41_hcuch_corrected_size_error_heteroscedasticity.png"
)

PDF = (
    OUTDIR
    / "41_hcuch_corrected_size_error_heteroscedasticity.pdf"
)


df = pd.read_csv(INPUT)
het = pd.read_csv(HETERO)

ref = pd.to_numeric(
    df["recist_reported_mm"],
    errors="coerce",
)

auto = pd.to_numeric(
    df["auto_recist_like_corrected_mm"],
    errors="coerce",
)

error = auto - ref
abs_error = np.abs(error)
pair_mean = (ref + auto) / 2.0

phenotype = (
    df["phenotype_corrected"]
    .astype(str)
)


def get_diag(name):
    r = het[
        (het["stratum"] == "full")
        &
        (het["diagnostic"] == name)
    ]

    assert len(r) == 1

    return (
        float(r["point_estimate"].iloc[0]),
        float(r["cluster_bootstrap_ci95_low"].iloc[0]),
        float(r["cluster_bootstrap_ci95_high"].iloc[0]),
    )


rho_abs, rho_abs_lo, rho_abs_hi = get_diag(
    "rho_abs_error_vs_reference"
)

rho_signed, rho_signed_lo, rho_signed_hi = get_diag(
    "rho_signed_error_vs_pair_mean"
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(11.0, 4.7),
)


# ============================================================
# PANEL A — absolute error vs reference size
# ============================================================

ax = axes[0]

for group, marker in [
    ("tumor_like", "o"),
    ("adenopathy_like", "s"),
]:
    m = phenotype == group

    ax.scatter(
        ref[m],
        abs_error[m],
        marker=marker,
        alpha=0.75,
        label=(
            "Tumor-like"
            if group == "tumor_like"
            else "Adenopathy-like"
        ),
    )

ax.set_xlabel(
    "RECIST-reported diameter (mm)"
)

ax.set_ylabel(
    "Absolute automated measurement error (mm)"
)

ax.set_title(
    "A. Error magnitude increases with lesion size"
)

ax.text(
    0.03,
    0.96,
    (
        r"$\rho_s$ = "
        f"{rho_abs:.3f}\n"
        "95% cluster-bootstrap CI "
        f"{rho_abs_lo:.3f}–{rho_abs_hi:.3f}"
    ),
    transform=ax.transAxes,
    va="top",
)

ax.legend(
    frameon=False,
)


# ============================================================
# PANEL B — Bland–Altman style size-dependent signed error
# ============================================================

ax = axes[1]

for group, marker in [
    ("tumor_like", "o"),
    ("adenopathy_like", "s"),
]:
    m = phenotype == group

    ax.scatter(
        pair_mean[m],
        error[m],
        marker=marker,
        alpha=0.75,
        label=(
            "Tumor-like"
            if group == "tumor_like"
            else "Adenopathy-like"
        ),
    )


bias = float(
    np.mean(error)
)

sd = float(
    np.std(
        error,
        ddof=1,
    )
)

loa_low = (
    bias
    - 1.96 * sd
)

loa_high = (
    bias
    + 1.96 * sd
)


ax.axhline(
    bias,
    linewidth=1.2,
)

ax.axhline(
    loa_low,
    linewidth=1.0,
    linestyle="--",
)

ax.axhline(
    loa_high,
    linewidth=1.0,
    linestyle="--",
)

ax.axhline(
    0,
    linewidth=0.8,
    linestyle=":",
)

ax.set_xlabel(
    "Mean of reported and automated diameter (mm)"
)

ax.set_ylabel(
    "Automated − reported diameter (mm)"
)

ax.set_title(
    "B. Size-dependent signed measurement error"
)

ax.text(
    0.03,
    0.96,
    (
        r"$\rho_s$ = "
        f"{rho_signed:.3f}\n"
        "95% cluster-bootstrap CI "
        f"{rho_signed_lo:.3f}–{rho_signed_hi:.3f}\n"
        f"Bias = {bias:.2f} mm\n"
        f"LoA = {loa_low:.2f} to {loa_high:.2f} mm"
    ),
    transform=ax.transAxes,
    va="top",
)

ax.legend(
    frameon=False,
)


fig.suptitle(
    "Corrected HCUCH external technical measurement validation",
    fontsize=12,
)

fig.tight_layout()

fig.savefig(
    PNG,
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    PDF,
    bbox_inches="tight",
)

plt.close(fig)


print("Saved:")
print(PNG)
print(PDF)
