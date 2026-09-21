#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(".")

INPUT = (
    BASE
    / "results/validation/locked_holdout"
    / "26_target_discordance_with_locked_split.csv"
)

OUTDIR = BASE / "results/definitional_decomposition"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = (
    OUTDIR
    / "37_definitional_empirical_discordance_decomposition.csv"
)

OUT_PATIENT = (
    OUTDIR
    / "37_patient_level_discordance_components.csv"
)

OUT_TXT = (
    OUTDIR
    / "37_definitional_empirical_discordance_summary.txt"
)


def as_bool(s):
    return (
        s.astype(str)
        .str.lower()
        .isin(["true", "1", "t", "yes", "y"])
    )


df = pd.read_csv(INPUT)

required = {
    "patient_id",
    "split",
    "has_target_lesions",
    "state_discordant",
    "target_n_newlyappearing",
    "wholebody_n_newlyappearing",
    "missed_new_lesion_signal",
}

missing = required.difference(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )


# ============================================================
# PRIMARY TARGET-EVALUABLE POPULATION
# ============================================================

ev = df[
    as_bool(df["has_target_lesions"])
].copy()

ev["state_discordant_bool"] = as_bool(
    ev["state_discordant"]
)

ev["missed_new_bool"] = as_bool(
    ev["missed_new_lesion_signal"]
)

ev["target_n_newlyappearing"] = pd.to_numeric(
    ev["target_n_newlyappearing"],
    errors="coerce",
).fillna(0)

ev["wholebody_n_newlyappearing"] = pd.to_numeric(
    ev["wholebody_n_newlyappearing"],
    errors="coerce",
).fillna(0)


# ============================================================
# DEFINE STRUCTURAL AND EMPIRICAL COMPONENTS
# ============================================================

ev["structural_new_lesion_component"] = (
    ev["wholebody_n_newlyappearing"] > 0
)

ev["empirical_nonnew_discordance"] = (
    ev["state_discordant_bool"]
    & ~ev["structural_new_lesion_component"]
)

ev["concordant"] = (
    ~ev["state_discordant_bool"]
)


# ============================================================
# CRITICAL IDENTITIES
# ============================================================

assert len(ev) == 285
assert ev["patient_id"].nunique() == 285

# A target-restricted baseline-defined subset cannot contain
# an incident NEWLYAPPEARING lesion.
assert (
    ev["target_n_newlyappearing"] == 0
).all()

# Every patient with a whole-body new lesion must be
# state-discordant because target state cannot be
# incident_new_lesion_state.
assert (
    ev.loc[
        ev["structural_new_lesion_component"],
        "state_discordant_bool",
    ]
).all()

# "missed_new_lesion_signal" is therefore an identity,
# not an independent empirical endpoint.
assert (
    ev["missed_new_bool"]
    ==
    ev["structural_new_lesion_component"]
).all()

# Structural + empirical components must reconstruct
# total state discordance exactly.
assert (
    ev["state_discordant_bool"]
    ==
    (
        ev["structural_new_lesion_component"]
        | ev["empirical_nonnew_discordance"]
    )
).all()

# They are mutually exclusive.
assert not (
    ev["structural_new_lesion_component"]
    & ev["empirical_nonnew_discordance"]
).any()


# ============================================================
# SUMMARY
# ============================================================

def summarize(g, subset_name):

    n = len(g)

    total_n = int(
        g["state_discordant_bool"].sum()
    )

    structural_n = int(
        g[
            "structural_new_lesion_component"
        ].sum()
    )

    empirical_n = int(
        g[
            "empirical_nonnew_discordance"
        ].sum()
    )

    concordant_n = int(
        g["concordant"].sum()
    )

    assert (
        structural_n
        + empirical_n
        == total_n
    )

    assert (
        concordant_n
        + total_n
        == n
    )

    return {
        "subset": subset_name,
        "n_target_evaluable": n,

        "total_state_discordance_n":
            total_n,
        "total_state_discordance_rate":
            total_n / n,

        "structural_new_lesion_n":
            structural_n,
        "structural_new_lesion_rate":
            structural_n / n,

        "empirical_nonnew_discordance_n":
            empirical_n,
        "empirical_nonnew_discordance_rate":
            empirical_n / n,

        "concordant_n":
            concordant_n,
        "concordant_rate":
            concordant_n / n,

        "structural_fraction_of_all_discordant":
            (
                structural_n / total_n
                if total_n > 0
                else np.nan
            ),

        "empirical_fraction_of_all_discordant":
            (
                empirical_n / total_n
                if total_n > 0
                else np.nan
            ),
    }


rows = [
    summarize(
        ev,
        "full",
    ),
    summarize(
        ev[ev["split"] == "development"],
        "development",
    ),
    summarize(
        ev[ev["split"] == "locked_test"],
        "locked_test",
    ),
]

summary = pd.DataFrame(rows)


# ============================================================
# EXPECTED PRIMARY CHECKS
# ============================================================

full = summary[
    summary["subset"] == "full"
].iloc[0]

assert int(
    full["total_state_discordance_n"]
) == 151

assert int(
    full["structural_new_lesion_n"]
) == 56

assert int(
    full["empirical_nonnew_discordance_n"]
) == 95

assert abs(
    full["total_state_discordance_rate"]
    - 151 / 285
) < 1e-12

assert abs(
    full["structural_new_lesion_rate"]
    - 56 / 285
) < 1e-12

assert abs(
    full["empirical_nonnew_discordance_rate"]
    - 95 / 285
) < 1e-12


# ============================================================
# SAVE
# ============================================================

summary.to_csv(
    OUT_CSV,
    index=False,
)

ev[
    [
        "patient_id",
        "split",
        "state_discordant_bool",
        "wholebody_n_newlyappearing",
        "target_n_newlyappearing",
        "structural_new_lesion_component",
        "empirical_nonnew_discordance",
        "concordant",
    ]
].to_csv(
    OUT_PATIENT,
    index=False,
)


with open(
    OUT_TXT,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "Definitional vs empirical discordance decomposition\n"
    )

    f.write("=" * 72 + "\n\n")

    f.write(
        "Definition:\n"
        "The new-lesion component is structurally guaranteed "
        "because NEWLYAPPEARING lesions are absent at baseline "
        "and therefore cannot belong to the baseline-defined "
        "target subset.\n\n"
    )

    for _, r in summary.iterrows():

        f.write(
            f"[{r['subset'].upper()}]\n"
        )

        f.write(
            f"N = {int(r['n_target_evaluable'])}\n"
        )

        f.write(
            "Total state discordance: "
            f"{int(r['total_state_discordance_n'])}/"
            f"{int(r['n_target_evaluable'])} "
            f"= {r['total_state_discordance_rate']:.6f}\n"
        )

        f.write(
            "Structural new-lesion component: "
            f"{int(r['structural_new_lesion_n'])}/"
            f"{int(r['n_target_evaluable'])} "
            f"= {r['structural_new_lesion_rate']:.6f}\n"
        )

        f.write(
            "Empirical non-new-lesion discordance: "
            f"{int(r['empirical_nonnew_discordance_n'])}/"
            f"{int(r['n_target_evaluable'])} "
            f"= {r['empirical_nonnew_discordance_rate']:.6f}\n"
        )

        f.write(
            "Structural fraction of all discordant patients: "
            f"{r['structural_fraction_of_all_discordant']:.6f}\n"
        )

        f.write("\n")


print("=" * 100)
print("DEFINITIONAL vs EMPIRICAL DISCORDANCE")
print("=" * 100)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nSaved:")
print(OUT_CSV)
print(OUT_PATIENT)
print(OUT_TXT)
