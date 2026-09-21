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

OUTDIR = (
    BASE
    / "results/validation/b4_development_locked"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUT_SUMMARY = (
    OUTDIR
    / "44_b4_development_locked_summary.csv"
)

OUT_COMPARISON = (
    OUTDIR
    / "44_b4_development_locked_comparison.csv"
)


df = pd.read_csv(INPUT)

# ============================================================
# TARGET-EVALUABLE POPULATION
# ============================================================

eligible = (
    df["has_target_lesions"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "t", "yes", "y"])
)

dfe = df[eligible].copy()

# Frozen cohort guardrails.
assert len(df) == 298
assert len(dfe) == 285

assert (
    (dfe["split"] == "development").sum()
    == 200
)

assert (
    (dfe["split"] == "locked_test").sum()
    == 85
)


ENDPOINTS = [
    "state_discordant",
    "missed_wholebody_mixed_response",
    "missed_new_lesion_signal",
    "missed_non_target_progression_signal",
    "hidden_wholebody_incident_or_progression",
]


def as_bool(s):

    if s.dtype == bool:
        return s.astype(bool)

    x = (
        s.astype(str)
        .str.strip()
        .str.lower()
    )

    out = pd.Series(
        np.nan,
        index=s.index,
        dtype=object,
    )

    out[
        x.isin(
            ["true", "1", "t", "yes", "y"]
        )
    ] = True

    out[
        x.isin(
            ["false", "0", "f", "no", "n"]
        )
    ] = False

    return out


groups = {
    "full":
        dfe,

    "development":
        dfe[
            dfe["split"]
            == "development"
        ],

    "locked_test":
        dfe[
            dfe["split"]
            == "locked_test"
        ],
}


rows = []

for subset, g in groups.items():

    for endpoint in ENDPOINTS:

        b = as_bool(
            g[endpoint]
        )

        assert b.notna().all()

        n = len(g)

        events = int(
            (b == True).sum()
        )

        rate = events / n

        rows.append({
            "subset":
                subset,

            "endpoint":
                endpoint,

            "target_evaluable_n":
                n,

            "events":
                events,

            "rate":
                rate,

            "percent":
                100.0 * rate,
        })


summary = pd.DataFrame(
    rows
)


# ============================================================
# HARD EXPECTED COUNTS
# ============================================================

expected = {
    (
        "full",
        "state_discordant",
    ):
        (151, 285),

    (
        "development",
        "state_discordant",
    ):
        (105, 200),

    (
        "locked_test",
        "state_discordant",
    ):
        (46, 85),

    (
        "full",
        "missed_wholebody_mixed_response",
    ):
        (103, 285),

    (
        "development",
        "missed_wholebody_mixed_response",
    ):
        (63, 200),

    (
        "locked_test",
        "missed_wholebody_mixed_response",
    ):
        (40, 85),

    (
        "full",
        "missed_new_lesion_signal",
    ):
        (56, 285),

    (
        "development",
        "missed_new_lesion_signal",
    ):
        (39, 200),

    (
        "locked_test",
        "missed_new_lesion_signal",
    ):
        (17, 85),

    (
        "full",
        "missed_non_target_progression_signal",
    ):
        (32, 285),

    (
        "development",
        "missed_non_target_progression_signal",
    ):
        (24, 200),

    (
        "locked_test",
        "missed_non_target_progression_signal",
    ):
        (8, 85),

    (
        "full",
        "hidden_wholebody_incident_or_progression",
    ):
        (25, 285),

    (
        "development",
        "hidden_wholebody_incident_or_progression",
    ):
        (18, 200),

    (
        "locked_test",
        "hidden_wholebody_incident_or_progression",
    ):
        (7, 85),
}


for key, value in expected.items():

    subset, endpoint = key
    expected_events, expected_n = value

    r = summary[
        (
            summary["subset"]
            == subset
        )
        &
        (
            summary["endpoint"]
            == endpoint
        )
    ].iloc[0]

    assert int(
        r["events"]
    ) == expected_events

    assert int(
        r["target_evaluable_n"]
    ) == expected_n


# ============================================================
# DEVELOPMENT vs LOCKED
# ============================================================

comparison_rows = []

for endpoint in ENDPOINTS:

    dev = summary[
        (
            summary["subset"]
            == "development"
        )
        &
        (
            summary["endpoint"]
            == endpoint
        )
    ].iloc[0]

    locked = summary[
        (
            summary["subset"]
            == "locked_test"
        )
        &
        (
            summary["endpoint"]
            == endpoint
        )
    ].iloc[0]

    comparison_rows.append({
        "endpoint":
            endpoint,

        "development_events":
            int(dev["events"]),

        "development_n":
            int(dev["target_evaluable_n"]),

        "development_percent":
            float(dev["percent"]),

        "locked_events":
            int(locked["events"]),

        "locked_n":
            int(locked["target_evaluable_n"]),

        "locked_percent":
            float(locked["percent"]),

        "locked_minus_development_pp":
            float(
                locked["percent"]
                - dev["percent"]
            ),
    })


comparison = pd.DataFrame(
    comparison_rows
)


summary.to_csv(
    OUT_SUMMARY,
    index=False,
)

comparison.to_csv(
    OUT_COMPARISON,
    index=False,
)


print(
    "=" * 100
)

print(
    "B4 — TARGET-EVALUABLE DEVELOPMENT vs LOCKED"
)

print(
    "=" * 100
)

print(
    "\nSUMMARY"
)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nDEVELOPMENT vs LOCKED"
)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print(
    "\nSaved:"
)

print(OUT_SUMMARY)
print(OUT_COMPARISON)
