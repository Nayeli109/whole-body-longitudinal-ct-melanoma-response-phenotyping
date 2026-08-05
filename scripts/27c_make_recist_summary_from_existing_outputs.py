from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
OUT = BASE / "results" / "validation" / "recist_like_internal"

diam_path = OUT / "27_lesion_recist_like_diameters.csv"
recist_path = OUT / "27_patient_recist_like_internal_response.csv"
rates_path = OUT / "27_recist_like_internal_discordance_rates.csv"
ct_recist_path = OUT / "27_locked_test_recist_like_vs_wholebody_crosstab.csv"
ct_target_path = OUT / "27_locked_test_target_diameter_only_vs_wholebody_crosstab.csv"

for p in [diam_path, recist_path, rates_path, ct_recist_path, ct_target_path]:
    if not p.exists():
        raise FileNotFoundError(f"Missing required output: {p}")

diam = pd.read_csv(diam_path)
recist = pd.read_csv(recist_path)
rates = pd.read_csv(rates_path)
ct_recist = pd.read_csv(ct_recist_path, index_col=0)
ct_target = pd.read_csv(ct_target_path, index_col=0)

# Robust diameter-source summary
bl = (
    diam["diameter_bl_source"]
    .fillna("missing")
    .value_counts()
    .rename_axis("source")
    .reset_index(name="n_bl")
)

fu = (
    diam["diameter_fu_source"]
    .fillna("missing")
    .value_counts()
    .rename_axis("source")
    .reset_index(name="n_fu")
)

src_summary = bl.merge(fu, on="source", how="outer").fillna(0)
src_summary["n_bl"] = src_summary["n_bl"].astype(int)
src_summary["n_fu"] = src_summary["n_fu"].astype(int)
src_summary.to_csv(OUT / "27_diameter_source_summary.csv", index=False)

# Helpful compact tables
class_counts = (
    recist.groupby(["selection_mode", "split", "recist_like_class_with_new_lesions"])
    .size()
    .reset_index(name="n")
    .sort_values(["selection_mode", "split", "recist_like_class_with_new_lesions"])
)

target_only_counts = (
    recist.groupby(["selection_mode", "split", "target_diameter_only_class"])
    .size()
    .reset_index(name="n")
    .sort_values(["selection_mode", "split", "target_diameter_only_class"])
)

selected_summary = (
    recist.groupby(["selection_mode", "split"])
    .agg(
        n_patients=("patient_id", "nunique"),
        median_selected_n=("selected_n", "median"),
        mean_selected_n=("selected_n", "mean"),
        n_not_evaluable=("recist_like_class_with_new_lesions", lambda x: int((x == "not_evaluable").sum())),
        n_PD_with_new=("recist_like_class_with_new_lesions", lambda x: int((x == "PD").sum())),
        n_PR_or_CR=("recist_like_class_with_new_lesions", lambda x: int(((x == "PR") | (x == "CR")).sum())),
        n_SD=("recist_like_class_with_new_lesions", lambda x: int((x == "SD").sum())),
    )
    .reset_index()
)

# Main manuscript-ready extraction
main = rates[
    (rates["selection_mode"] == "annotated_target_capped") &
    (rates["split"].isin(["all", "development", "locked_test"]))
].copy()

summary = []
summary.append("=" * 110)
summary.append("Internal RECIST-like target-lesion validation")
summary.append("=" * 110)
summary.append("")
summary.append("Status:")
summary.append("- The previous SLURM job completed the computationally expensive diameter extraction and generated all core CSV outputs.")
summary.append("- The job failed only during construction of the diameter-source summary table due to a pandas reset_index naming conflict.")
summary.append("- This file was reconstructed from the already generated outputs; no masks were recalculated.")
summary.append("")
summary.append("Important wording:")
summary.append("- This is an automated RECIST-like surrogate, not clinical RECIST 1.1.")
summary.append("- Target-lesion selection is capped at 5 total lesions and 2 per organ.")
summary.append("- Response uses mask-derived approximate axial diameters when available, with volume-equivalent fallback.")
summary.append("- The RECIST-like-with-new-lesions comparator includes whole-body new lesion presence as PD.")
summary.append("- The target-diameter-only comparator excludes new lesions and is used to quantify target-diameter information loss.")
summary.append("")
summary.append(f"Lesion diameter table: {diam_path}")
summary.append(f"Patient RECIST-like response table: {recist_path}")
summary.append(f"Discordance rate table: {rates_path}")
summary.append("")
summary.append("Diameter source summary:")
summary.append(src_summary.to_string(index=False))
summary.append("")
summary.append("Selected-lesion patient summary:")
summary.append(selected_summary.to_string(index=False))
summary.append("")
summary.append("RECIST-like class counts:")
summary.append(class_counts.to_string(index=False))
summary.append("")
summary.append("Target-diameter-only class counts:")
summary.append(target_only_counts.to_string(index=False))
summary.append("")
summary.append("Main discordance rates, annotated target capped mode:")
summary.append(main.to_string(index=False))
summary.append("")
summary.append("Locked-test RECIST-like-with-new-lesions vs whole-body crosstab, annotated targets:")
summary.append(ct_recist.to_string())
summary.append("")
summary.append("Locked-test target-diameter-only vs whole-body crosstab, annotated targets:")
summary.append(ct_target.to_string())
summary.append("")
summary.append("=" * 110)

summary_path = OUT / "27_recist_like_internal_validation_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
