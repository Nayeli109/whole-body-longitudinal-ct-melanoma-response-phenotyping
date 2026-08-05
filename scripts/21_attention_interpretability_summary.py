from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
OUT = BASE / "results" / "longitudinal_mil"
OUT.mkdir(parents=True, exist_ok=True)

endpoints = ["mixed_response", "incident_or_progression"]
records = []

for endpoint in endpoints:
    path = OUT / f"attention_mil_{endpoint}" / f"19_attention_mil_{endpoint}_lesion_attention_weights.csv"
    if not path.exists():
        print(f"Missing: {path}")
        continue

    df = pd.read_csv(path)

    for c in ["attention_weight", "volume_bl_state", "volume_fu_state", "delta_log_volume", "relative_volume_change", "patient_y_prob"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["abs_delta_log_volume"] = df["delta_log_volume"].abs()
    df["lesion_type"] = df["lesion_type"].astype(str)
    df["topology_class"] = df["topology_class"].astype(str)
    df["response_phenotype"] = df["response_phenotype"].astype(str)

    # Save enriched attention file.
    df.to_csv(OUT / f"21_attention_enriched_{endpoint}.csv", index=False)

    # Attention by topology.
    topo = df.groupby("topology_class").agg(
        n_lesions=("attention_weight", "count"),
        n_patients=("patient_id", "nunique"),
        mean_attention=("attention_weight", "mean"),
        median_attention=("attention_weight", "median"),
        q75_attention=("attention_weight", lambda x: x.quantile(0.75)),
        max_attention=("attention_weight", "max"),
        mean_abs_delta_log_volume=("abs_delta_log_volume", "mean"),
        median_abs_delta_log_volume=("abs_delta_log_volume", "median"),
    ).reset_index()
    topo["endpoint"] = endpoint
    topo.to_csv(OUT / f"21_attention_by_topology_{endpoint}.csv", index=False)

    # Attention by response phenotype.
    pheno = df.groupby("response_phenotype").agg(
        n_lesions=("attention_weight", "count"),
        n_patients=("patient_id", "nunique"),
        mean_attention=("attention_weight", "mean"),
        median_attention=("attention_weight", "median"),
        q75_attention=("attention_weight", lambda x: x.quantile(0.75)),
        max_attention=("attention_weight", "max"),
        mean_abs_delta_log_volume=("abs_delta_log_volume", "mean"),
        median_abs_delta_log_volume=("abs_delta_log_volume", "median"),
    ).reset_index()
    pheno["endpoint"] = endpoint
    pheno.to_csv(OUT / f"21_attention_by_response_phenotype_{endpoint}.csv", index=False)

    # Attention by organ.
    organ = df.groupby("lesion_type").agg(
        n_lesions=("attention_weight", "count"),
        n_patients=("patient_id", "nunique"),
        mean_attention=("attention_weight", "mean"),
        median_attention=("attention_weight", "median"),
        q75_attention=("attention_weight", lambda x: x.quantile(0.75)),
        max_attention=("attention_weight", "max"),
        mean_abs_delta_log_volume=("abs_delta_log_volume", "mean"),
        median_abs_delta_log_volume=("abs_delta_log_volume", "median"),
    ).reset_index().sort_values("n_lesions", ascending=False)
    organ["endpoint"] = endpoint
    organ.to_csv(OUT / f"21_attention_by_organ_{endpoint}.csv", index=False)

    # Per-patient attention entropy.
    def norm_entropy(x):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        x = x[x > 0]
        if len(x) <= 1:
            return 0.0
        p = x / x.sum()
        return float(-(p * np.log(p)).sum() / np.log(len(p)))

    patient = df.groupby("patient_id").agg(
        n_lesions=("attention_weight", "count"),
        patient_y_true=("patient_y_true", "first"),
        patient_y_prob=("patient_y_prob", "first"),
        max_attention=("attention_weight", "max"),
        attention_entropy=("attention_weight", norm_entropy),
        dominant_lesion_type=("lesion_type", lambda x: x.iloc[df.loc[x.index, "attention_weight"].idxmax() - df.index.min()] if False else ""),
    ).reset_index()

    # Safer dominant lesion metadata extraction.
    dominant_rows = []
    for pid, g in df.groupby("patient_id"):
        idx = g["attention_weight"].idxmax()
        r = df.loc[idx]
        dominant_rows.append({
            "patient_id": pid,
            "dominant_lesion_id": r["lesion_id"],
            "dominant_lesion_type": r["lesion_type"],
            "dominant_topology_class": r["topology_class"],
            "dominant_response_phenotype": r["response_phenotype"],
            "dominant_attention": r["attention_weight"],
            "dominant_delta_log_volume": r["delta_log_volume"],
            "dominant_relative_volume_change": r["relative_volume_change"],
        })

    dom = pd.DataFrame(dominant_rows)
    patient = patient.drop(columns=["dominant_lesion_type"], errors="ignore").merge(dom, on="patient_id", how="left")
    patient["endpoint"] = endpoint
    patient.to_csv(OUT / f"21_patient_attention_entropy_{endpoint}.csv", index=False)

    # Spearman correlations.
    corr_rows = []
    for var in ["abs_delta_log_volume", "delta_log_volume", "relative_volume_change", "volume_bl_state", "volume_fu_state"]:
        tmp = df[["attention_weight", var]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(tmp) >= 10:
            rho, p = spearmanr(tmp["attention_weight"], tmp[var])
            corr_rows.append({
                "endpoint": endpoint,
                "variable": var,
                "n": len(tmp),
                "spearman_rho": rho,
                "p_value": p,
            })

    corr = pd.DataFrame(corr_rows)
    corr.to_csv(OUT / f"21_attention_spearman_correlations_{endpoint}.csv", index=False)

    # Kruskal tests for attention by topology and phenotype.
    test_rows = []
    for group_col in ["topology_class", "response_phenotype", "lesion_type"]:
        groups = []
        names = []
        for name, g in df.groupby(group_col):
            vals = g["attention_weight"].replace([np.inf, -np.inf], np.nan).dropna().values
            if len(vals) >= 10:
                groups.append(vals)
                names.append(str(name))
        if len(groups) >= 2:
            stat, p = kruskal(*groups)
            test_rows.append({
                "endpoint": endpoint,
                "grouping": group_col,
                "groups_included": ", ".join(names),
                "h_statistic": stat,
                "p_value": p,
            })

    tests = pd.DataFrame(test_rows)
    tests.to_csv(OUT / f"21_attention_group_tests_{endpoint}.csv", index=False)

    records.append({
        "endpoint": endpoint,
        "n_attention_rows": len(df),
        "n_patients": df["patient_id"].nunique(),
        "single_lesion_patients": int((patient["n_lesions"] == 1).sum()),
        "multi_lesion_patients": int((patient["n_lesions"] > 1).sum()),
        "median_attention_entropy_all": patient["attention_entropy"].median(),
        "mean_attention_entropy_all": patient["attention_entropy"].mean(),
        "median_max_attention": patient["max_attention"].median(),
        "mean_max_attention": patient["max_attention"].mean(),
    })

summary_df = pd.DataFrame(records)
summary_df.to_csv(OUT / "21_attention_interpretability_overall_summary.csv", index=False)

summary = []
summary.append("=" * 110)
summary.append("Attention-MIL interpretability summary")
summary.append("=" * 110)
summary.append("")
summary.append(summary_df.to_string(index=False))
summary.append("")
summary.append("Interpretation:")
summary.append("- Very high max attention or low attention entropy means the model usually selects one dominant lesion per patient.")
summary.append("- This is useful only if dominant lesions correspond to clinically meaningful phenotypes such as new lesions, progressing lesions, or disappearing lesions.")
summary.append("- Use the by-topology, by-phenotype, and by-organ CSVs for manuscript figures.")
summary.append("=" * 110)

summary_path = OUT / "21_attention_interpretability_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
