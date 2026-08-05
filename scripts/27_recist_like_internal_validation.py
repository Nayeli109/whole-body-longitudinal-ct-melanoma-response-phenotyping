from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

try:
    import nibabel as nib
except Exception:
    nib = None

try:
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
except Exception:
    ConvexHull = None
    pdist = None

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
DATA_ROOT = BASE / "data" / "external" / "Longitudinal_CT_v2"

LONG = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"
TRAJ = BASE / "results" / "longitudinal_mil" / "22_patient_burden_trajectory_monitoring.csv"
SPLIT = BASE / "results" / "validation" / "locked_holdout" / "26_locked_patient_holdout_split.csv"

OUT = BASE / "results" / "validation" / "recist_like_internal"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 110)
print("Internal RECIST-like target-lesion validation")
print("=" * 110)
print("This is an automated RECIST-like surrogate, not clinical RECIST 1.1.")
print("It uses mask-derived approximate axial diameters when masks are available.")
print("=" * 110)

df = pd.read_csv(LONG)
traj = pd.read_csv(TRAJ)

for c in ["volume_bl_state", "volume_fu_state", "relative_volume_change"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["patient_id"] = df["patient_id"].astype(str)
df["topology_class"] = df["topology_class"].astype(str).str.upper()
df["lesion_type"] = df["lesion_type"].astype(str)

if "target_lesion" not in df.columns:
    raise ValueError("target_lesion column is missing.")

df["target_lesion_bool"] = (
    df["target_lesion"].astype(str).str.lower().isin(["true", "1", "t", "yes", "y"])
)

traj["patient_id"] = traj["patient_id"].astype(str)

if SPLIT.exists():
    split = pd.read_csv(SPLIT)[["patient_id", "split"]].copy()
    split["patient_id"] = split["patient_id"].astype(str)
else:
    split = pd.DataFrame({"patient_id": traj["patient_id"], "split": "all_only"})

# -----------------------------
# Utilities
# -----------------------------
def safe_float(x, default=np.nan):
    try:
        if pd.isna(x):
            return default
        s = str(x).strip()
        if s == "":
            return default
        return float(s)
    except Exception:
        return default

def label_to_int(x):
    v = safe_float(x, np.nan)
    if not np.isfinite(v):
        return None
    return int(round(v))

def equiv_sphere_diameter_mm(volume_mm3):
    v = safe_float(volume_mm3, np.nan)
    if not np.isfinite(v) or v <= 0:
        return 0.0
    return float((6.0 * v / np.pi) ** (1.0 / 3.0))

def normalize_token(x):
    if x is None or pd.isna(x):
        return ""
    return str(x).strip().lower().replace("\\", "/").split("/")[-1].replace(".nii.gz", "").replace(".nii", "")

# -----------------------------
# Build mask index
# -----------------------------
mask_files = []
if nib is not None and DATA_ROOT.exists():
    mask_files = [
        p for p in DATA_ROOT.rglob("*")
        if p.is_file()
        and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))
        and ("mask" in p.name.lower() or "label" in p.name.lower())
    ]

print(f"NIfTI mask-like files indexed: {len(mask_files)}")

mask_index = []
for p in mask_files:
    name = normalize_token(p.name)
    mask_index.append((name, p))

find_cache = {}

def find_mask_file(img_id, patient_id=None, phase=None):
    key = (str(img_id), str(patient_id), str(phase))
    if key in find_cache:
        return find_cache[key]

    # Direct path support.
    if img_id is not None and not pd.isna(img_id):
        maybe = Path(str(img_id))
        if maybe.exists():
            find_cache[key] = maybe
            return maybe

    token = normalize_token(img_id)
    pid_token = normalize_token(patient_id)
    phase_token = normalize_token(phase)

    candidates = []

    if token:
        for name, p in mask_index:
            if token in name:
                score = 0
                if phase_token and phase_token in name:
                    score += 3
                if pid_token and pid_token in name:
                    score += 1
                candidates.append((score, len(name), p))

    # Fallback by patient + phase only.
    if not candidates and pid_token:
        for name, p in mask_index:
            if pid_token in name:
                score = 0
                if phase_token and phase_token in name:
                    score += 3
                candidates.append((score, len(name), p))

    if candidates:
        candidates = sorted(candidates, key=lambda z: (-z[0], z[1], str(z[2])))
        find_cache[key] = candidates[0][2]
        return candidates[0][2]

    find_cache[key] = None
    return None

def max_axial_diameter_for_label(mask_data, label, spacing):
    if label is None:
        return np.nan

    coords = np.argwhere(mask_data == label)
    if coords.shape[0] == 0:
        return np.nan

    sx, sy = float(spacing[0]), float(spacing[1])
    max_d = 0.0

    # Assume array axes x, y, z. Axial plane approximated by x-y slices over z.
    z_values = np.unique(coords[:, 2])
    for z in z_values:
        pts = coords[coords[:, 2] == z][:, :2]
        if pts.shape[0] == 1:
            d = max(sx, sy)
        elif pts.shape[0] == 2:
            xy = pts.astype(float) * np.array([sx, sy])
            d = float(np.linalg.norm(xy[0] - xy[1]))
        else:
            xy = pts.astype(float) * np.array([sx, sy])
            try:
                if ConvexHull is not None and pdist is not None and xy.shape[0] >= 4:
                    hull = ConvexHull(xy)
                    xy_h = xy[hull.vertices]
                    if xy_h.shape[0] > 1:
                        d = float(np.max(pdist(xy_h)))
                    else:
                        d = 0.0
                elif pdist is not None and xy.shape[0] <= 3000:
                    d = float(np.max(pdist(xy)))
                else:
                    xmin, ymin = xy.min(axis=0)
                    xmax, ymax = xy.max(axis=0)
                    d = float(np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2))
            except Exception:
                xmin, ymin = xy.min(axis=0)
                xmax, ymax = xy.max(axis=0)
                d = float(np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2))

        if d > max_d:
            max_d = d

    return float(max_d)

# -----------------------------
# Diameter extraction request table
# -----------------------------
requests = []
diam_bl = np.full(len(df), np.nan, dtype=float)
diam_fu = np.full(len(df), np.nan, dtype=float)
src_bl = np.array([""] * len(df), dtype=object)
src_fu = np.array([""] * len(df), dtype=object)

for idx, r in df.iterrows():
    topo = r["topology_class"]
    lesion_label = label_to_int(r.get("lesion_id"))

    # Baseline diameter.
    if topo == "NEWLYAPPEARING":
        diam_bl[idx] = 0.0
        src_bl[idx] = "zero_newlyappearing_baseline"
    else:
        mask_path = find_mask_file(r.get("img_id_bl", ""), r.get("patient_id", ""), "bl")
        if mask_path is not None and lesion_label is not None:
            requests.append({
                "idx": idx,
                "timepoint": "bl",
                "mask_path": str(mask_path),
                "label": lesion_label,
            })
        else:
            diam_bl[idx] = equiv_sphere_diameter_mm(r.get("volume_bl_state"))
            src_bl[idx] = "volume_equivalent_fallback"

    # Follow-up diameter.
    if topo == "DISAPPEARING":
        diam_fu[idx] = 0.0
        src_fu[idx] = "zero_disappearing_followup"
    else:
        if topo == "MERGING" and "merged_into" in df.columns:
            fu_label = label_to_int(r.get("merged_into"))
            if fu_label is None:
                fu_label = lesion_label
        else:
            fu_label = lesion_label

        mask_path = find_mask_file(r.get("img_id_fu", ""), r.get("patient_id", ""), "fu")
        if mask_path is not None and fu_label is not None:
            requests.append({
                "idx": idx,
                "timepoint": "fu",
                "mask_path": str(mask_path),
                "label": fu_label,
            })
        else:
            diam_fu[idx] = equiv_sphere_diameter_mm(r.get("volume_fu_state"))
            src_fu[idx] = "volume_equivalent_fallback"

req = pd.DataFrame(requests)
print(f"Diameter mask requests: {len(req)}")

# -----------------------------
# Compute mask diameters grouped by mask file
# -----------------------------
if len(req) > 0 and nib is not None:
    grouped = req.groupby("mask_path")
    print(f"Unique masks to read: {len(grouped)}")

    for k, (mask_path, g) in enumerate(grouped, start=1):
        if k == 1 or k % 50 == 0:
            print(f"Reading mask {k}/{len(grouped)}: {mask_path}", flush=True)

        try:
            img = nib.load(mask_path)
            data = np.asanyarray(img.dataobj)
            data = np.rint(data).astype(np.int32)
            spacing = img.header.get_zooms()[:3]
        except Exception as e:
            # fallback later
            continue

        labels = sorted(set(int(x) for x in g["label"].values if pd.notna(x)))
        diameter_by_label = {}
        for lab in labels:
            diameter_by_label[lab] = max_axial_diameter_for_label(data, lab, spacing)

        for _, rr in g.iterrows():
            idx = int(rr["idx"])
            tp = rr["timepoint"]
            lab = int(rr["label"])
            d = diameter_by_label.get(lab, np.nan)

            if np.isfinite(d) and d > 0:
                if tp == "bl":
                    diam_bl[idx] = d
                    src_bl[idx] = "mask_axial_diameter"
                else:
                    diam_fu[idx] = d
                    src_fu[idx] = "mask_axial_diameter"

# Fill unresolved with volume-equivalent fallback.
for idx, r in df.iterrows():
    if not np.isfinite(diam_bl[idx]):
        diam_bl[idx] = equiv_sphere_diameter_mm(r.get("volume_bl_state"))
        src_bl[idx] = "volume_equivalent_fallback_after_mask"
    if not np.isfinite(diam_fu[idx]):
        diam_fu[idx] = equiv_sphere_diameter_mm(r.get("volume_fu_state"))
        src_fu[idx] = "volume_equivalent_fallback_after_mask"

df["diameter_bl_mm"] = diam_bl
df["diameter_fu_mm"] = diam_fu
df["diameter_bl_source"] = src_bl
df["diameter_fu_source"] = src_fu

diam_path = OUT / "27_lesion_recist_like_diameters.csv"
df.to_csv(diam_path, index=False)

# -----------------------------
# RECIST-like target selection and classification
# -----------------------------
def select_recist_targets(g, mode):
    base = g[
        (g["topology_class"] != "NEWLYAPPEARING") &
        (g["diameter_bl_mm"].fillna(0) > 0)
    ].copy()

    if mode == "annotated_target_capped":
        base = base[base["target_lesion_bool"]].copy()
    elif mode == "auto_largest5_capped":
        pass
    else:
        raise ValueError(mode)

    if len(base) == 0:
        return base

    base = base.sort_values("diameter_bl_mm", ascending=False)
    selected_idx = []
    organ_counts = defaultdict(int)

    for idx, r in base.iterrows():
        organ = str(r["lesion_type"])
        if organ_counts[organ] >= 2:
            continue
        selected_idx.append(idx)
        organ_counts[organ] += 1
        if len(selected_idx) >= 5:
            break

    return base.loc[selected_idx].copy()

def classify_recist_like(sum_bl, sum_fu, any_new, selected_n):
    if selected_n == 0 or not np.isfinite(sum_bl) or sum_bl <= 0:
        return "not_evaluable"

    absolute_change = sum_fu - sum_bl
    relative_change = absolute_change / sum_bl

    if any_new:
        return "PD"
    if sum_fu <= 0:
        return "CR"
    if relative_change <= -0.30:
        return "PR"
    if relative_change >= 0.20 and absolute_change >= 5.0:
        return "PD"
    return "SD"

patient_rows = []

for mode in ["annotated_target_capped", "auto_largest5_capped"]:
    for pid, g in df.groupby("patient_id"):
        selected = select_recist_targets(g, mode)

        sum_bl = float(selected["diameter_bl_mm"].sum()) if len(selected) else np.nan
        sum_fu = float(selected["diameter_fu_mm"].sum()) if len(selected) else np.nan
        abs_change = sum_fu - sum_bl if np.isfinite(sum_bl) and np.isfinite(sum_fu) else np.nan
        rel_change = abs_change / sum_bl if np.isfinite(sum_bl) and sum_bl > 0 else np.nan

        any_new_wholebody = bool((g["topology_class"] == "NEWLYAPPEARING").any())

        # Diameter-only target response and RECIST-like response including new lesions.
        target_diameter_only_class = classify_recist_like(sum_bl, sum_fu, False, len(selected))
        recist_like_class = classify_recist_like(sum_bl, sum_fu, any_new_wholebody, len(selected))

        topo_sel = selected["topology_class"].value_counts().to_dict() if len(selected) else {}
        selected_mixed = int(
            topo_sel.get("DISAPPEARING", 0) > 0 and
            (topo_sel.get("UNCHANGED", 0) + topo_sel.get("MERGING", 0) + topo_sel.get("NEWLYAPPEARING", 0)) > 0
        )

        patient_rows.append({
            "patient_id": pid,
            "selection_mode": mode,
            "selected_n": len(selected),
            "selected_organs": ";".join(sorted(selected["lesion_type"].astype(str).unique())) if len(selected) else "",
            "selected_lesion_ids": ";".join(selected["lesion_id"].astype(str).tolist()) if len(selected) else "",
            "sum_diameter_bl_mm": sum_bl,
            "sum_diameter_fu_mm": sum_fu,
            "absolute_diameter_change_mm": abs_change,
            "relative_diameter_change": rel_change,
            "any_new_lesion_wholebody": int(any_new_wholebody),
            "selected_target_mixed_pattern": selected_mixed,
            "target_diameter_only_class": target_diameter_only_class,
            "recist_like_class_with_new_lesions": recist_like_class,
        })

recist = pd.DataFrame(patient_rows)

whole = traj[[
    "patient_id",
    "monitoring_state",
    "mixed_response",
    "incident_or_progression",
    "matched_relative_burden_change",
    "n_newlyappearing",
]].copy()

recist = recist.merge(whole, on="patient_id", how="left")
recist = recist.merge(split[["patient_id", "split"]], on="patient_id", how="left")
recist["split"] = recist["split"].fillna("all_only")

def wholebody_reduced_state(row):
    if int(row["incident_or_progression"]) == 1:
        return "PD_like"
    if int(row["mixed_response"]) == 1:
        return "MIXED_like"
    rel = safe_float(row["matched_relative_burden_change"])
    if np.isfinite(rel) and rel <= -0.30:
        return "PR_like"
    return "SD_like"

def recist_reduced_state(cls):
    if cls == "PD":
        return "PD_like"
    if cls in ["CR", "PR"]:
        return "PR_like"
    if cls == "SD":
        return "SD_like"
    return "not_evaluable"

recist["wholebody_reduced_state"] = recist.apply(wholebody_reduced_state, axis=1)
recist["recist_reduced_state_with_new"] = recist["recist_like_class_with_new_lesions"].apply(recist_reduced_state)
recist["target_diameter_only_reduced_state"] = recist["target_diameter_only_class"].apply(recist_reduced_state)

recist["recist_state_discordant_with_new"] = (
    recist["recist_reduced_state_with_new"] != recist["wholebody_reduced_state"]
) & (recist["recist_reduced_state_with_new"] != "not_evaluable")

recist["target_diameter_only_state_discordant"] = (
    recist["target_diameter_only_reduced_state"] != recist["wholebody_reduced_state"]
) & (recist["target_diameter_only_reduced_state"] != "not_evaluable")

recist["hidden_wholebody_incident_progression_vs_recist_with_new"] = (
    (recist["incident_or_progression"].astype(int) == 1) &
    (recist["recist_like_class_with_new_lesions"] != "PD") &
    (recist["recist_like_class_with_new_lesions"] != "not_evaluable")
)

recist["hidden_wholebody_incident_progression_vs_target_diameter_only"] = (
    (recist["incident_or_progression"].astype(int) == 1) &
    (recist["target_diameter_only_class"] != "PD") &
    (recist["target_diameter_only_class"] != "not_evaluable")
)

recist["missed_wholebody_mixed_response_vs_recist_with_new"] = (
    (recist["mixed_response"].astype(int) == 1) &
    (recist["selected_target_mixed_pattern"].astype(int) == 0) &
    (recist["recist_like_class_with_new_lesions"] != "not_evaluable")
)

recist_path = OUT / "27_patient_recist_like_internal_response.csv"
recist.to_csv(recist_path, index=False)

# -----------------------------
# Summaries
# -----------------------------
def bootstrap_rate_ci(vals, n_boot=5000, seed=20260729):
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(rng.choice(x, size=len(x), replace=True).mean())
    boots = np.asarray(boots)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

metrics = [
    "recist_state_discordant_with_new",
    "target_diameter_only_state_discordant",
    "hidden_wholebody_incident_progression_vs_recist_with_new",
    "hidden_wholebody_incident_progression_vs_target_diameter_only",
    "missed_wholebody_mixed_response_vs_recist_with_new",
]

summary_rows = []
for mode in recist["selection_mode"].unique():
    sub_mode = recist[recist["selection_mode"] == mode].copy()
    for split_name in ["all", "development", "locked_test"]:
        if split_name == "all":
            sub = sub_mode.copy()
        else:
            sub = sub_mode[sub_mode["split"] == split_name].copy()

        evaluable = sub[sub["recist_like_class_with_new_lesions"] != "not_evaluable"].copy()

        for m in metrics:
            mean, lo, hi = bootstrap_rate_ci(evaluable[m].astype(float).values)
            summary_rows.append({
                "selection_mode": mode,
                "split": split_name,
                "metric": m,
                "n_evaluable": len(evaluable),
                "n_cases": int(evaluable[m].sum()) if len(evaluable) else 0,
                "rate_percent": 100 * mean,
                "ci_low_percent": 100 * lo,
                "ci_high_percent": 100 * hi,
            })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT / "27_recist_like_internal_discordance_rates.csv", index=False)

# Crosstabs for locked-test annotated target mode.
locked_ann = recist[
    (recist["selection_mode"] == "annotated_target_capped") &
    (recist["split"] == "locked_test") &
    (recist["recist_like_class_with_new_lesions"] != "not_evaluable")
].copy()

ct_class = pd.crosstab(
    locked_ann["recist_like_class_with_new_lesions"],
    locked_ann["wholebody_reduced_state"],
    rownames=["RECIST_like_with_new"],
    colnames=["wholebody_reduced_state"],
    dropna=False,
)
ct_class.to_csv(OUT / "27_locked_test_recist_like_vs_wholebody_crosstab.csv")

ct_target_only = pd.crosstab(
    locked_ann["target_diameter_only_class"],
    locked_ann["wholebody_reduced_state"],
    rownames=["target_diameter_only_class"],
    colnames=["wholebody_reduced_state"],
    dropna=False,
)
ct_target_only.to_csv(OUT / "27_locked_test_target_diameter_only_vs_wholebody_crosstab.csv")

diam_source_summary = pd.DataFrame({
    "diameter_bl_source": df["diameter_bl_source"].value_counts(),
}).reset_index().rename(columns={"index": "source", "diameter_bl_source": "n_bl"})
fu_source_summary = df["diameter_fu_source"].value_counts().rename_axis("source").reset_index(name="n_fu")
diam_source_summary = diam_source_summary.merge(fu_source_summary, on="source", how="outer").fillna(0)
diam_source_summary.to_csv(OUT / "27_diameter_source_summary.csv", index=False)

summary = []
summary.append("=" * 110)
summary.append("Internal RECIST-like target-lesion validation")
summary.append("=" * 110)
summary.append("")
summary.append("Important wording:")
summary.append("- This is an automated RECIST-like surrogate, not clinical RECIST 1.1.")
summary.append("- Target-lesion selection is capped at 5 total lesions and 2 per organ.")
summary.append("- Response uses mask-derived approximate axial diameters when available, with volume-equivalent fallback.")
summary.append("- The RECIST-like-with-new-lesions comparator includes whole-body new lesion presence as PD.")
summary.append("- The target-diameter-only comparator excludes new lesions and is used only to quantify target-diameter information loss.")
summary.append("")
summary.append(f"Lesion diameter table: {diam_path}")
summary.append(f"Patient RECIST-like response table: {recist_path}")
summary.append("")
summary.append("Diameter source summary:")
summary.append(diam_source_summary.to_string(index=False))
summary.append("")
summary.append("Discordance rates:")
summary.append(summary_df.to_string(index=False))
summary.append("")
summary.append("Locked-test RECIST-like-with-new-lesions vs whole-body crosstab, annotated targets:")
summary.append(ct_class.to_string())
summary.append("")
summary.append("Locked-test target-diameter-only vs whole-body crosstab, annotated targets:")
summary.append(ct_target_only.to_string())
summary.append("")
summary.append("=" * 110)

summary_path = OUT / "27_recist_like_internal_validation_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary))
