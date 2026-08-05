from pathlib import Path
import os
import gc
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage, stats

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
DATA = BASE / "data" / "external" / "Longitudinal_CT_v2"
TABLES = BASE / "results" / "tables"
OUT = BASE / "results" / "features"
OUT.mkdir(parents=True, exist_ok=True)

cohort_path = TABLES / "modeling_cohort_baseline_lesions_with_folds.csv"
cohort = pd.read_csv(cohort_path)

# Optional testing limit:
# export MAX_GROUPS=5
MAX_GROUPS = os.environ.get("MAX_GROUPS")
MAX_GROUPS = int(MAX_GROUPS) if MAX_GROUPS not in [None, ""] else None

def parse_xyz(text):
    import re
    if pd.isna(text):
        return [np.nan, np.nan, np.nan]
    vals = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", str(text))
    vals = [float(v) for v in vals[:3]]
    while len(vals) < 3:
        vals.append(np.nan)
    return vals

def entropy_from_values(vals, bins=64, vmin=-1000, vmax=1500):
    if vals.size == 0:
        return np.nan
    hist, _ = np.histogram(vals, bins=bins, range=(vmin, vmax))
    s = hist.sum()
    if s == 0:
        return np.nan
    p = hist.astype(float) / s
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def safe_percentile(vals, q):
    if vals.size == 0:
        return np.nan
    return float(np.percentile(vals, q))

def safe_stat_features(vals, prefix):
    vals = vals.astype(np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            f"{prefix}_n": 0,
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_p25": np.nan,
            f"{prefix}_p75": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_iqr": np.nan,
            f"{prefix}_skew": np.nan,
            f"{prefix}_kurtosis": np.nan,
            f"{prefix}_entropy64": np.nan,
        }

    p25 = safe_percentile(vals, 25)
    p75 = safe_percentile(vals, 75)

    if vals.size >= 3 and np.nanstd(vals) > 1e-8:
        skew = float(stats.skew(vals, nan_policy="omit"))
        kurt = float(stats.kurtosis(vals, nan_policy="omit"))
    else:
        skew = np.nan
        kurt = np.nan

    return {
        f"{prefix}_n": int(vals.size),
        f"{prefix}_mean": float(np.mean(vals)),
        f"{prefix}_std": float(np.std(vals)),
        f"{prefix}_median": float(np.median(vals)),
        f"{prefix}_min": float(np.min(vals)),
        f"{prefix}_max": float(np.max(vals)),
        f"{prefix}_p10": safe_percentile(vals, 10),
        f"{prefix}_p25": p25,
        f"{prefix}_p75": p75,
        f"{prefix}_p90": safe_percentile(vals, 90),
        f"{prefix}_iqr": float(p75 - p25),
        f"{prefix}_skew": skew,
        f"{prefix}_kurtosis": kurt,
        f"{prefix}_entropy64": entropy_from_values(vals),
    }

def extract_one_lesion(row, img_arr, mask_arr, voxel_sizes, coord_map):
    pid = str(row["patient_id"])
    lid = int(row["lesion_id"])

    out = {
        "patient_id": pid,
        "lesion_id": lid,
        "img_id_bl": int(row["img_id_bl"]),
        "feature_status": "ok",
    }

    coords = coord_map.get(lid, None)
    if coords is None or coords.shape[0] == 0:
        out["feature_status"] = "missing_label_in_mask"
        return out

    voxel_count = int(coords.shape[0])
    voxel_volume_mm3 = float(np.prod(voxel_sizes))
    lesion_volume_mask_mm3 = voxel_count * voxel_volume_mm3

    out["mask_voxel_count"] = voxel_count
    out["mask_voxel_volume_mm3"] = voxel_volume_mm3
    out["mask_volume_mm3"] = lesion_volume_mask_mm3
    out["mask_log_volume_mm3"] = float(np.log1p(lesion_volume_mask_mm3))

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    bbox_vox = (maxs - mins + 1).astype(float)
    bbox_mm = bbox_vox * voxel_sizes

    out["bbox_x_mm"] = float(bbox_mm[0])
    out["bbox_y_mm"] = float(bbox_mm[1])
    out["bbox_z_mm"] = float(bbox_mm[2])
    out["bbox_longest_mm"] = float(np.max(bbox_mm))
    out["bbox_shortest_mm"] = float(np.min(bbox_mm))
    out["bbox_middle_mm"] = float(np.median(bbox_mm))
    out["bbox_volume_mm3"] = float(np.prod(bbox_mm))
    out["bbox_fill_ratio"] = float(voxel_count / max(np.prod(bbox_vox), 1.0))

    # PCA shape features in physical coordinates.
    if voxel_count >= 5:
        coords_mm = coords.astype(float) * voxel_sizes.reshape(1, 3)
        centered = coords_mm - coords_mm.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        eig = np.linalg.eigvalsh(cov)
        eig = np.sort(np.maximum(eig, 0))[::-1]
        out["pca_eig1"] = float(eig[0])
        out["pca_eig2"] = float(eig[1])
        out["pca_eig3"] = float(eig[2])
        out["pca_elongation_1_2"] = float(np.sqrt((eig[0] + 1e-6) / (eig[1] + 1e-6)))
        out["pca_flatness_2_3"] = float(np.sqrt((eig[1] + 1e-6) / (eig[2] + 1e-6)))
        out["pca_anisotropy"] = float((eig[0] - eig[2]) / (eig[0] + 1e-6))
    else:
        for k in ["pca_eig1", "pca_eig2", "pca_eig3", "pca_elongation_1_2", "pca_flatness_2_3", "pca_anisotropy"]:
            out[k] = np.nan

    # Local crop with padding for lesion and peritumoral features.
    pad = 4
    lo = np.maximum(mins - pad, 0)
    hi = np.minimum(maxs + pad + 1, np.array(mask_arr.shape))

    slc = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    img_crop = img_arr[slc].astype(np.float32)
    mask_crop = mask_arr[slc]

    lesion_mask = (mask_crop == lid)
    lesion_vals = img_crop[lesion_mask]
    lesion_vals = np.clip(lesion_vals, -1000, 1500)

    out.update(safe_stat_features(lesion_vals, "hu_lesion"))

    # Peritumoral ring: local dilation excluding lesion and excluding other labeled lesions.
    try:
        structure = ndimage.generate_binary_structure(3, 1)
        dilated = ndimage.binary_dilation(lesion_mask, structure=structure, iterations=2)
        ring_mask = dilated & (~lesion_mask) & (mask_crop == 0)

        ring_vals = img_crop[ring_mask]
        ring_vals = np.clip(ring_vals, -1000, 1500)

        out.update(safe_stat_features(ring_vals, "hu_ring"))

        if ring_vals.size > 0 and lesion_vals.size > 0:
            out["hu_lesion_ring_mean_diff"] = float(np.mean(lesion_vals) - np.mean(ring_vals))
            out["hu_lesion_ring_median_diff"] = float(np.median(lesion_vals) - np.median(ring_vals))
            out["hu_lesion_ring_std_ratio"] = float((np.std(lesion_vals) + 1e-6) / (np.std(ring_vals) + 1e-6))
        else:
            out["hu_lesion_ring_mean_diff"] = np.nan
            out["hu_lesion_ring_median_diff"] = np.nan
            out["hu_lesion_ring_std_ratio"] = np.nan
    except Exception:
        out["hu_lesion_ring_mean_diff"] = np.nan
        out["hu_lesion_ring_median_diff"] = np.nan
        out["hu_lesion_ring_std_ratio"] = np.nan

    # Approximate surface/compactness.
    try:
        eroded = ndimage.binary_erosion(lesion_mask, iterations=1)
        surface_voxels = int(lesion_mask.sum() - eroded.sum())
        out["shape_surface_voxel_approx"] = surface_voxels
        out["shape_surface_to_volume_voxel_ratio"] = float(surface_voxels / max(voxel_count, 1))
    except Exception:
        out["shape_surface_voxel_approx"] = np.nan
        out["shape_surface_to_volume_voxel_ratio"] = np.nan

    return out

rows = []
groups = list(cohort.groupby(["patient_id", "img_id_bl"], sort=True))

if MAX_GROUPS is not None:
    groups = groups[:MAX_GROUPS]

print(f"Total patient-image groups to process: {len(groups)}", flush=True)

for gi, ((pid, img_id), sub) in enumerate(groups, start=1):
    pid = str(pid)
    img_id_int = int(img_id)

    img_path = DATA / "inputsTr" / f"{pid}_BL_img_{img_id_int:02d}.nii.gz"
    mask_path = DATA / "inputsTr" / f"{pid}_BL_mask_{img_id_int:02d}.nii.gz"

    print(f"[{gi}/{len(groups)}] {pid} BL {img_id_int:02d} | lesions={len(sub)}", flush=True)

    if not img_path.exists() or not mask_path.exists():
        for _, row in sub.iterrows():
            rows.append({
                "patient_id": pid,
                "lesion_id": int(row["lesion_id"]),
                "img_id_bl": img_id_int,
                "feature_status": "missing_image_or_mask",
            })
        continue

    img_nii = nib.load(str(img_path))
    mask_nii = nib.load(str(mask_path))

    voxel_sizes = np.array(img_nii.header.get_zooms()[:3], dtype=float)

    img_arr = np.asarray(img_nii.dataobj)
    mask_arr = np.asarray(mask_nii.dataobj)

    # Build coordinate map for all labels once.
    nz = np.nonzero(mask_arr > 0)
    if len(nz[0]) == 0:
        coord_map = {}
    else:
        coords_all = np.vstack(nz).T.astype(np.int32)
        labels_all = mask_arr[nz].astype(np.int32)

        order = np.argsort(labels_all)
        labels_sorted = labels_all[order]
        coords_sorted = coords_all[order]

        unique_labels, starts, counts = np.unique(labels_sorted, return_index=True, return_counts=True)
        coord_map = {
            int(lab): coords_sorted[start:start+count]
            for lab, start, count in zip(unique_labels, starts, counts)
        }

    for _, row in sub.iterrows():
        rows.append(extract_one_lesion(row, img_arr, mask_arr, voxel_sizes, coord_map))

    del img_arr, mask_arr, coord_map
    gc.collect()

features = pd.DataFrame(rows)

# Merge back labels and baseline metadata.
keep_cols = [
    "patient_id", "lesion_id", "img_id_bl", "lesion_type", "target_lesion",
    "volume_bl", "log_volume_bl", "cog_bl_x", "cog_bl_y", "cog_bl_z",
    "patient_n_baseline_lesions", "patient_total_baseline_volume",
    "patient_median_baseline_volume", "patient_max_baseline_volume",
    "lesion_volume_fraction_of_patient", "lesion_volume_rank_within_patient",
    "topology_class", "fate_binary", "fate_3class", "fold_binary_group5"
]
keep_cols = [c for c in keep_cols if c in cohort.columns]

merged = cohort[keep_cols].merge(
    features,
    on=["patient_id", "lesion_id", "img_id_bl"],
    how="left"
)

out_path = OUT / "baseline_ct_lesion_handcrafted_features.csv"
merged.to_csv(out_path, index=False)

summary = []
summary.append("=" * 90)
summary.append("Baseline CT lesion handcrafted feature extraction")
summary.append("=" * 90)
summary.append(f"Rows: {len(merged)}")
summary.append(f"Patients: {merged['patient_id'].nunique()}")
summary.append(f"Saved: {out_path}")
summary.append("")
summary.append("Feature status:")
summary.append(merged["feature_status"].value_counts(dropna=False).to_string())
summary.append("")
summary.append("Feature columns:")
for c in merged.columns:
    summary.append(f"  - {c}")

summary_path = OUT / "06_feature_extraction_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
