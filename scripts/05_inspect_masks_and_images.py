from pathlib import Path
import pandas as pd
import numpy as np
import nibabel as nib

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
DATA = BASE / "data" / "external" / "Longitudinal_CT_v2"
TABLES = BASE / "results" / "tables"
OUT = BASE / "results" / "audit"

cohort = pd.read_csv(TABLES / "modeling_cohort_baseline_lesions_with_folds.csv")

patients = cohort["patient_id"].drop_duplicates().head(10).tolist()

lines = []
lines.append("=" * 80)
lines.append("Mask and image inspection")
lines.append("=" * 80)

for pid in patients:
    sub = cohort[cohort["patient_id"] == pid].copy()
    img_ids = sorted(sub["img_id_bl"].dropna().astype(int).unique())

    lines.append("")
    lines.append(f"Patient: {pid}")
    lines.append(f"Lesion rows: {len(sub)}")
    lines.append(f"Baseline image ids: {img_ids}")

    for img_id in img_ids:
        img_path = DATA / "inputsTr" / f"{pid}_BL_img_{img_id:02d}.nii.gz"
        mask_path = DATA / "inputsTr" / f"{pid}_BL_mask_{img_id:02d}.nii.gz"

        lines.append(f"  Image: {img_path.name} exists={img_path.exists()}")
        lines.append(f"  Mask : {mask_path.name} exists={mask_path.exists()}")

        if not img_path.exists() or not mask_path.exists():
            continue

        img = nib.load(str(img_path))
        msk = nib.load(str(mask_path))

        img_arr = np.asarray(img.dataobj)
        msk_arr = np.asarray(msk.dataobj)

        labels = np.unique(msk_arr)
        labels = labels[labels > 0]

        expected = sub[sub["img_id_bl"].astype(int) == img_id]["lesion_id"].astype(int).tolist()

        lines.append(f"    image shape: {img_arr.shape}")
        lines.append(f"    mask shape : {msk_arr.shape}")
        lines.append(f"    voxel sizes: {img.header.get_zooms()[:3]}")
        lines.append(f"    mask labels found: {labels[:30].astype(int).tolist()}")
        lines.append(f"    expected lesion_id: {expected[:30]}")
        lines.append(f"    labels match expected subset: {set(expected).issubset(set(labels.astype(int)))}")

        vals = img_arr[np.isfinite(img_arr)]
        lines.append(
            f"    CT intensity approx: min={np.nanmin(vals):.1f}, "
            f"p1={np.nanpercentile(vals,1):.1f}, "
            f"median={np.nanmedian(vals):.1f}, "
            f"p99={np.nanpercentile(vals,99):.1f}, "
            f"max={np.nanmax(vals):.1f}"
        )

summary_path = OUT / "05_mask_image_inspection.txt"
summary_path.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
