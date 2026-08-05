from pathlib import Path
import gc
import numpy as np
import pandas as pd
import nibabel as nib

from sklearn.model_selection import StratifiedGroupKFold

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
DATA = BASE / "data" / "external" / "Longitudinal_CT_v2"
FEATURES = BASE / "results" / "features" / "baseline_ct_lesion_handcrafted_features.csv"
OUTDIR = BASE / "results" / "patches" / "dis_vs_unchanged_64x64x32"
OUTDIR.mkdir(parents=True, exist_ok=True)

PATCH_X, PATCH_Y, PATCH_Z = 64, 64, 32

df = pd.read_csv(FEATURES)
df = df[df["feature_status"] == "ok"].copy()
df = df[df["topology_class"].isin(["DISAPPEARING", "UNCHANGED"])].copy()
df["y"] = (df["topology_class"] == "DISAPPEARING").astype(int)

# Fresh patient-level folds for this cleaner endpoint.
groups = df["patient_id"].values
y = df["y"].values

folds = np.full(len(df), -1)
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
for fold, (_, test_idx) in enumerate(splitter.split(df, y, groups)):
    folds[test_idx] = fold

df["fold_dis_vs_unchanged"] = folds

print("=" * 90, flush=True)
print("Creating 3D patches: DISAPPEARING vs UNCHANGED", flush=True)
print(f"Rows: {len(df)}", flush=True)
print(f"Patients: {df['patient_id'].nunique()}", flush=True)
print(df["topology_class"].value_counts().to_string(), flush=True)
print("=" * 90, flush=True)

def crop_with_padding(arr, center, size, fill_value):
    sx, sy, sz = size
    cx, cy, cz = [int(round(v)) for v in center]

    starts = [cx - sx // 2, cy - sy // 2, cz - sz // 2]
    ends = [starts[0] + sx, starts[1] + sy, starts[2] + sz]

    out = np.full((sx, sy, sz), fill_value, dtype=arr.dtype)

    src_slices = []
    dst_slices = []

    for dim, (st, en, max_dim) in enumerate(zip(starts, ends, arr.shape)):
        src_st = max(st, 0)
        src_en = min(en, max_dim)

        dst_st = src_st - st
        dst_en = dst_st + (src_en - src_st)

        src_slices.append(slice(src_st, src_en))
        dst_slices.append(slice(dst_st, dst_en))

    if all(s.start < s.stop for s in src_slices):
        out[tuple(dst_slices)] = arr[tuple(src_slices)]

    return out

records = []
counter = 0

grouped = list(df.groupby(["patient_id", "img_id_bl"], sort=True))

for gi, ((pid, img_id), sub) in enumerate(grouped, start=1):
    pid = str(pid)
    img_id = int(img_id)

    img_path = DATA / "inputsTr" / f"{pid}_BL_img_{img_id:02d}.nii.gz"
    mask_path = DATA / "inputsTr" / f"{pid}_BL_mask_{img_id:02d}.nii.gz"

    print(f"[{gi}/{len(grouped)}] {pid} BL {img_id:02d} lesions={len(sub)}", flush=True)

    img = np.asarray(nib.load(str(img_path)).dataobj).astype(np.float32)
    msk = np.asarray(nib.load(str(mask_path)).dataobj)

    # Build coordinate map by label.
    nz = np.nonzero(msk > 0)
    coords_all = np.vstack(nz).T.astype(np.int32)
    labels_all = msk[nz].astype(np.int32)

    order = np.argsort(labels_all)
    labels_sorted = labels_all[order]
    coords_sorted = coords_all[order]

    unique_labels, starts, counts = np.unique(
        labels_sorted, return_index=True, return_counts=True
    )

    coord_map = {
        int(lab): coords_sorted[start:start+count]
        for lab, start, count in zip(unique_labels, starts, counts)
    }

    for _, row in sub.iterrows():
        lesion_id = int(row["lesion_id"])
        coords = coord_map.get(lesion_id)

        if coords is None or len(coords) == 0:
            print(f"WARNING missing label: {pid} lesion {lesion_id}", flush=True)
            continue

        center = coords.mean(axis=0)

        ct_patch = crop_with_padding(
            img, center, (PATCH_X, PATCH_Y, PATCH_Z), fill_value=-1000.0
        )

        mask_patch_full = crop_with_padding(
            msk, center, (PATCH_X, PATCH_Y, PATCH_Z), fill_value=0
        )

        lesion_mask_patch = (mask_patch_full == lesion_id).astype(np.float32)

        # CT windowing and normalization.
        ct_patch = np.clip(ct_patch, -1000.0, 1000.0)
        ct_patch = (ct_patch + 1000.0) / 2000.0

        # Shape to PyTorch Conv3D format: channels, depth, height, width.
        patch = np.stack([ct_patch, lesion_mask_patch], axis=0)
        patch = np.transpose(patch, (0, 3, 2, 1)).astype(np.float16)

        patch_name = f"patch_{counter:06d}.npz"
        patch_path = OUTDIR / patch_name

        np.savez(
            patch_path,
            x=patch,
            y=np.int64(row["y"]),
            patient_id=str(row["patient_id"]),
            lesion_id=np.int64(row["lesion_id"]),
            fold=np.int64(row["fold_dis_vs_unchanged"]),
            topology_class=str(row["topology_class"]),
            lesion_type=str(row["lesion_type"]),
        )

        records.append({
            "patch_path": str(patch_path.relative_to(BASE)),
            "patient_id": str(row["patient_id"]),
            "lesion_id": int(row["lesion_id"]),
            "img_id_bl": int(row["img_id_bl"]),
            "lesion_type": str(row["lesion_type"]),
            "topology_class": str(row["topology_class"]),
            "y": int(row["y"]),
            "fold_dis_vs_unchanged": int(row["fold_dis_vs_unchanged"]),
        })

        counter += 1

    del img, msk, coord_map, coords_all, labels_all
    gc.collect()

index = pd.DataFrame(records)
index_path = OUTDIR / "patch_index_dis_vs_unchanged.csv"
index.to_csv(index_path, index=False)

summary = []
summary.append("=" * 90)
summary.append("3D patch dataset complete")
summary.append("=" * 90)
summary.append(f"Saved patches: {len(index)}")
summary.append(f"Patients: {index['patient_id'].nunique()}")
summary.append(f"Patch directory: {OUTDIR}")
summary.append("")
summary.append("Class counts:")
summary.append(index["topology_class"].value_counts().to_string())
summary.append("")
summary.append("Fold counts:")
summary.append(index.groupby("fold_dis_vs_unchanged").agg(
    n=("y", "count"),
    positives=("y", "sum"),
    patients=("patient_id", "nunique")
).to_string())

summary_path = OUTDIR / "patch_creation_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
