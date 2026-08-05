from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import zipfile
import tarfile
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
import numpy as np
import pandas as pd

try:
    import nibabel as nib
except Exception as e:
    nib = None

try:
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
    from scipy import stats
except Exception:
    ConvexHull = None
    pdist = None
    stats = None

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
RAW = BASE / "data" / "external" / "HCUCH_RECIST"
DL = RAW / "downloads"
EXT = RAW / "extracted"
OUT = BASE / "results" / "external_validation" / "hcuch_recist"

for d in [RAW, DL, EXT, OUT]:
    d.mkdir(parents=True, exist_ok=True)

ZENODO_RECORD = "17788162"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD}"

print("=" * 120, flush=True)
print("HCUCH external technical validation pipeline", flush=True)
print("=" * 120, flush=True)
print("Dataset: A CT Dataset with RECIST Measurements and Comprehensive Segmentation Masks for Tumors and Lymph Nodes", flush=True)
print("Validation target: RECIST-reported target-lesion diameters vs automated mask-derived axial diameters.", flush=True)
print("=" * 120, flush=True)

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def norm(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")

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

def safe_int(x, default=None):
    v = safe_float(x, np.nan)
    if not np.isfinite(v):
        return default
    return int(round(v))

def run(cmd, cwd=None):
    print("RUN:", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)

def fetch_json(url):
    # Zenodo API may return HTTP 403 from some HPC compute nodes.
    # Use a static public-file manifest from the Zenodo landing page instead.
    print("Using static direct-download Zenodo manifest; API call skipped.", flush=True)
    return {
        "id": "17788162",
        "title": "A CT Dataset with RECIST Measurements and Comprehensive Segmentation Masks for Tumors and Lymph Nodes",
        "files": [
            {
                "key": "final-formatted.zip",
                "size": 0,
                "checksum": "md5:627c8bfe6ee55fe21b10c64864ad3b36",
                "links": {
                    "self": "https://zenodo.org/records/17788162/files/final-formatted.zip?download=1"
                }
            },
            {
                "key": "README.md",
                "size": 0,
                "checksum": "md5:075dcf7f1a8eb7f4cf43770c8a1cb716",
                "links": {
                    "self": "https://zenodo.org/records/17788162/files/README.md?download=1"
                }
            }
        ]
    }

def download_with_curl(url, out_path, expected_size=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and expected_size and out_path.stat().st_size == expected_size:
        print(f"Already downloaded: {out_path.name} ({out_path.stat().st_size} bytes)", flush=True)
        return

    cmd = [
        "curl",
        "-L",
        "-A", "Mozilla/5.0",
        "-e", "https://zenodo.org/records/17788162",
        "-C", "-",
        "--fail",
        "--retry", "10",
        "--retry-delay", "30",
        "--connect-timeout", "60",
        "--max-time", "0",
        "-o", str(out_path),
        url,
    ]
    run(cmd)

    if expected_size and out_path.exists():
        got = out_path.stat().st_size
        if got != expected_size:
            print(f"WARNING: size mismatch for {out_path.name}: got {got}, expected {expected_size}", flush=True)

def extract_archive(path, dest):
    lower = path.name.lower()
    marker = dest / (path.name + ".extracted.ok")
    if marker.exists():
        print(f"Already extracted: {path.name}", flush=True)
        return

    print(f"Extracting: {path}", flush=True)

    if lower.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(dest)
    elif lower.endswith(".tar"):
        with tarfile.open(path, "r") as tf:
            tf.extractall(dest)
    elif lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        with tarfile.open(path, "r:gz") as tf:
            tf.extractall(dest)
    elif lower.endswith(".tar.bz2"):
        with tarfile.open(path, "r:bz2") as tf:
            tf.extractall(dest)
    elif lower.endswith(".tar.xz"):
        with tarfile.open(path, "r:xz") as tf:
            tf.extractall(dest)
    else:
        return

    marker.write_text("ok\n", encoding="utf-8")

# ------------------------------------------------------------
# Step 1: Zenodo metadata + download
# ------------------------------------------------------------
record_path = RAW / "zenodo_record_17788162.json"
manifest_path = RAW / "zenodo_file_manifest.csv"

print("\n[1/6] Fetching Zenodo metadata", flush=True)
record = fetch_json(ZENODO_API)
record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

files = record.get("files", [])
manifest_rows = []
for f in files:
    key = f.get("key") or f.get("filename") or "unknown_file"
    size = int(f.get("size") or 0)
    links = f.get("links", {})
    url = links.get("self") or links.get("download")
    manifest_rows.append({
        "key": key,
        "size_bytes": size,
        "url": url,
        "checksum": f.get("checksum", ""),
    })

manifest = pd.DataFrame(manifest_rows)
manifest.to_csv(manifest_path, index=False)
print(f"Files listed in Zenodo record: {len(manifest)}", flush=True)
print(manifest.to_string(index=False), flush=True)

print("\n[2/6] Downloading files with resume support", flush=True)
for _, r in manifest.iterrows():
    key = str(r["key"])
    url = str(r["url"])
    size = int(r["size_bytes"]) if pd.notna(r["size_bytes"]) else 0
    out_file = DL / Path(key).name
    if not url or url == "nan":
        print(f"Skipping file without URL: {key}", flush=True)
        continue
    download_with_curl(url, out_file, expected_size=size if size > 0 else None)

print("\n[3/6] Extracting archives if present", flush=True)
for p in sorted(DL.iterdir()):
    if p.is_file() and any(p.name.lower().endswith(ext) for ext in [".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"]):
        extract_archive(p, EXT)

# Copy non-archive files to extracted root for easier search.
for p in sorted(DL.iterdir()):
    if p.is_file() and not any(p.name.lower().endswith(ext) for ext in [".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"]):
        q = EXT / p.name
        if not q.exists():
            try:
                shutil.copy2(p, q)
            except Exception:
                pass

# ------------------------------------------------------------
# Step 2: Locate metadata and imaging files
# ------------------------------------------------------------
print("\n[4/6] Locating HCUCH files", flush=True)

all_files = list(EXT.rglob("*")) + list(DL.rglob("*"))

recist_candidates = [p for p in all_files if p.is_file() and p.name.lower() == "recist_measurements.csv"]
patients_candidates = [p for p in all_files if p.is_file() and p.name.lower() == "patients.csv"]
series_candidates = [p for p in all_files if p.is_file() and p.name.lower() == "series.json"]
label_jsons = [p for p in all_files if p.is_file() and p.suffix.lower() == ".json" and "label" in str(p).lower()]

nii_files = [
    p for p in all_files
    if p.is_file() and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))
]
mask_files = [
    p for p in nii_files
    if any(tok in str(p).lower() for tok in ["/mask", "_mask", "masks", "seg", "label"])
]
image_files = [
    p for p in nii_files
    if p not in mask_files
]

inventory = {
    "recist_measurements_candidates": [str(p) for p in recist_candidates],
    "patients_csv_candidates": [str(p) for p in patients_candidates],
    "series_json_candidates": [str(p) for p in series_candidates],
    "n_nii_files": len(nii_files),
    "n_mask_like_files": len(mask_files),
    "n_image_like_files": len(image_files),
    "n_label_jsons": len(label_jsons),
}
(OUT / "28_hcuch_file_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
print(json.dumps(inventory, indent=2), flush=True)

if not recist_candidates:
    raise FileNotFoundError("Could not locate recist_measurements.csv after download/extraction.")

if nib is None:
    raise ImportError("nibabel is required but not available in this environment.")

recist_csv = recist_candidates[0]
recist = pd.read_csv(recist_csv)
recist_original_cols = recist.columns.tolist()
recist.columns = [norm(c) for c in recist.columns]

print(f"Loaded RECIST measurements: {recist_csv}", flush=True)
print(f"Rows: {len(recist)}", flush=True)
print("Columns:", recist.columns.tolist(), flush=True)

# ------------------------------------------------------------
# Step 3: Flexible column detection
# ------------------------------------------------------------
def find_col(possible):
    for c in possible:
        cc = norm(c)
        if cc in recist.columns:
            return cc
    # Partial/fuzzy
    for c in recist.columns:
        for target in possible:
            t = norm(target)
            if t and t in c:
                return c
    return None

patient_col = find_col(["patient_id", "patient", "patient id"])
series_uid_col = find_col(["series_instance_uid", "series uid", "series_instance", "series"])
filename_col = find_col(["filename_of_ct_series", "filename", "file_name", "ct_series_filename", "ct series"])
foreground_col = find_col(["foreground_value", "foreground", "voxel_value", "label_value", "label", "foreground value"])
alias_col = find_col(["lesion_label_alias", "alias", "lesion_alias", "target_lesion_alias"])
diam_col = find_col(["recist_diameter_measurement_mm", "recist diameter measurement mm", "diameter_mm", "measurement_mm", "recist_measurement_mm", "diameter"])
date_col = find_col(["date_of_study", "study_date", "date"])
temporal_col = find_col(["temporal_category_of_the_study", "temporal_category", "timepoint", "temporal"])
region_col = find_col(["anatomical_region", "region", "body_region"])
subset_col = find_col(["subset", "split"])

colmap = {
    "patient_col": patient_col,
    "series_uid_col": series_uid_col,
    "filename_col": filename_col,
    "foreground_col": foreground_col,
    "alias_col": alias_col,
    "diam_col": diam_col,
    "date_col": date_col,
    "temporal_col": temporal_col,
    "region_col": region_col,
    "subset_col": subset_col,
    "original_columns": recist_original_cols,
    "normalized_columns": recist.columns.tolist(),
}
(OUT / "28_hcuch_recist_column_mapping.json").write_text(json.dumps(colmap, indent=2), encoding="utf-8")
print("Column mapping:", json.dumps(colmap, indent=2), flush=True)

if diam_col is None:
    raise ValueError("Could not identify RECIST diameter column.")
if foreground_col is None:
    raise ValueError("Could not identify foreground/label value column.")

# ------------------------------------------------------------
# Step 4: Build mask and label lookup
# ------------------------------------------------------------
def stem_nii(p):
    name = p.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return p.stem

def simplify_token(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())

mask_lookup = []
for p in mask_files:
    s = stem_nii(p)
    mask_lookup.append({
        "path": p,
        "stem": s,
        "simple": simplify_token(s),
        "parent": simplify_token(p.parent.name),
        "full": simplify_token(str(p)),
    })

label_lookup = {}
for p in label_jsons:
    label_lookup[simplify_token(stem_nii(p))] = p
    label_lookup[simplify_token(str(p))] = p

def find_mask_for_row(row):
    candidates = []

    tokens = []
    for col in [filename_col, series_uid_col, patient_col]:
        if col is not None and col in row.index:
            v = row[col]
            if pd.notna(v):
                tokens.append(simplify_token(Path(str(v)).name))
                tokens.append(simplify_token(str(v)))

    tokens = [t for t in tokens if t]

    for m in mask_lookup:
        score = 0
        for t in tokens:
            if t and (t in m["simple"] or t in m["full"] or m["simple"] in t):
                score += len(t)
        if score > 0:
            candidates.append((score, len(str(m["path"])), m["path"]))

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda z: (-z[0], z[1], str(z[2])))
    return candidates[0][2]

def find_label_json_for_mask(mask_path):
    if mask_path is None:
        return None

    st = simplify_token(stem_nii(mask_path))
    parent = simplify_token(mask_path.parent.name)
    full = simplify_token(str(mask_path))

    candidates = []
    for k, p in label_lookup.items():
        score = 0
        if st and (st in k or k in st):
            score += 100
        if parent and parent in k:
            score += 10
        if st and st in simplify_token(str(p)):
            score += 50
        if score > 0:
            candidates.append((score, len(str(p)), p))

    if candidates:
        candidates = sorted(candidates, key=lambda z: (-z[0], z[1], str(z[2])))
        return candidates[0][2]
    return None

def read_label_description(label_json, foreground_value):
    if label_json is None or not Path(label_json).exists():
        return ""

    try:
        data = json.loads(Path(label_json).read_text(encoding="utf-8"))
    except Exception:
        return ""

    fg = str(int(foreground_value)) if foreground_value is not None else str(foreground_value)

    def search_obj(obj):
        if isinstance(obj, dict):
            # Direct key lookup
            for key in [fg, str(foreground_value)]:
                if key in obj:
                    return obj[key]

            # Common patterns
            for k, v in obj.items():
                if str(k) == fg:
                    return v
                if isinstance(v, dict):
                    vals = {norm(kk): vv for kk, vv in v.items()}
                    for kk in ["foreground_value", "label_value", "value", "id"]:
                        if kk in vals and str(vals[kk]) == fg:
                            return v
                res = search_obj(v)
                if res not in [None, ""]:
                    return res

        elif isinstance(obj, list):
            for v in obj:
                res = search_obj(v)
                if res not in [None, ""]:
                    return res
        return ""

    found = search_obj(data)
    if isinstance(found, dict):
        return json.dumps(found, ensure_ascii=False)
    return str(found) if found is not None else ""

def is_adenopathy_text(*items):
    txt = " ".join(str(x).lower() for x in items if x is not None)
    return any(tok in txt for tok in ["adenopath", "lymph", "node", "ganglio"])

# ------------------------------------------------------------
# Step 5: Diameter extraction
# ------------------------------------------------------------
def mask_major_minor_axial(mask_data, label_value, spacing):
    coords = np.argwhere(mask_data == label_value)
    if coords.shape[0] == 0:
        return np.nan, np.nan, np.nan, 0

    sx, sy = float(spacing[0]), float(spacing[1])
    zvals = np.unique(coords[:, 2])

    best_major = 0.0
    best_minor = 0.0
    best_z = np.nan

    for z in zvals:
        pts = coords[coords[:, 2] == z][:, :2]
        if pts.shape[0] < 2:
            major = max(sx, sy)
            minor = min(sx, sy)
        else:
            xy = pts.astype(float) * np.array([sx, sy], dtype=float)

            # Robust major axis: maximum pairwise distance on convex hull if possible.
            try:
                if ConvexHull is not None and pdist is not None and xy.shape[0] >= 4:
                    hull = ConvexHull(xy)
                    hull_pts = xy[hull.vertices]
                    major = float(np.max(pdist(hull_pts))) if len(hull_pts) > 1 else 0.0
                elif pdist is not None and xy.shape[0] <= 5000:
                    major = float(np.max(pdist(xy)))
                else:
                    xmin, ymin = xy.min(axis=0)
                    xmax, ymax = xy.max(axis=0)
                    major = float(np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2))
            except Exception:
                xmin, ymin = xy.min(axis=0)
                xmax, ymax = xy.max(axis=0)
                major = float(np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2))

            # Approximate minor axis from PCA projected range.
            try:
                xy0 = xy - xy.mean(axis=0)
                cov = np.cov(xy0, rowvar=False)
                vals, vecs = np.linalg.eigh(cov)
                order = np.argsort(vals)[::-1]
                vecs = vecs[:, order]
                proj = xy0 @ vecs
                ranges = proj.max(axis=0) - proj.min(axis=0)
                minor = float(np.min(ranges))
                if not np.isfinite(minor) or minor <= 0:
                    dx = (xy[:, 0].max() - xy[:, 0].min())
                    dy = (xy[:, 1].max() - xy[:, 1].min())
                    minor = float(min(dx, dy))
            except Exception:
                dx = (xy[:, 0].max() - xy[:, 0].min())
                dy = (xy[:, 1].max() - xy[:, 1].min())
                minor = float(min(dx, dy))

        if major > best_major:
            best_major = major
            best_minor = minor
            best_z = z

    return float(best_major), float(best_minor), float(best_z), int(coords.shape[0])

rows = []
mask_cache = {}

print("\n[5/6] Computing automated diameters for RECIST target measurements", flush=True)

for i, row in recist.iterrows():
    if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(recist):
        print(f"RECIST row {i+1}/{len(recist)}", flush=True)

    recist_diam = safe_float(row[diam_col])
    fg = safe_int(row[foreground_col])
    mask_path = find_mask_for_row(row)

    label_json = find_label_json_for_mask(mask_path)
    label_desc = read_label_description(label_json, fg) if fg is not None else ""

    patient_id = str(row[patient_col]) if patient_col and patient_col in row.index else ""
    alias = str(row[alias_col]) if alias_col and alias_col in row.index else ""
    region = str(row[region_col]) if region_col and region_col in row.index else ""
    temporal = str(row[temporal_col]) if temporal_col and temporal_col in row.index else ""
    subset = str(row[subset_col]) if subset_col and subset_col in row.index else ""
    date = str(row[date_col]) if date_col and date_col in row.index else ""

    auto_major = np.nan
    auto_minor = np.nan
    auto_recist_like = np.nan
    selected_axis = ""
    z_slice = np.nan
    n_voxels = 0
    status = "ok"

    if mask_path is None:
        status = "mask_not_found"
    elif fg is None:
        status = "foreground_missing"
    else:
        try:
            if str(mask_path) not in mask_cache:
                img = nib.load(str(mask_path))
                data = np.asanyarray(img.dataobj)
                data = np.rint(data).astype(np.int32)
                spacing = img.header.get_zooms()[:3]
                mask_cache[str(mask_path)] = (data, spacing)
            else:
                data, spacing = mask_cache[str(mask_path)]

            auto_major, auto_minor, z_slice, n_voxels = mask_major_minor_axial(data, fg, spacing)

            adenopathy = is_adenopathy_text(label_desc, region, alias)
            if adenopathy:
                auto_recist_like = auto_minor
                selected_axis = "minor_axis_for_adenopathy_like"
            else:
                auto_recist_like = auto_major
                selected_axis = "major_axis_for_tumor_like"

            if not np.isfinite(auto_recist_like) or auto_recist_like <= 0:
                status = "label_not_found_or_zero"
        except Exception as e:
            status = f"error:{type(e).__name__}:{str(e)[:120]}"

    rows.append({
        "row_index": i,
        "patient_id": patient_id,
        "subset": subset,
        "date": date,
        "temporal_category": temporal,
        "alias": alias,
        "region": region,
        "foreground_value": fg,
        "label_description": label_desc,
        "mask_path": str(mask_path) if mask_path else "",
        "label_json": str(label_json) if label_json else "",
        "recist_reported_mm": recist_diam,
        "auto_major_axis_mm": auto_major,
        "auto_minor_axis_mm": auto_minor,
        "auto_recist_like_mm": auto_recist_like,
        "selected_axis_rule": selected_axis,
        "z_slice_used": z_slice,
        "n_voxels": n_voxels,
        "status": status,
    })

val = pd.DataFrame(rows)
val_path = OUT / "28_hcuch_recist_measurement_external_validation.csv"
val.to_csv(val_path, index=False)

# ------------------------------------------------------------
# Step 6: Metrics
# ------------------------------------------------------------
print("\n[6/6] Computing external validation metrics", flush=True)

ok = val[
    (val["status"] == "ok") &
    np.isfinite(pd.to_numeric(val["recist_reported_mm"], errors="coerce")) &
    np.isfinite(pd.to_numeric(val["auto_recist_like_mm"], errors="coerce"))
].copy()

ok["recist_reported_mm"] = pd.to_numeric(ok["recist_reported_mm"], errors="coerce")
ok["auto_recist_like_mm"] = pd.to_numeric(ok["auto_recist_like_mm"], errors="coerce")
ok["signed_error_mm"] = ok["auto_recist_like_mm"] - ok["recist_reported_mm"]
ok["absolute_error_mm"] = ok["signed_error_mm"].abs()
ok["relative_error_percent"] = 100.0 * ok["signed_error_mm"] / ok["recist_reported_mm"].replace(0, np.nan)

def corr_pair(x, y, method):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return np.nan, np.nan
    if stats is None:
        return np.nan, np.nan
    if method == "pearson":
        r, p = stats.pearsonr(x[keep], y[keep])
    else:
        r, p = stats.spearmanr(x[keep], y[keep])
    return float(r), float(p)

pearson_r, pearson_p = corr_pair(ok["recist_reported_mm"], ok["auto_recist_like_mm"], "pearson")
spearman_r, spearman_p = corr_pair(ok["recist_reported_mm"], ok["auto_recist_like_mm"], "spearman")

def bootstrap_ci(values, func=np.mean, n_boot=5000, seed=20260730):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(x, size=len(x), replace=True)
        boots.append(func(sample))
    boots = np.asarray(boots)
    return float(func(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

mae, mae_lo, mae_hi = bootstrap_ci(ok["absolute_error_mm"], np.mean)
bias, bias_lo, bias_hi = bootstrap_ci(ok["signed_error_mm"], np.mean)
median_abs, med_lo, med_hi = bootstrap_ci(ok["absolute_error_mm"], np.median)
rmse = float(np.sqrt(np.nanmean(ok["signed_error_mm"].values ** 2))) if len(ok) else np.nan
sd_diff = float(np.nanstd(ok["signed_error_mm"].values, ddof=1)) if len(ok) > 1 else np.nan
loa_low = bias - 1.96 * sd_diff if np.isfinite(sd_diff) else np.nan
loa_high = bias + 1.96 * sd_diff if np.isfinite(sd_diff) else np.nan

metrics = pd.DataFrame([{
    "dataset": "HCUCH_RECIST",
    "n_recist_rows": len(val),
    "n_successful_pairs": len(ok),
    "success_rate_percent": 100 * len(ok) / len(val) if len(val) else np.nan,
    "mae_mm": mae,
    "mae_ci_low_mm": mae_lo,
    "mae_ci_high_mm": mae_hi,
    "median_absolute_error_mm": median_abs,
    "median_absolute_error_ci_low_mm": med_lo,
    "median_absolute_error_ci_high_mm": med_hi,
    "rmse_mm": rmse,
    "mean_bias_mm": bias,
    "mean_bias_ci_low_mm": bias_lo,
    "mean_bias_ci_high_mm": bias_hi,
    "bland_altman_loa_low_mm": loa_low,
    "bland_altman_loa_high_mm": loa_high,
    "pearson_r": pearson_r,
    "pearson_p": pearson_p,
    "spearman_rho": spearman_r,
    "spearman_p": spearman_p,
}])

metrics_path = OUT / "28_hcuch_recist_measurement_metrics.csv"
metrics.to_csv(metrics_path, index=False)

# Longitudinal change concordance if repeated alias/timepoints available.
change_rows = []
if alias_col is not None and patient_col is not None and date_col is not None and len(ok):
    tmp = ok.copy()
    tmp["date_sort"] = pd.to_datetime(tmp["date"], errors="coerce")
    tmp = tmp.sort_values(["patient_id", "alias", "date_sort", "temporal_category"])

    for (pid, alias), g in tmp.groupby(["patient_id", "alias"]):
        if len(g) < 2:
            continue
        g = g.sort_values(["date_sort", "temporal_category"])
        vals_rec = g["recist_reported_mm"].values.astype(float)
        vals_auto = g["auto_recist_like_mm"].values.astype(float)
        for k in range(1, len(g)):
            prev_r, curr_r = vals_rec[k-1], vals_rec[k]
            prev_a, curr_a = vals_auto[k-1], vals_auto[k]
            if prev_r <= 0 or prev_a <= 0:
                continue
            delta_r = (curr_r - prev_r) / prev_r
            delta_a = (curr_a - prev_a) / prev_a

            def direction(d):
                if d <= -0.30:
                    return "decrease_ge30"
                if d >= 0.20:
                    return "increase_ge20"
                return "stable"

            change_rows.append({
                "patient_id": pid,
                "alias": alias,
                "step": k,
                "recist_relative_change": delta_r,
                "auto_relative_change": delta_a,
                "recist_direction": direction(delta_r),
                "auto_direction": direction(delta_a),
                "direction_concordant": int(direction(delta_r) == direction(delta_a)),
            })

changes = pd.DataFrame(change_rows)
changes_path = OUT / "28_hcuch_recist_longitudinal_change_concordance.csv"
changes.to_csv(changes_path, index=False)

if len(changes):
    change_r, change_p = corr_pair(changes["recist_relative_change"], changes["auto_relative_change"], "spearman")
    direction_acc = float(changes["direction_concordant"].mean())
else:
    change_r, change_p, direction_acc = np.nan, np.nan, np.nan

# External all-lesion burden summary.
# This does not attempt clinical response classification; it quantifies target-measured burden
# relative to segmented all-lesion burden in the independent dataset.
burden_rows = []
for mp in sorted(mask_files):
    try:
        img = nib.load(str(mp))
        data = np.asanyarray(img.dataobj)
        data = np.rint(data).astype(np.int32)
        spacing = img.header.get_zooms()[:3]
        voxel_vol = float(np.prod(spacing))
        labels = [int(x) for x in np.unique(data) if int(x) != 0]
        vols = []
        for lab in labels:
            vols.append(float((data == lab).sum() * voxel_vol))
        burden_rows.append({
            "mask_path": str(mp),
            "basename": stem_nii(mp),
            "n_segmented_lesions": len(labels),
            "all_lesion_volume_mm3": float(np.sum(vols)) if vols else 0.0,
            "median_lesion_volume_mm3": float(np.median(vols)) if vols else 0.0,
            "max_lesion_volume_mm3": float(np.max(vols)) if vols else 0.0,
        })
    except Exception as e:
        burden_rows.append({
            "mask_path": str(mp),
            "basename": stem_nii(mp),
            "n_segmented_lesions": np.nan,
            "all_lesion_volume_mm3": np.nan,
            "median_lesion_volume_mm3": np.nan,
            "max_lesion_volume_mm3": np.nan,
        })

burden = pd.DataFrame(burden_rows)
burden_path = OUT / "28_hcuch_all_lesion_burden_by_series.csv"
burden.to_csv(burden_path, index=False)

# Match RECIST rows to mask basename for target burden per series.
if len(ok):
    ok["mask_basename"] = ok["mask_path"].apply(lambda x: stem_nii(Path(x)) if isinstance(x, str) and x else "")
    target_burden = (
        ok.groupby("mask_basename")
        .agg(
            n_recist_targets=("recist_reported_mm", "size"),
            target_recist_sum_mm=("recist_reported_mm", "sum"),
            target_auto_sum_mm=("auto_recist_like_mm", "sum"),
        )
        .reset_index()
    )
    burden["mask_basename"] = burden["basename"]
    burden_join = burden.merge(target_burden, on="mask_basename", how="left")
    burden_join[["n_recist_targets", "target_recist_sum_mm", "target_auto_sum_mm"]] = burden_join[
        ["n_recist_targets", "target_recist_sum_mm", "target_auto_sum_mm"]
    ].fillna(0)

    burden_corr_recist, burden_corr_recist_p = corr_pair(
        burden_join["target_recist_sum_mm"], burden_join["all_lesion_volume_mm3"], "spearman"
    )
    burden_corr_auto, burden_corr_auto_p = corr_pair(
        burden_join["target_auto_sum_mm"], burden_join["all_lesion_volume_mm3"], "spearman"
    )
else:
    burden_join = burden.copy()
    burden_corr_recist, burden_corr_recist_p = np.nan, np.nan
    burden_corr_auto, burden_corr_auto_p = np.nan, np.nan

burden_join_path = OUT / "28_hcuch_target_vs_all_lesion_burden_by_series.csv"
burden_join.to_csv(burden_join_path, index=False)

# Summary text
summary = []
summary.append("=" * 120)
summary.append("HCUCH external technical validation")
summary.append("=" * 120)
summary.append("")
summary.append("Purpose:")
summary.append("- Externally validate the automated RECIST-like measurement module using an independent public CT dataset.")
summary.append("- Compare mask-derived axial diameters against RECIST-reported target-lesion measurements.")
summary.append("- This is external technical validation, not external clinical validation of melanoma response.")
summary.append("")
summary.append("Dataset files:")
summary.append(f"- Zenodo record JSON: {record_path}")
summary.append(f"- Zenodo manifest: {manifest_path}")
summary.append(f"- RECIST measurements CSV: {recist_csv}")
summary.append(f"- NIfTI files found: {len(nii_files)}")
summary.append(f"- Mask-like NIfTI files found: {len(mask_files)}")
summary.append(f"- Label JSON files found: {len(label_jsons)}")
summary.append("")
summary.append("Column mapping:")
summary.append(json.dumps(colmap, indent=2))
summary.append("")
summary.append("Measurement extraction status:")
summary.append(val["status"].value_counts(dropna=False).to_string())
summary.append("")
summary.append("Primary measurement metrics:")
summary.append(metrics.to_string(index=False))
summary.append("")
summary.append("Longitudinal target-lesion change concordance, if repeated target aliases were available:")
summary.append(f"- n_consecutive_target_steps: {len(changes)}")
summary.append(f"- Spearman rho for relative change: {change_r}")
summary.append(f"- Spearman p-value for relative change: {change_p}")
summary.append(f"- Direction concordance using decrease>=30%, increase>=20%, otherwise stable: {direction_acc}")
summary.append("")
summary.append("External target-vs-all-lesion burden sanity check:")
summary.append(f"- Series-level Spearman rho between target RECIST diameter sum and all-lesion volume: {burden_corr_recist}")
summary.append(f"- p-value: {burden_corr_recist_p}")
summary.append(f"- Series-level Spearman rho between target automated diameter sum and all-lesion volume: {burden_corr_auto}")
summary.append(f"- p-value: {burden_corr_auto_p}")
summary.append("")
summary.append("Output files:")
summary.append(f"- Per-target validation table: {val_path}")
summary.append(f"- Measurement metrics: {metrics_path}")
summary.append(f"- Longitudinal change concordance: {changes_path}")
summary.append(f"- All-lesion burden by series: {burden_path}")
summary.append(f"- Target-vs-all-lesion burden by series: {burden_join_path}")
summary.append("")
summary.append("Manuscript-safe wording:")
summary.append("- External technical validation was performed on the HCUCH RECIST/Segmentation dataset.")
summary.append("- The automated mask-derived axial diameter module was compared against reported RECIST 1.1 target-lesion measurements.")
summary.append("- This validation supports the measurement component of the RECIST-like surrogate; it does not constitute independent validation of melanoma treatment response.")
summary.append("=" * 120)

summary_path = OUT / "28_hcuch_external_technical_validation_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary), flush=True)
