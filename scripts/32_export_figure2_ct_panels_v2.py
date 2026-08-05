from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import nibabel as nib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


# ============================================================
# Paths
# ============================================================

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
DATA_ROOT = BASE / "data" / "external" / "Longitudinal_CT_v2"

SEL_PATIENTS = BASE / "results" / "figures" / "figure2_ct_examples" / "tables" / "31_selected_figure2_patients.csv"
SEL_LESIONS = BASE / "results" / "figures" / "figure2_ct_examples" / "tables" / "31_selected_figure2_patient_lesions.csv"

OUTROOT = BASE / "results" / "figures" / "figure2_ct_examples"
OUT_SINGLE = OUTROOT / "png_singles_v2"
OUT_PANEL = OUTROOT / "png_panels_v2"
OUT_TABLE = OUTROOT / "tables"

for d in [OUT_SINGLE, OUT_PANEL, OUT_TABLE]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# Style
# ============================================================

NAVY = "#173F7A"
TEAL = "#2C8C99"
ORANGE = "#E68613"
RED = "#C44E52"
GREEN = "#5F8F72"
GOLD = "#C99645"
DARK = "#1F2937"
SLATE = "#64748B"
MUTED = "#6B7280"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# Load metadata
# ============================================================

sel_pat = pd.read_csv(SEL_PATIENTS)
lesions = pd.read_csv(SEL_LESIONS)

if "target_lesion" in lesions.columns:
    lesions["target_lesion"] = (
        lesions["target_lesion"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes", "t"])
    )

for c in [
    "lesion_id",
    "img_id_bl",
    "img_id_fu",
    "volume_bl_state",
    "volume_fu_state",
    "relative_volume_change",
    "delta_log_volume",
]:
    if c in lesions.columns:
        lesions[c] = pd.to_numeric(lesions[c], errors="coerce")


# ============================================================
# Utilities
# ============================================================

def fmt_idx(x):
    if pd.isna(x):
        return None
    try:
        return f"{int(float(x)):02d}"
    except Exception:
        return None


def find_scan_file(patient_id, timepoint, img_idx, kind):
    """
    kind: img or mask
    timepoint: BL or FU
    """
    idx = fmt_idx(img_idx)
    if idx is None:
        idx = "00"

    patient_id = str(patient_id)
    timepoint = str(timepoint).upper()

    names = []
    if kind == "img":
        names = [
            f"{patient_id}_{timepoint}_img_{idx}.nii.gz",
            f"{patient_id}_{timepoint}_img_{idx}.nii",
        ]
        search_dirs = [DATA_ROOT / "inputsTr", DATA_ROOT / "targetsTr"]
    else:
        names = [
            f"{patient_id}_{timepoint}_mask_{idx}.nii.gz",
            f"{patient_id}_{timepoint}_mask_{idx}.nii",
        ]
        # FU masks are often under targetsTr, BL masks under inputsTr
        search_dirs = [DATA_ROOT / "inputsTr", DATA_ROOT / "targetsTr"]

    for sd in search_dirs:
        for n in names:
            p = sd / n
            if p.exists():
                return p

    # fallback broad search
    for p in DATA_ROOT.rglob("*.nii*"):
        name = p.name
        if patient_id in name and f"_{timepoint}_" in name and f"_{idx}" in name:
            if kind == "img" and "_img_" in name and "_mask_" not in name:
                return p
            if kind == "mask" and "_mask_" in name:
                return p

    return None


def load_nifti(path):
    if path is None:
        return None
    return nib.load(str(path)).get_fdata()


def normalize_ct(vol):
    """
    Robust CT visualization window.
    If intensities look like HU, use soft-tissue window.
    Otherwise use robust percentiles.
    """
    arr = np.asarray(vol, dtype=np.float32)
    finite = arr[np.isfinite(arr)]

    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)

    mn, mx = np.percentile(finite, [0.5, 99.5])

    # HU-like data
    if finite.min() < -300 and finite.max() > 300:
        lo, hi = -150, 250
    else:
        lo, hi = mn, mx

    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / max(hi - lo, 1e-6)
    return arr


def lesion_mask_from_label(mask, lesion_id):
    """
    Extract one lesion label.
    If the exact lesion_id is unavailable, return None instead of all-mask.
    """
    if mask is None or pd.isna(lesion_id):
        return None

    lid = int(float(lesion_id))
    unique = np.unique(mask)

    if lid in unique:
        return mask == lid

    # Sometimes labels are float but effectively integer
    m = np.isclose(mask, lid)
    if m.sum() > 0:
        return m

    return None


def best_slice(mask_label, fallback_shape=None):
    if mask_label is not None and np.any(mask_label):
        sums = mask_label.sum(axis=(0, 1))
        if np.any(sums > 0):
            return int(np.argmax(sums))

    if fallback_shape is not None:
        return int(fallback_shape[2] // 2)

    return 0


def mask_bbox_2d(mask2d, pad=32):
    if mask2d is None or not np.any(mask2d):
        return None

    ys, xs = np.where(mask2d > 0)
    if len(xs) == 0:
        return None

    h, w = mask2d.shape
    x0 = max(0, xs.min() - pad)
    x1 = min(w - 1, xs.max() + pad)
    y0 = max(0, ys.min() - pad)
    y1 = min(h - 1, ys.max() + pad)

    # enforce minimum crop size
    min_size = 96

    if (x1 - x0) < min_size:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_size // 2)
        x1 = min(w - 1, cx + min_size // 2)

    if (y1 - y0) < min_size:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_size // 2)
        y1 = min(h - 1, cy + min_size // 2)

    return x0, x1, y0, y1


def crop2d(img, mask=None, bbox=None):
    if bbox is None:
        return img, mask

    x0, x1, y0, y1 = bbox
    img_c = img[y0:y1+1, x0:x1+1]

    if mask is not None:
        mask_c = mask[y0:y1+1, x0:x1+1]
    else:
        mask_c = None

    return img_c, mask_c


def get_slice_pair(ct, mask_label, slice_idx):
    """
    Returns 2D image and 2D mask with display orientation.
    """
    if ct is None:
        return None, None

    z = int(np.clip(slice_idx, 0, ct.shape[2] - 1))

    img2d = ct[:, :, z].T
    mask2d = None

    if mask_label is not None:
        mask2d = mask_label[:, :, z].T

    return img2d, mask2d


def select_visual_lesions(g, role):
    """
    Select primary and optional secondary lesions for visual examples.
    """
    gg = g.copy()
    gg["response_phenotype"] = gg["response_phenotype"].astype(str)

    if "target_lesion" not in gg.columns:
        gg["target_lesion"] = False

    # prefer visually informative phenotypes
    if role == "Mixed response":
        primary_pref = [
            "persistent_increasing_gt20pct",
            "new_lesion",
            "resolved_disappearing",
            "persistent_decreasing_gt30pct",
        ]
        secondary_pref = [
            "resolved_disappearing",
            "new_lesion",
            "persistent_increasing_gt20pct",
            "persistent_decreasing_gt30pct",
        ]
    elif role == "Incident/progression":
        primary_pref = [
            "new_lesion",
            "persistent_increasing_gt20pct",
            "merging",
            "persistent_decreasing_gt30pct",
        ]
        secondary_pref = [
            "persistent_increasing_gt20pct",
            "new_lesion",
            "persistent_stable_minus30_to_plus20pct",
        ]
    else:
        primary_pref = [
            "persistent_decreasing_gt30pct",
            "persistent_stable_minus30_to_plus20pct",
            "resolved_disappearing",
        ]
        secondary_pref = [
            "persistent_stable_minus30_to_plus20pct",
            "persistent_decreasing_gt30pct",
        ]

    def pick_from_preferences(prefs, exclude_lesion_id=None):
        for ph in prefs:
            tmp = gg[gg["response_phenotype"] == ph].copy()
            if exclude_lesion_id is not None:
                tmp = tmp[tmp["lesion_id"] != exclude_lesion_id]

            if len(tmp) == 0:
                continue

            # Prefer target lesion, then larger absolute change, then larger volume
            tmp["abs_delta"] = tmp["delta_log_volume"].abs() if "delta_log_volume" in tmp.columns else 0
            tmp["vol_size"] = tmp["volume_bl_state"].fillna(0) + tmp["volume_fu_state"].fillna(0)
            tmp = tmp.sort_values(
                ["target_lesion", "abs_delta", "vol_size"],
                ascending=[False, False, False]
            )
            return tmp.iloc[0]

        return None

    primary = pick_from_preferences(primary_pref)

    if primary is None:
        tmp = gg.copy()
        tmp["abs_delta"] = tmp["delta_log_volume"].abs() if "delta_log_volume" in tmp.columns else 0
        tmp["vol_size"] = tmp["volume_bl_state"].fillna(0) + tmp["volume_fu_state"].fillna(0)
        tmp = tmp.sort_values(["target_lesion", "abs_delta", "vol_size"], ascending=[False, False, False])
        primary = tmp.iloc[0]

    secondary = pick_from_preferences(secondary_pref, exclude_lesion_id=primary["lesion_id"])

    return primary, secondary


def render_pair(patient_row, lesion_row, out_path, panel_title=None):
    pid = str(patient_row["patient_id"])
    case_label = str(patient_row["case_label"])
    role = str(patient_row["figure_role"])
    state = str(patient_row.get("monitoring_state", "NA"))

    lesion_id = int(lesion_row["lesion_id"])
    phenotype = str(lesion_row.get("response_phenotype", "NA"))
    lesion_type = str(lesion_row.get("lesion_type", "NA"))
    target = bool(lesion_row.get("target_lesion", False))

    bl_idx = lesion_row.get("img_id_bl", np.nan)
    fu_idx = lesion_row.get("img_id_fu", np.nan)

    # fallback if one side is missing
    if pd.isna(bl_idx) and not pd.isna(fu_idx):
        bl_idx = fu_idx
    if pd.isna(fu_idx) and not pd.isna(bl_idx):
        fu_idx = bl_idx
    if pd.isna(bl_idx):
        bl_idx = 0
    if pd.isna(fu_idx):
        fu_idx = 0

    bl_img_path = find_scan_file(pid, "BL", bl_idx, "img")
    fu_img_path = find_scan_file(pid, "FU", fu_idx, "img")
    bl_mask_path = find_scan_file(pid, "BL", bl_idx, "mask")
    fu_mask_path = find_scan_file(pid, "FU", fu_idx, "mask")

    if bl_img_path is None or fu_img_path is None:
        print(f"[SKIP] Missing image paths for patient={pid}, lesion={lesion_id}")
        print("BL image:", bl_img_path)
        print("FU image:", fu_img_path)
        return None

    bl_ct = normalize_ct(load_nifti(bl_img_path))
    fu_ct = normalize_ct(load_nifti(fu_img_path))
    bl_mask = load_nifti(bl_mask_path) if bl_mask_path is not None else None
    fu_mask = load_nifti(fu_mask_path) if fu_mask_path is not None else None

    bl_lmask = lesion_mask_from_label(bl_mask, lesion_id)
    fu_lmask = lesion_mask_from_label(fu_mask, lesion_id)

    # Choose best slice from the visible lesion. If disappearing, BL; if new, FU.
    sl_bl = best_slice(bl_lmask, fallback_shape=bl_ct.shape)
    sl_fu = best_slice(fu_lmask, fallback_shape=fu_ct.shape)

    if bl_lmask is None and fu_lmask is not None:
        sl_bl = min(sl_fu, bl_ct.shape[2] - 1)
    if fu_lmask is None and bl_lmask is not None:
        sl_fu = min(sl_bl, fu_ct.shape[2] - 1)

    bl2d, blm2d = get_slice_pair(bl_ct, bl_lmask, sl_bl)
    fu2d, fum2d = get_slice_pair(fu_ct, fu_lmask, sl_fu)

    # Crop using each visible lesion, or opposite lesion if absent
    bbox_bl = mask_bbox_2d(blm2d)
    bbox_fu = mask_bbox_2d(fum2d)

    if bbox_bl is None and bbox_fu is not None:
        bbox_bl = bbox_fu
    if bbox_fu is None and bbox_bl is not None:
        bbox_fu = bbox_bl

    bl2d, blm2d = crop2d(bl2d, blm2d, bbox_bl)
    fu2d, fum2d = crop2d(fu2d, fum2d, bbox_fu)

    contour_color = GOLD if target else ORANGE

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), dpi=260)

    for ax, img, msk, title, present_text in [
        (axes[0], bl2d, blm2d, "Baseline CT", "not visible at baseline"),
        (axes[1], fu2d, fum2d, "Follow-up CT", "not visible at follow-up"),
    ]:
        ax.imshow(img, cmap="gray", origin="lower")
        if msk is not None and np.any(msk):
            ax.contour(msk > 0, levels=[0.5], colors=[contour_color], linewidths=2.0)
        else:
            ax.text(
                0.5, 0.08,
                present_text,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color=RED,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=RED, alpha=0.90)
            )

        ax.set_title(title, fontsize=10.5, fontweight="bold", color=DARK)
        ax.axis("off")

    if panel_title is None:
        panel_title = f"{case_label}: {role}"

    fig.suptitle(panel_title, fontsize=12.5, fontweight="bold", color=NAVY, y=0.985)

    info = (
        f"Patient {pid} | State: {state}\n"
        f"Lesion {lesion_id} ({lesion_type}) | {phenotype} | "
        f"{'target lesion' if target else 'non-target lesion'}"
    )

    fig.text(
        0.5, 0.015,
        info,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )

    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "case_label": case_label,
        "figure_role": role,
        "patient_id": pid,
        "monitoring_state": state,
        "lesion_id": lesion_id,
        "lesion_type": lesion_type,
        "response_phenotype": phenotype,
        "target_lesion": target,
        "img_id_bl": bl_idx,
        "img_id_fu": fu_idx,
        "bl_img_path": str(bl_img_path),
        "fu_img_path": str(fu_img_path),
        "bl_mask_path": str(bl_mask_path) if bl_mask_path is not None else "",
        "fu_mask_path": str(fu_mask_path) if fu_mask_path is not None else "",
        "bl_label_visible": bool(bl_lmask is not None and np.any(bl_lmask)),
        "fu_label_visible": bool(fu_lmask is not None and np.any(fu_lmask)),
        "output_png": str(out_path),
    }


# ============================================================
# Export individual pairs
# ============================================================

visual_rows = []
primary_pairs = []
secondary_pairs = []

for _, prow in sel_pat.iterrows():
    pid = prow["patient_id"]
    role = prow["figure_role"]

    g = lesions[lesions["patient_id"] == pid].copy()
    if len(g) == 0:
        print(f"[WARN] No lesions for patient {pid}")
        continue

    primary, secondary = select_visual_lesions(g, role)

    # Primary panel
    p_out = OUT_SINGLE / f"{prow['case_label'].replace(' ', '_')}_{pid}_primary_lesion_{int(primary['lesion_id'])}.png"
    res = render_pair(
        prow,
        primary,
        p_out,
        panel_title=f"{prow['case_label']}: {role} — primary visual lesion"
    )
    if res:
        res["visual_selection"] = "primary"
        visual_rows.append(res)
        primary_pairs.append((prow, primary, p_out))

    # Secondary panel for heterogeneity if available
    if secondary is not None:
        s_out = OUT_SINGLE / f"{prow['case_label'].replace(' ', '_')}_{pid}_secondary_lesion_{int(secondary['lesion_id'])}.png"
        res = render_pair(
            prow,
            secondary,
            s_out,
            panel_title=f"{prow['case_label']}: {role} — secondary visual lesion"
        )
        if res:
            res["visual_selection"] = "secondary"
            visual_rows.append(res)
            secondary_pairs.append((prow, secondary, s_out))

visual_df = pd.DataFrame(visual_rows)
visual_csv = OUT_TABLE / "32_selected_visual_lesions_for_figure2.csv"
visual_df.to_csv(visual_csv, index=False)
print("Saved visual lesion metadata:", visual_csv)


# ============================================================
# Combined 3x2 panel: primary lesions
# ============================================================

def load_png(path):
    return plt.imread(str(path))

if len(primary_pairs) > 0:
    fig, axes = plt.subplots(len(primary_pairs), 2, figsize=(8.9, 10.8), dpi=260)

    if len(primary_pairs) == 1:
        axes = np.array([axes])

    for row_i, (prow, lesion_row, png_path) in enumerate(primary_pairs):
        # Instead of reusing pair PNG, rerender simplified directly by loading saved pair is hard to crop.
        # Use saved pair as a single image spanning both columns in a separate combined contact sheet.
        img = load_png(png_path)

        axes[row_i, 0].imshow(img)
        axes[row_i, 0].axis("off")
        axes[row_i, 0].set_title(f"{prow['case_label']}: {prow['figure_role']}", fontsize=11, fontweight="bold", color=NAVY)

        axes[row_i, 1].axis("off")
        txt = (
            f"Patient: {prow['patient_id']}\n"
            f"Monitoring state:\n{prow.get('monitoring_state', 'NA')}\n\n"
            f"Mixed response: {'Yes' if int(prow.get('mixed_response', 0)) == 1 else 'No'}\n"
            f"Incident/progression: {'Yes' if int(prow.get('incident_or_progression', 0)) == 1 else 'No'}\n\n"
            f"Shown lesion: {int(lesion_row['lesion_id'])}\n"
            f"Phenotype:\n{lesion_row.get('response_phenotype', 'NA')}\n"
            f"Type: {lesion_row.get('lesion_type', 'NA')}\n"
            f"Target: {'Yes' if bool(lesion_row.get('target_lesion', False)) else 'No'}"
        )
        axes[row_i, 1].text(
            0.02, 0.5, txt,
            ha="left", va="center",
            fontsize=9.2, color=DARK,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1")
        )

    fig.suptitle(
        "Figure 2 draft. Representative longitudinal CT examples",
        fontsize=14.5,
        fontweight="bold",
        color=NAVY,
        y=0.995
    )

    fig.text(
        0.5, 0.006,
        "Orange/gold contours indicate the selected lesion mask. Gold indicates annotated target lesion when applicable.",
        ha="center", va="bottom",
        fontsize=8.2,
        color=MUTED
    )

    out_combined = OUT_PANEL / "Figure2_primary_3case_contact_sheet_v2.png"
    fig.savefig(out_combined, bbox_inches="tight", facecolor="white")
    fig.savefig(out_combined.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved combined primary contact sheet:", out_combined)


# ============================================================
# Special heterogeneity panel for Case 1 if secondary available
# ============================================================

case1 = [x for x in primary_pairs if str(x[0]["case_label"]) == "Case 1"]
case1_sec = [x for x in secondary_pairs if str(x[0]["case_label"]) == "Case 1"]

if len(case1) > 0 and len(case1_sec) > 0:
    imgs = [
        (case1[0][2], "Primary visual lesion"),
        (case1_sec[0][2], "Secondary visual lesion"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 8.0), dpi=260)

    for ax, (p, title) in zip(axes, imgs):
        ax.imshow(load_png(p))
        ax.axis("off")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=NAVY)

    fig.suptitle(
        "Case 1 mixed response: lesion-level heterogeneity within the same patient",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.995
    )

    out_case1 = OUT_PANEL / "Figure2_case1_mixed_response_two_lesions_v2.png"
    fig.savefig(out_case1, bbox_inches="tight", facecolor="white")
    fig.savefig(out_case1.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved Case 1 heterogeneity panel:", out_case1)


print("=" * 100)
print("DONE Figure 2 CT panel export v2")
print("Output folders:")
print(OUT_SINGLE)
print(OUT_PANEL)
print("=" * 100)
