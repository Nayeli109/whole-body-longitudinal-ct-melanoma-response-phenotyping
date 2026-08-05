from pathlib import Path
import os, csv, math, time, random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
PATCH_INDEX = BASE / "results" / "patches" / "dis_vs_unchanged_64x64x32" / "patch_index_dis_vs_unchanged.csv"
FEATURES_CSV = BASE / "results" / "features" / "baseline_ct_lesion_handcrafted_features.csv"

SUBSET = os.environ.get("SUBSET", "all")  # all or liver
SEED = int(os.environ.get("SEED", "2026"))
EPOCHS = int(os.environ.get("EPOCHS", "80"))
PATIENCE = int(os.environ.get("PATIENCE", "14"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "12"))
LR = float(os.environ.get("LR", "8e-4"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "8"))

OUT = BASE / "results" / "deep_learning" / f"hybrid_3dresnet_attention_{SUBSET}"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

patch_rows = read_csv_rows(PATCH_INDEX)
feature_rows = read_csv_rows(FEATURES_CSV)

feature_map = {}
for r in feature_rows:
    key = (str(r["patient_id"]), str(r["lesion_id"]))
    feature_map[key] = r

rows = []
for r in patch_rows:
    key = (str(r["patient_id"]), str(r["lesion_id"]))
    if key not in feature_map:
        continue

    fr = feature_map[key]
    rr = dict(r)
    rr.update({f"feat__{k}": v for k, v in fr.items()})

    rr["y"] = int(rr["y"])
    rr["fold_dis_vs_unchanged"] = int(rr["fold_dis_vs_unchanged"])
    rr["patient_id"] = str(rr["patient_id"])
    rr["lesion_id"] = str(rr["lesion_id"])

    if SUBSET == "liver":
        if rr.get("lesion_type") != "Liver":
            continue

    rows.append(rr)

numeric_feature_names = [
    "log_volume_bl", "cog_bl_x", "cog_bl_y", "cog_bl_z",
    "patient_n_baseline_lesions", "patient_total_baseline_volume",
    "patient_median_baseline_volume", "patient_max_baseline_volume",
    "lesion_volume_fraction_of_patient", "lesion_volume_rank_within_patient",
]

# Add handcrafted CT/radiomics-like features.
if feature_rows:
    header = list(feature_rows[0].keys())
    for c in header:
        if c.startswith(("hu_", "bbox_", "pca_", "shape_", "mask_")):
            numeric_feature_names.append(c)

numeric_feature_names = list(dict.fromkeys(numeric_feature_names))
categorical_feature_names = ["lesion_type", "target_lesion"]

def to_float(x):
    try:
        if x is None or x == "" or str(x).lower() == "nan":
            return np.nan
        return float(x)
    except Exception:
        return np.nan

def get_feat(row, name):
    return row.get(f"feat__{name}", row.get(name, ""))

def build_preprocessor(train_rows):
    num_mat = []
    for r in train_rows:
        vals = [to_float(get_feat(r, c)) for c in numeric_feature_names]
        num_mat.append(vals)
    num_mat = np.asarray(num_mat, dtype=np.float32)

    med = np.nanmedian(num_mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    num_imp = np.where(np.isfinite(num_mat), num_mat, med[None, :])
    mean = num_imp.mean(axis=0)
    std = num_imp.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)

    cat_maps = {}
    for c in categorical_feature_names:
        vals = []
        for r in train_rows:
            v = str(get_feat(r, c))
            if v == "" or v.lower() == "nan":
                v = "__MISSING__"
            vals.append(v)
        cats = sorted(set(vals))
        cats.append("__UNK__")
        cat_maps[c] = {v: i for i, v in enumerate(cats)}

    dim = len(numeric_feature_names) + sum(len(m) for m in cat_maps.values())
    return {"med": med, "mean": mean, "std": std, "cat_maps": cat_maps, "dim": dim}

def transform_tabular(row, prep):
    nums = np.asarray([to_float(get_feat(row, c)) for c in numeric_feature_names], dtype=np.float32)
    nums = np.where(np.isfinite(nums), nums, prep["med"])
    nums = (nums - prep["mean"]) / prep["std"]

    cats_all = []
    for c in categorical_feature_names:
        mapping = prep["cat_maps"][c]
        v = str(get_feat(row, c))
        if v == "" or v.lower() == "nan":
            v = "__MISSING__"
        if v not in mapping:
            v = "__UNK__"
        one = np.zeros(len(mapping), dtype=np.float32)
        one[mapping[v]] = 1.0
        cats_all.append(one)

    if cats_all:
        return np.concatenate([nums.astype(np.float32)] + cats_all).astype(np.float32)
    return nums.astype(np.float32)

def patient_inner_split(trainval_rows, fold_seed):
    rng = random.Random(SEED + 1000 + fold_seed)
    patient_ids = sorted(set(r["patient_id"] for r in trainval_rows))
    rng.shuffle(patient_ids)

    by_patient = {}
    for r in trainval_rows:
        by_patient.setdefault(r["patient_id"], []).append(r)

    total = len(trainval_rows)
    target_val = max(1, int(0.20 * total))

    val_patients = set()
    val_n = 0
    for pid in patient_ids:
        val_patients.add(pid)
        val_n += len(by_patient[pid])
        yv = [rr["y"] for p in val_patients for rr in by_patient[p]]
        if val_n >= target_val and sum(yv) > 5 and (len(yv) - sum(yv)) > 5:
            break

    train_rows = [r for r in trainval_rows if r["patient_id"] not in val_patients]
    val_rows = [r for r in trainval_rows if r["patient_id"] in val_patients]

    return train_rows, val_rows

class HybridDataset(Dataset):
    def __init__(self, rows, prep, augment=False):
        self.rows = rows
        self.prep = prep
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]

        arr = np.load(BASE / r["patch_path"])
        x = arr["x"].astype(np.float32)
        tab = transform_tabular(r, self.prep)
        y = np.float32(r["y"])

        if self.augment:
            if random.random() < 0.5:
                x = x[:, :, :, ::-1].copy()
            if random.random() < 0.5:
                x = x[:, :, ::-1, :].copy()
            if random.random() < 0.25:
                x = x[:, ::-1, :, :].copy()

            # CT channel brightness/noise only.
            if random.random() < 0.5:
                x[0] = np.clip(x[0] + np.random.normal(0, 0.018, x[0].shape).astype(np.float32), 0, 1)
            if random.random() < 0.4:
                scale = np.random.uniform(0.94, 1.06)
                x[0] = np.clip(x[0] * scale, 0, 1)

        return (
            torch.from_numpy(x),
            torch.from_numpy(tab),
            torch.tensor(y),
            r["patient_id"],
            r["lesion_id"],
            r["lesion_type"],
        )

class SEBlock3D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1, 1)
        return x * w

class ResBlock3D(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=cout)
        self.conv2 = nn.Conv3d(cout, cout, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=cout)
        self.se = SEBlock3D(cout)

        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(
                nn.Conv3d(cin, cout, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=cout),
            )
        else:
            self.skip = nn.Identity()

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        identity = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        out = out + identity
        return self.act(out)

class Hybrid3DResNetAttention(nn.Module):
    def __init__(self, tab_dim):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv3d(2, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )

        self.img_encoder = nn.Sequential(
            ResBlock3D(32, 32, stride=1),
            ResBlock3D(32, 64, stride=2),
            ResBlock3D(64, 64, stride=1),
            ResBlock3D(64, 128, stride=2),
            ResBlock3D(128, 128, stride=1),
            ResBlock3D(128, 256, stride=2),
            ResBlock3D(256, 256, stride=1),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )

        self.img_proj = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
        )

        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        self.attn = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=4,
            dropout=0.15,
            batch_first=True,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, x, tab):
        img = self.img_encoder(self.stem(x))
        img = self.img_proj(img)
        tab = self.tab_proj(tab)

        tokens = torch.stack([img, tab], dim=1)
        fused, _ = self.attn(tokens, tokens, tokens)
        pooled = fused.mean(dim=1)
        return self.head(pooled).squeeze(1)

def auroc_score(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    pos = y_true == 1
    neg = y_true == 0
    n_pos = pos.sum()
    n_neg = neg.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_prob)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_prob) + 1)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def auprc_score(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_prob)
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / (np.arange(len(y)) + 1)
    return float((precision * y).sum() / y.sum())

def metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= thr).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    acc = (tp + tn) / len(y_true)
    bacc = 0.5 * (sens + spec)
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0

    return {
        "auroc": auroc_score(y_true, y_prob),
        "auprc": auprc_score(y_true, y_prob),
        "balanced_accuracy": bacc,
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }

def choose_threshold(y_true, y_prob):
    best_thr, best_bacc = 0.5, -1
    for thr in np.linspace(0.05, 0.95, 181):
        bacc = metrics(y_true, y_prob, thr)["balanced_accuracy"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_thr = float(thr)
    return best_thr, best_bacc

def run_eval(model, loader, criterion, device):
    model.eval()
    losses, ys, probs = [], [], []

    with torch.no_grad():
        for x, tab, y, *_ in loader:
            x = x.to(device, non_blocking=True)
            tab = tab.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(x, tab)
                loss = criterion(logits, y)

            p = torch.sigmoid(logits).detach().cpu().numpy()
            losses.append(float(loss.detach().cpu()))
            ys.extend(y.detach().cpu().numpy().astype(int).tolist())
            probs.extend(p.tolist())

    m = metrics(ys, probs, 0.5)
    m["loss"] = float(np.mean(losses))
    return m, ys, probs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 100, flush=True)
print("Hybrid 3D ResNet-SE + tabular MLP + attention fusion", flush=True)
print(f"Subset: {SUBSET}", flush=True)
print(f"Device: {device}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
print(f"Rows: {len(rows)}", flush=True)
print(f"Patients: {len(set(r['patient_id'] for r in rows))}", flush=True)
print(f"Positives: {sum(r['y'] for r in rows)} | Negatives: {len(rows)-sum(r['y'] for r in rows)}", flush=True)
print("=" * 100, flush=True)

fold_summaries = []
all_oof = []

for fold in range(5):
    test_rows = [r for r in rows if r["fold_dis_vs_unchanged"] == fold]
    trainval_rows = [r for r in rows if r["fold_dis_vs_unchanged"] != fold]

    train_rows, val_rows = patient_inner_split(trainval_rows, fold)

    prep = build_preprocessor(train_rows)

    train_ds = HybridDataset(train_rows, prep, augment=True)
    val_ds = HybridDataset(val_rows, prep, augment=False)
    test_ds = HybridDataset(test_rows, prep, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    train_pos = sum(r["y"] for r in train_rows)
    train_neg = len(train_rows) - train_pos
    pos_weight = torch.tensor([train_neg / max(train_pos, 1)], dtype=torch.float32, device=device)

    model = Hybrid3DResNetAttention(tab_dim=prep["dim"]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_auc = -1
    best_epoch = -1
    best_state = None
    best_val_probs = None
    best_val_y = None
    bad_epochs = 0

    print("-" * 100, flush=True)
    print(
        f"Fold {fold} | train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} "
        f"train_pos={train_pos} train_neg={train_neg} tab_dim={prep['dim']}",
        flush=True
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        t0 = time.time()

        for x, tab, y, *_ in train_loader:
            x = x.to(device, non_blocking=True)
            tab = tab.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(x, tab)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            losses.append(float(loss.detach().cpu()))

        scheduler.step()

        val_m, val_y, val_p = run_eval(model, val_loader, criterion, device)
        val_auc = val_m["auroc"]

        improved = val_auc > best_val_auc + 1e-4
        if improved:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = val_p
            best_val_y = val_y
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f"fold={fold} epoch={epoch:03d} "
            f"train_loss={np.mean(losses):.4f} "
            f"val_auc={val_m['auroc']:.4f} val_auprc={val_m['auprc']:.4f} "
            f"val_bacc={val_m['balanced_accuracy']:.4f} "
            f"best_auc={best_val_auc:.4f}@{best_epoch} "
            f"bad={bad_epochs} time={time.time()-t0:.1f}s",
            flush=True
        )

        if bad_epochs >= PATIENCE:
            print(f"Early stopping fold {fold} at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)

    val_thr, val_thr_bacc = choose_threshold(best_val_y, best_val_probs)
    test_m_default, test_y, test_p = run_eval(model, test_loader, criterion, device)
    test_m_tuned = metrics(test_y, test_p, val_thr)

    ckpt = OUT / f"hybrid3dresnet_attention_{SUBSET}_fold{fold}.pt"
    torch.save(model.state_dict(), ckpt)

    fold_record = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "val_selected_threshold": val_thr,
        "val_threshold_bacc": val_thr_bacc,
        "test_n": len(test_y),
        "test_pos": int(sum(test_y)),
        "test_neg": int(len(test_y)-sum(test_y)),
        "test_auroc": test_m_default["auroc"],
        "test_auprc": test_m_default["auprc"],
        "test_bacc_default": test_m_default["balanced_accuracy"],
        "test_bacc_val_threshold": test_m_tuned["balanced_accuracy"],
        "test_f1_default": test_m_default["f1"],
        "test_f1_val_threshold": test_m_tuned["f1"],
        "checkpoint": str(ckpt),
    }
    fold_summaries.append(fold_record)

    for r, yy, pp in zip(test_rows, test_y, test_p):
        all_oof.append({
            "fold": fold,
            "patient_id": r["patient_id"],
            "lesion_id": r["lesion_id"],
            "lesion_type": r["lesion_type"],
            "topology_class": r["topology_class"],
            "y_true": int(yy),
            "y_prob_disappearing": float(pp),
            "val_selected_threshold": float(val_thr),
            "y_pred_default_0_5": int(pp >= 0.5),
            "y_pred_val_threshold": int(pp >= val_thr),
        })

# Save outputs.
fold_csv = OUT / f"hybrid3dresnet_attention_{SUBSET}_fold_metrics.csv"
with open(fold_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(fold_summaries[0].keys()))
    writer.writeheader()
    writer.writerows(fold_summaries)

oof_csv = OUT / f"hybrid3dresnet_attention_{SUBSET}_oof_predictions.csv"
with open(oof_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_oof[0].keys()))
    writer.writeheader()
    writer.writerows(all_oof)

y_all = [r["y_true"] for r in all_oof]
p_all = [r["y_prob_disappearing"] for r in all_oof]
pred_tuned = [r["y_pred_val_threshold"] for r in all_oof]

overall_default = metrics(y_all, p_all, 0.5)

# Metrics for tuned predictions directly.
y_np = np.asarray(y_all)
pred_np = np.asarray(pred_tuned)
tp = int(((y_np == 1) & (pred_np == 1)).sum())
tn = int(((y_np == 0) & (pred_np == 0)).sum())
fp = int(((y_np == 0) & (pred_np == 1)).sum())
fn = int(((y_np == 1) & (pred_np == 0)).sum())
sens = tp / (tp + fn) if (tp + fn) else 0.0
spec = tn / (tn + fp) if (tn + fp) else 0.0
prec = tp / (tp + fp) if (tp + fp) else 0.0
f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
overall_tuned = {
    "balanced_accuracy": 0.5 * (sens + spec),
    "accuracy": float((tp + tn) / len(y_np)),
    "f1": f1,
    "precision": prec,
    "sensitivity": sens,
    "specificity": spec,
    "tp": tp, "tn": tn, "fp": fp, "fn": fn,
}

summary = []
summary.append("=" * 100)
summary.append("Hybrid 3D ResNet-SE + tabular MLP + attention fusion OOF summary")
summary.append("=" * 100)
summary.append(f"Subset: {SUBSET}")
summary.append(f"N: {len(y_all)}")
summary.append(f"Patients: {len(set(r['patient_id'] for r in rows))}")
summary.append("")
summary.append("Default threshold 0.5:")
for k in ["auroc", "auprc", "balanced_accuracy", "accuracy", "f1", "precision", "sensitivity", "specificity", "tp", "tn", "fp", "fn"]:
    summary.append(f"{k}: {overall_default[k]}")
summary.append("")
summary.append("Val-selected threshold predictions:")
for k in ["balanced_accuracy", "accuracy", "f1", "precision", "sensitivity", "specificity", "tp", "tn", "fp", "fn"]:
    summary.append(f"{k}: {overall_tuned[k]}")
summary.append("")
summary.append("Fold summary:")
for fr in fold_summaries:
    summary.append(str(fr))
summary.append("")
summary.append(f"Saved: {fold_csv}")
summary.append(f"Saved: {oof_csv}")
summary.append("=" * 100)

summary_path = OUT / f"hybrid3dresnet_attention_{SUBSET}_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
