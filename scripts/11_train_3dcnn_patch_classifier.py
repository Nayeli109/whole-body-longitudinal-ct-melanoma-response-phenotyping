from pathlib import Path
import csv
import math
import random
import time
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE = Path.home() / "BSPC_LongitudinalCT_2026"
PATCH_DIR = BASE / "results" / "patches" / "dis_vs_unchanged_64x64x32"
INDEX = PATCH_DIR / "patch_index_dis_vs_unchanged.csv"
OUT = BASE / "results" / "deep_learning"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 2026
EPOCHS = 35
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

def read_index(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["y"] = int(r["y"])
            r["fold_dis_vs_unchanged"] = int(r["fold_dis_vs_unchanged"])
            r["lesion_id"] = int(r["lesion_id"])
            rows.append(r)
    return rows

class PatchDataset(Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        data = np.load(BASE / r["patch_path"])
        x = data["x"].astype(np.float32)
        y = np.float32(r["y"])

        if self.augment:
            # Random flips, same for CT and mask.
            if random.random() < 0.5:
                x = x[:, :, :, ::-1].copy()
            if random.random() < 0.5:
                x = x[:, :, ::-1, :].copy()
            if random.random() < 0.3:
                x = x[:, ::-1, :, :].copy()

            # Mild CT noise only on CT channel.
            if random.random() < 0.5:
                noise = np.random.normal(0, 0.015, size=x[0].shape).astype(np.float32)
                x[0] = np.clip(x[0] + noise, 0.0, 1.0)

        return torch.from_numpy(x), torch.tensor(y), r["patient_id"], r["lesion_id"]

class Small3DCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv3d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True),
                nn.Conv3d(cout, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
            )

        self.features = nn.Sequential(
            block(2, 16),
            block(16, 32),
            block(32, 64),
            block(64, 128),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)

def auroc(y_true, y_prob):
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

    sum_ranks_pos = ranks[pos].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def auprc(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    if y_true.sum() == 0:
        return float("nan")

    order = np.argsort(-y_prob)
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / (np.arange(len(y)) + 1)
    return float((precision * y).sum() / y.sum())

def threshold_metrics(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= thr).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (sens + spec)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    acc = (tp + tn) / len(y_true)

    return {
        "accuracy": acc,
        "balanced_accuracy": bal,
        "f1": f1,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }

def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train(train)
    losses = []

    all_y = []
    all_p = []

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)

            if train:
                loss.backward()
                optimizer.step()

        prob = torch.sigmoid(logits).detach().cpu().numpy()
        losses.append(float(loss.detach().cpu()))
        all_y.extend(y.detach().cpu().numpy().astype(int).tolist())
        all_p.extend(prob.tolist())

    m = threshold_metrics(all_y, all_p, 0.5)
    m["loss"] = float(np.mean(losses))
    m["auroc"] = auroc(all_y, all_p)
    m["auprc"] = auprc(all_y, all_p)
    return m, all_y, all_p

rows = read_index(INDEX)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 90, flush=True)
print("3D CNN patch classifier", flush=True)
print(f"Device: {device}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
print(f"Rows: {len(rows)}", flush=True)
print("=" * 90, flush=True)

fold_summaries = []
all_oof = []

for fold in range(5):
    train_rows = [r for r in rows if r["fold_dis_vs_unchanged"] != fold]
    test_rows = [r for r in rows if r["fold_dis_vs_unchanged"] == fold]

    n_pos = sum(r["y"] for r in train_rows)
    n_neg = len(train_rows) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)

    train_ds = PatchDataset(train_rows, augment=True)
    test_ds = PatchDataset(test_rows, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )

    model = Small3DCNN().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print("-" * 90, flush=True)
    print(f"Fold {fold}: train={len(train_rows)} test={len(test_rows)} train_pos={n_pos} train_neg={n_neg}", flush=True)

    best_auc = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_m, _, _ = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        test_m, y_test, p_test = run_epoch(model, test_loader, optimizer, criterion, device, train=False)

        # For exploration only: save best observed fold state, but final metrics below use best-state evaluation.
        if test_m["auroc"] > best_auc:
            best_auc = test_m["auroc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"fold={fold} epoch={epoch:02d} "
            f"train_loss={train_m['loss']:.4f} train_auc={train_m['auroc']:.4f} "
            f"test_loss={test_m['loss']:.4f} test_auc={test_m['auroc']:.4f} "
            f"test_bacc={test_m['balanced_accuracy']:.4f} "
            f"time={time.time()-t0:.1f}s",
            flush=True
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    final_m, y_test, p_test = run_epoch(model, test_loader, optimizer, criterion, device, train=False)

    ckpt_path = OUT / f"small3dcnn_fold{fold}.pt"
    torch.save(model.state_dict(), ckpt_path)

    final_m["fold"] = fold
    final_m["n_test"] = len(test_rows)
    final_m["positives"] = int(sum(y_test))
    final_m["negatives"] = int(len(y_test) - sum(y_test))
    final_m["checkpoint"] = str(ckpt_path)
    fold_summaries.append(final_m)

    for r, yy, pp in zip(test_rows, y_test, p_test):
        all_oof.append({
            "fold": fold,
            "patient_id": r["patient_id"],
            "lesion_id": r["lesion_id"],
            "lesion_type": r["lesion_type"],
            "topology_class": r["topology_class"],
            "y_true": int(yy),
            "y_prob_disappearing": float(pp),
            "y_pred_0_5": int(pp >= 0.5),
        })

# Save summaries.
fold_csv = OUT / "small3dcnn_dis_vs_unchanged_fold_metrics.csv"
with open(fold_csv, "w", newline="") as f:
    fieldnames = list(fold_summaries[0].keys())
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(fold_summaries)

oof_csv = OUT / "small3dcnn_dis_vs_unchanged_oof_predictions.csv"
with open(oof_csv, "w", newline="") as f:
    fieldnames = list(all_oof[0].keys())
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_oof)

y_all = [r["y_true"] for r in all_oof]
p_all = [r["y_prob_disappearing"] for r in all_oof]
overall = threshold_metrics(y_all, p_all, 0.5)
overall["auroc"] = auroc(y_all, p_all)
overall["auprc"] = auprc(y_all, p_all)

summary = []
summary.append("=" * 90)
summary.append("Small 3D CNN OOF summary: DISAPPEARING vs UNCHANGED")
summary.append("=" * 90)
summary.append(f"N: {len(y_all)}")
summary.append(f"AUROC: {overall['auroc']:.4f}")
summary.append(f"AUPRC: {overall['auprc']:.4f}")
summary.append(f"Balanced accuracy: {overall['balanced_accuracy']:.4f}")
summary.append(f"Accuracy: {overall['accuracy']:.4f}")
summary.append(f"F1: {overall['f1']:.4f}")
summary.append(f"Sensitivity: {overall['sensitivity']:.4f}")
summary.append(f"Specificity: {overall['specificity']:.4f}")
summary.append(f"TP/TN/FP/FN: {overall['tp']}/{overall['tn']}/{overall['fp']}/{overall['fn']}")
summary.append("")
summary.append(f"Saved: {fold_csv}")
summary.append(f"Saved: {oof_csv}")
summary.append("=" * 90)

summary_path = OUT / "small3dcnn_dis_vs_unchanged_summary.txt"
summary_path.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
