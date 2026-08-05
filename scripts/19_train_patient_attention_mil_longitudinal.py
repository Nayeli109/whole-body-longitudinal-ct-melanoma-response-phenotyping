from pathlib import Path
import os
import csv
import math
import random
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BASE = Path.home() / "BSPC_LongitudinalCT_2026"
INPUT = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"

ENDPOINT = os.environ.get("ENDPOINT", "mixed_response")
SEED = int(os.environ.get("SEED", "2026"))
EPOCHS = int(os.environ.get("EPOCHS", "300"))
PATIENCE = int(os.environ.get("PATIENCE", "45"))
LR = float(os.environ.get("LR", "1e-3"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", "128"))
DROPOUT = float(os.environ.get("DROPOUT", "0.25"))

OUT = BASE / "results" / "longitudinal_mil" / f"attention_mil_{ENDPOINT}"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        s = str(x).strip()
        if s == "" or s.lower() in {"nan", "none", "null"}:
            return default
        return float(s)
    except Exception:
        return default


def safe_bool(x):
    s = str(x).strip().lower()
    return s in {"true", "1", "yes", "y"}


def auroc(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Pairwise AUC with tie handling.
    comp = pos[:, None] - neg[None, :]
    return float((np.sum(comp > 0) + 0.5 * np.sum(comp == 0)) / comp.size)


def auprc(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_score)
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / (np.arange(len(y)) + 1)
    return float((precision * y).sum() / y.sum())


def binary_metrics(y_true, y_score, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) else 0.0
    bacc = 0.5 * (sens + spec)
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0

    return {
        "auroc": auroc(y_true, y_score),
        "auprc": auprc(y_true, y_score),
        "balanced_accuracy": bacc,
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "sensitivity": sens,
        "specificity": spec,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def choose_threshold(y_true, y_score):
    best_thr = 0.5
    best_bacc = -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        bacc = binary_metrics(y_true, y_score, thr)["balanced_accuracy"]
        if bacc > best_bacc:
            best_bacc = bacc
            best_thr = float(thr)
    return best_thr, best_bacc


def stratified_patient_folds(patient_ids, labels, n_folds=5):
    rng = random.Random(SEED)
    pos = [pid for pid in patient_ids if labels[pid] == 1]
    neg = [pid for pid in patient_ids if labels[pid] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    folds = [[] for _ in range(n_folds)]
    for i, pid in enumerate(pos):
        folds[i % n_folds].append(pid)
    for i, pid in enumerate(neg):
        folds[i % n_folds].append(pid)

    return folds


def inner_train_val_split(train_pids, labels, val_fraction=0.20, fold_seed=0):
    rng = random.Random(SEED + 1000 + fold_seed)
    pos = [pid for pid in train_pids if labels[pid] == 1]
    neg = [pid for pid in train_pids if labels[pid] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    n_pos_val = max(1, int(round(len(pos) * val_fraction)))
    n_neg_val = max(1, int(round(len(neg) * val_fraction)))

    val = set(pos[:n_pos_val] + neg[:n_neg_val])
    train = [pid for pid in train_pids if pid not in val]
    val = list(val)
    return train, val


class AttentionMIL(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.25):
        super().__init__()

        self.instance_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Gated attention MIL, more stable than a single tanh attention.
        self.attn_v = nn.Linear(hidden_dim, hidden_dim)
        self.attn_u = nn.Linear(hidden_dim, hidden_dim)
        self.attn_w = nn.Linear(hidden_dim, 1)

        self.patient_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        # x: [n_lesions, feature_dim]
        h = self.instance_encoder(x)
        gated = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        attn_logits = self.attn_w(gated).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=0)
        bag = torch.sum(attn_weights.unsqueeze(-1) * h, dim=0)
        logit = self.patient_head(bag).squeeze()
        return logit, attn_weights


rows = read_csv(INPUT)

by_patient = defaultdict(list)
for r in rows:
    by_patient[str(r["patient_id"])].append(r)

patient_ids = sorted(by_patient.keys())

# Patient-level label definitions from longitudinal matrix.
patient_labels = {}
patient_stats = {}

for pid in patient_ids:
    lesions = by_patient[pid]
    topo = Counter(str(r["topology_class"]).upper() for r in lesions)

    has_disappearing = topo["DISAPPEARING"] > 0
    has_other_active = (topo["UNCHANGED"] + topo["MERGING"] + topo["NEWLYAPPEARING"]) > 0
    mixed_response = int(has_disappearing and has_other_active)

    matched = [r for r in lesions if str(r["topology_class"]).upper() in {"UNCHANGED", "DISAPPEARING"}]
    bl = sum(safe_float(r.get("volume_bl_state"), 0.0) for r in matched)
    fu = sum(safe_float(r.get("volume_fu_state"), 0.0) for r in matched)
    rel_burden_change = (fu - bl) / bl if bl > 0 else np.nan

    incident_or_progression = int((topo["NEWLYAPPEARING"] > 0) or (np.isfinite(rel_burden_change) and rel_burden_change >= 0.20))

    if ENDPOINT == "mixed_response":
        y = mixed_response
    elif ENDPOINT == "incident_or_progression":
        y = incident_or_progression
    else:
        raise ValueError(f"Unknown ENDPOINT: {ENDPOINT}")

    patient_labels[pid] = int(y)
    patient_stats[pid] = {
        "n_lesions": len(lesions),
        "n_disappearing": topo["DISAPPEARING"],
        "n_unchanged": topo["UNCHANGED"],
        "n_merging": topo["MERGING"],
        "n_new": topo["NEWLYAPPEARING"],
        "matched_total_volume_bl": bl,
        "matched_total_volume_fu": fu,
        "matched_relative_burden_change": rel_burden_change,
    }


numeric_names = [
    "volume_bl_state",
    "volume_fu_state",
    "log_volume_bl",
    "log_volume_fu",
    "delta_log_volume",
    "absolute_volume_change",
    "relative_volume_change",
]

organs_all = sorted(set(str(r.get("lesion_type", "Unknown")) for r in rows))
organ_to_idx = {o: i for i, o in enumerate(organs_all)}

def lesion_raw_numeric(r):
    vals = []
    for name in numeric_names:
        v = safe_float(r.get(name), np.nan)
        if name == "relative_volume_change" and np.isfinite(v):
            v = max(min(v, 5.0), -5.0)
        vals.append(v)

    vals.append(1.0 if safe_bool(r.get("baseline_present", False)) else 0.0)
    vals.append(1.0 if safe_bool(r.get("followup_present", False)) else 0.0)
    vals.append(1.0 if safe_bool(r.get("target_lesion", False)) else 0.0)
    return vals


def fit_preprocessor(train_pids):
    mat = []
    for pid in train_pids:
        for r in by_patient[pid]:
            mat.append(lesion_raw_numeric(r))
    mat = np.asarray(mat, dtype=np.float32)

    med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    mat_imp = np.where(np.isfinite(mat), mat, med[None, :])

    mean = mat_imp.mean(axis=0)
    std = mat_imp.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)

    return med.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def transform_patient(pid, med, mean, std):
    feats = []
    for r in by_patient[pid]:
        nums = np.asarray(lesion_raw_numeric(r), dtype=np.float32)
        nums = np.where(np.isfinite(nums), nums, med)
        nums = (nums - mean) / std

        organ = str(r.get("lesion_type", "Unknown"))
        one = np.zeros(len(organs_all), dtype=np.float32)
        one[organ_to_idx.get(organ, 0)] = 1.0

        feats.append(np.concatenate([nums, one]).astype(np.float32))

    return np.stack(feats, axis=0)


def evaluate(model, pids, med, mean, std, device, threshold=0.5):
    model.eval()
    ys, ps = [], []

    with torch.no_grad():
        for pid in pids:
            x = transform_patient(pid, med, mean, std)
            xt = torch.from_numpy(x).to(device)
            logit, attn = model(xt)
            prob = torch.sigmoid(logit).item()
            ys.append(patient_labels[pid])
            ps.append(prob)

    return binary_metrics(ys, ps, threshold), ys, ps


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
labels_count = Counter(patient_labels.values())

print("=" * 100, flush=True)
print("Patient-level Attention-MIL for longitudinal response phenotyping", flush=True)
print(f"Endpoint: {ENDPOINT}", flush=True)
print(f"Patients: {len(patient_ids)}", flush=True)
print(f"Label counts: {dict(labels_count)}", flush=True)
print(f"Organs encoded: {organs_all}", flush=True)
print(f"Device: {device}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
print("=" * 100, flush=True)

outer_folds = stratified_patient_folds(patient_ids, patient_labels, n_folds=5)

fold_records = []
oof_rows = []
attention_rows = []

for fold_idx in range(5):
    test_pids = sorted(outer_folds[fold_idx])
    trainval_pids = sorted([pid for i, fold in enumerate(outer_folds) if i != fold_idx for pid in fold])
    train_pids, val_pids = inner_train_val_split(trainval_pids, patient_labels, val_fraction=0.20, fold_seed=fold_idx)

    med, mean, std = fit_preprocessor(train_pids)
    in_dim = len(lesion_raw_numeric(by_patient[train_pids[0]][0])) + len(organs_all)

    y_train = np.asarray([patient_labels[pid] for pid in train_pids])
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32).to(device)

    model = AttentionMIL(in_dim=in_dim, hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_auc = -1.0
    best_epoch = -1
    best_state = None
    best_val_probs = None
    best_val_y = None
    bad = 0

    print("-" * 100, flush=True)
    print(
        f"Fold {fold_idx}: train={len(train_pids)} val={len(val_pids)} test={len(test_pids)} "
        f"train_pos={pos} train_neg={neg} in_dim={in_dim}",
        flush=True,
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(train_pids)
        losses = []

        for pid in train_pids:
            x = transform_patient(pid, med, mean, std)
            xt = torch.from_numpy(x).to(device)
            yt = torch.tensor(float(patient_labels[pid]), dtype=torch.float32).to(device)

            optimizer.zero_grad(set_to_none=True)
            logit, attn = model(xt)
            loss = criterion(logit.view(1), yt.view(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_m, val_y, val_p = evaluate(model, val_pids, med, mean, std, device)
        val_auc = val_m["auroc"]

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = list(val_p)
            best_val_y = list(val_y)
            bad = 0
        else:
            bad += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"fold={fold_idx} epoch={epoch:03d} "
                f"loss={np.mean(losses):.4f} "
                f"val_auc={val_auc:.4f} val_bacc={val_m['balanced_accuracy']:.4f} "
                f"best_auc={best_val_auc:.4f}@{best_epoch} bad={bad}",
                flush=True,
            )

        if bad >= PATIENCE:
            print(f"Early stopping fold {fold_idx} at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    model.to(device)

    val_thr, val_thr_bacc = choose_threshold(best_val_y, best_val_probs)

    train_m, train_y, train_p = evaluate(model, train_pids, med, mean, std, device)
    val_m, val_y, val_p = evaluate(model, val_pids, med, mean, std, device, threshold=val_thr)
    test_m, test_y, test_p = evaluate(model, test_pids, med, mean, std, device)
    test_m_thr, _, _ = evaluate(model, test_pids, med, mean, std, device, threshold=val_thr)

    fold_record = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "train_n": len(train_pids),
        "val_n": len(val_pids),
        "test_n": len(test_pids),
        "train_auroc": train_m["auroc"],
        "val_auroc": binary_metrics(val_y, val_p)["auroc"],
        "test_auroc": test_m["auroc"],
        "test_auprc": test_m["auprc"],
        "test_bacc_0_5": test_m["balanced_accuracy"],
        "val_selected_threshold": val_thr,
        "test_bacc_val_threshold": test_m_thr["balanced_accuracy"],
        "test_f1_val_threshold": test_m_thr["f1"],
    }
    fold_records.append(fold_record)

    print(
        f"Fold {fold_idx} final: train_auc={train_m['auroc']:.4f} "
        f"val_auc={binary_metrics(val_y, val_p)['auroc']:.4f} "
        f"test_auc={test_m['auroc']:.4f} "
        f"test_bacc@thr={test_m_thr['balanced_accuracy']:.4f}",
        flush=True,
    )

    model.eval()
    with torch.no_grad():
        for pid, yy, pp in zip(test_pids, test_y, test_p):
            st = patient_stats[pid]
            oof_rows.append({
                "fold": fold_idx,
                "patient_id": pid,
                "y_true": int(yy),
                "y_prob": float(pp),
                "y_pred_0_5": int(pp >= 0.5),
                "y_pred_val_threshold": int(pp >= val_thr),
                "val_selected_threshold": float(val_thr),
                **st,
            })

            x = transform_patient(pid, med, mean, std)
            xt = torch.from_numpy(x).to(device)
            logit, attn = model(xt)
            attn_np = attn.detach().cpu().numpy()

            lesions = by_patient[pid]
            for li, (r, aw) in enumerate(zip(lesions, attn_np)):
                attention_rows.append({
                    "fold": fold_idx,
                    "patient_id": pid,
                    "lesion_id": r.get("lesion_id", ""),
                    "lesion_type": r.get("lesion_type", ""),
                    "topology_class": r.get("topology_class", ""),
                    "response_phenotype": r.get("response_phenotype", ""),
                    "volume_bl_state": r.get("volume_bl_state", ""),
                    "volume_fu_state": r.get("volume_fu_state", ""),
                    "delta_log_volume": r.get("delta_log_volume", ""),
                    "relative_volume_change": r.get("relative_volume_change", ""),
                    "attention_weight": float(aw),
                    "patient_y_true": int(yy),
                    "patient_y_prob": float(pp),
                })


# Overall OOF metrics.
y_all = [int(r["y_true"]) for r in oof_rows]
p_all = [float(r["y_prob"]) for r in oof_rows]
thr_all = [float(r["val_selected_threshold"]) for r in oof_rows]
pred_thr = [int(p >= t) for p, t in zip(p_all, thr_all)]

overall_05 = binary_metrics(y_all, p_all, threshold=0.5)

# Direct tuned metrics.
y_np = np.asarray(y_all)
pred_np = np.asarray(pred_thr)
tp = int(((y_np == 1) & (pred_np == 1)).sum())
tn = int(((y_np == 0) & (pred_np == 0)).sum())
fp = int(((y_np == 0) & (pred_np == 1)).sum())
fn = int(((y_np == 1) & (pred_np == 0)).sum())
sens = tp / (tp + fn) if (tp + fn) else 0.0
spec = tn / (tn + fp) if (tn + fp) else 0.0
prec = tp / (tp + fp) if (tp + fp) else 0.0
f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
overall_thr = {
    "balanced_accuracy": 0.5 * (sens + spec),
    "accuracy": (tp + tn) / len(y_np),
    "f1": f1,
    "precision": prec,
    "sensitivity": sens,
    "specificity": spec,
    "tp": tp,
    "tn": tn,
    "fp": fp,
    "fn": fn,
}


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


fold_csv = OUT / f"19_attention_mil_{ENDPOINT}_fold_metrics.csv"
oof_csv = OUT / f"19_attention_mil_{ENDPOINT}_patient_oof_predictions.csv"
attn_csv = OUT / f"19_attention_mil_{ENDPOINT}_lesion_attention_weights.csv"
summary_txt = OUT / f"19_attention_mil_{ENDPOINT}_summary.txt"

write_csv(fold_csv, fold_records)
write_csv(oof_csv, oof_rows)
write_csv(attn_csv, attention_rows)

# Top attention lesions.
top_attention = sorted(attention_rows, key=lambda r: r["attention_weight"], reverse=True)[:30]

summary = []
summary.append("=" * 100)
summary.append("Patient-level Attention-MIL longitudinal response phenotyping")
summary.append("=" * 100)
summary.append(f"Endpoint: {ENDPOINT}")
summary.append(f"Patients: {len(patient_ids)}")
summary.append(f"Label counts: {dict(labels_count)}")
summary.append("")
summary.append("OOF metrics at threshold 0.5:")
for k in ["auroc", "auprc", "balanced_accuracy", "accuracy", "f1", "precision", "sensitivity", "specificity", "tp", "tn", "fp", "fn"]:
    summary.append(f"{k}: {overall_05[k]}")
summary.append("")
summary.append("OOF metrics using validation-selected thresholds:")
for k in ["balanced_accuracy", "accuracy", "f1", "precision", "sensitivity", "specificity", "tp", "tn", "fp", "fn"]:
    summary.append(f"{k}: {overall_thr[k]}")
summary.append("")
summary.append("Fold metrics:")
for r in fold_records:
    summary.append(str(r))
summary.append("")
summary.append("Top attention-weighted lesions:")
for r in top_attention:
    summary.append(str(r))
summary.append("")
summary.append(f"Saved: {fold_csv}")
summary.append(f"Saved: {oof_csv}")
summary.append(f"Saved: {attn_csv}")
summary.append("=" * 100)

summary_txt.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
