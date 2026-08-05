from pathlib import Path
import os, csv, random
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn

BASE = Path.home() / "BSPC_LongitudinalCT_2026"

FEATURES = BASE / "results" / "features" / "baseline_ct_lesion_handcrafted_features.csv"
LONG = BASE / "results" / "longitudinal" / "17_longitudinal_lesion_response_matrix.csv"

ENDPOINT = os.environ.get("ENDPOINT", "mixed_response")
MODEL_TYPE = os.environ.get("MODEL_TYPE", "set_transformer")  # set_transformer or deepsets
SEED = int(os.environ.get("SEED", "2026"))
EPOCHS = int(os.environ.get("EPOCHS", "250"))
PATIENCE = int(os.environ.get("PATIENCE", "40"))
LR = float(os.environ.get("LR", "1e-3"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", "96"))
NUM_HEADS = int(os.environ.get("NUM_HEADS", "4"))
DROPOUT = float(os.environ.get("DROPOUT", "0.25"))

OUT = BASE / "results" / "baseline_set_transformer" / f"{MODEL_TYPE}_{ENDPOINT}"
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
        if s == "" or s.lower() in {"nan", "none", "null", "true", "false"}:
            return default
        return float(s)
    except Exception:
        return default

def safe_bool(x):
    return str(x).strip().lower() in {"true", "1", "yes", "y"}

def auroc(y_true, y_score):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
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

def metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    pred = (p >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    acc = (tp + tn) / len(y) if len(y) else 0.0
    bacc = 0.5 * (sens + spec)
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    return {
        "auroc": auroc(y, p), "auprc": auprc(y, p),
        "balanced_accuracy": bacc, "accuracy": acc, "f1": f1,
        "precision": prec, "sensitivity": sens, "specificity": spec,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }

def choose_threshold(y, p):
    best_thr, best_bacc = 0.5, -1
    for thr in np.linspace(0.05, 0.95, 181):
        bacc = metrics(y, p, thr)["balanced_accuracy"]
        if bacc > best_bacc:
            best_thr, best_bacc = float(thr), bacc
    return best_thr

def stratified_folds(patient_ids, labels, n_folds=5):
    rng = random.Random(SEED)
    pos = [p for p in patient_ids if labels[p] == 1]
    neg = [p for p in patient_ids if labels[p] == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    folds = [[] for _ in range(n_folds)]
    for i, p in enumerate(pos):
        folds[i % n_folds].append(p)
    for i, p in enumerate(neg):
        folds[i % n_folds].append(p)
    return folds

def inner_split(trainval, labels, val_fraction=0.2, fold_seed=0):
    rng = random.Random(SEED + 999 + fold_seed)
    pos = [p for p in trainval if labels[p] == 1]
    neg = [p for p in trainval if labels[p] == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    nvp = max(1, int(round(len(pos) * val_fraction)))
    nvn = max(1, int(round(len(neg) * val_fraction)))
    val = set(pos[:nvp] + neg[:nvn])
    train = [p for p in trainval if p not in val]
    return train, list(val)

# ----------------------------
# Labels from future longitudinal follow-up.
# These are labels only, not input features.
# ----------------------------
long_rows = read_csv(LONG)
by_patient_long = defaultdict(list)
for r in long_rows:
    by_patient_long[str(r["patient_id"])].append(r)

patient_labels = {}
for pid, rows in by_patient_long.items():
    topo = Counter(str(r["topology_class"]).upper() for r in rows)

    has_dis = topo["DISAPPEARING"] > 0
    has_active_or_new = (topo["UNCHANGED"] + topo["MERGING"] + topo["NEWLYAPPEARING"]) > 0
    mixed_response = int(has_dis and has_active_or_new)

    matched = [r for r in rows if str(r["topology_class"]).upper() in {"UNCHANGED", "DISAPPEARING"}]
    bl = sum(safe_float(r.get("volume_bl_state"), 0.0) for r in matched)
    fu = sum(safe_float(r.get("volume_fu_state"), 0.0) for r in matched)
    rel_change = (fu - bl) / bl if bl > 0 else np.nan
    incident_or_progression = int((topo["NEWLYAPPEARING"] > 0) or (np.isfinite(rel_change) and rel_change >= 0.20))

    if ENDPOINT == "mixed_response":
        patient_labels[pid] = mixed_response
    elif ENDPOINT == "incident_or_progression":
        patient_labels[pid] = incident_or_progression
    else:
        raise ValueError(f"Unknown endpoint: {ENDPOINT}")

# ----------------------------
# Baseline-only lesion features.
# Absolutely exclude follow-up, topology, response, delta/change fields.
# ----------------------------
feature_rows_all = read_csv(FEATURES)
feature_rows = []
for r in feature_rows_all:
    pid = str(r.get("patient_id", ""))
    if pid not in patient_labels:
        continue
    if "feature_status" in r and str(r["feature_status"]).lower() != "ok":
        continue
    if str(r.get("topology_class", "")).upper() == "NEWLYAPPEARING":
        continue
    feature_rows.append(r)

banned_tokens = [
    "fu", "follow", "topology", "response", "delta", "change",
    "merged", "linking", "fold", "label", "y_", "prob",
    "patient", "lesion_id", "feature_status", "use_for_challenge",
    "img_id_fu", "cog_fu", "cog_propagated", "cog_backpropagated",
]

candidate_cols = list(feature_rows[0].keys())
numeric_cols = []

sample = feature_rows[: min(500, len(feature_rows))]
for col in candidate_cols:
    low = col.lower()
    if any(tok in low for tok in banned_tokens):
        continue
    vals = [safe_float(r.get(col), np.nan) for r in sample]
    finite_frac = np.isfinite(vals).mean()
    if finite_frac >= 0.70:
        numeric_cols.append(col)

bool_cols = [c for c in ["target_lesion"] if c in candidate_cols]
organs = sorted(set(str(r.get("lesion_type", "Unknown")) for r in feature_rows))
organ_to_idx = {o: i for i, o in enumerate(organs)}

by_patient_features = defaultdict(list)
for r in feature_rows:
    by_patient_features[str(r["patient_id"])].append(r)

patient_ids = sorted([p for p in by_patient_features.keys() if p in patient_labels and len(by_patient_features[p]) > 0])

def raw_features(r):
    vals = [safe_float(r.get(c), np.nan) for c in numeric_cols]
    vals += [1.0 if safe_bool(r.get(c, False)) else 0.0 for c in bool_cols]
    organ = str(r.get("lesion_type", "Unknown"))
    one = [0.0] * len(organs)
    one[organ_to_idx.get(organ, 0)] = 1.0
    vals += one
    return np.asarray(vals, dtype=np.float32)

def fit_prep(train_pids):
    mats = []
    for pid in train_pids:
        for r in by_patient_features[pid]:
            mats.append(raw_features(r))
    mat = np.stack(mats, axis=0)
    med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(mat), mat, med[None, :])
    mean = imp.mean(axis=0)
    std = imp.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return med.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)

def transform_patient(pid, prep):
    med, mean, std = prep
    feats = []
    for r in by_patient_features[pid]:
        x = raw_features(r)
        x = np.where(np.isfinite(x), x, med)
        x = (x - mean) / std
        feats.append(x.astype(np.float32))
    return np.stack(feats, axis=0)

class DeepSets(nn.Module):
    def __init__(self, in_dim, hidden=96, dropout=0.25):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        h = self.enc(x)
        bag = h.mean(dim=1)
        logit = self.head(bag).squeeze(-1)
        attn = torch.ones(x.shape[0], x.shape[1], device=x.device) / x.shape[1]
        return logit, attn

class SetTransformer(nn.Module):
    def __init__(self, in_dim, hidden=96, heads=4, dropout=0.25):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.mha = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.pool_q = nn.Parameter(torch.randn(1, 1, hidden))
        self.pool = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        h = self.enc(x)
        a, _ = self.mha(h, h, h, need_weights=False)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ff(h))

        q = self.pool_q.repeat(x.shape[0], 1, 1)
        pooled, weights = self.pool(q, h, h, need_weights=True, average_attn_weights=True)
        # weights: [batch, 1, n_lesions]
        logit = self.head(pooled.squeeze(1)).squeeze(-1)
        return logit, weights.squeeze(1)

def make_model(in_dim):
    if MODEL_TYPE == "deepsets":
        return DeepSets(in_dim, HIDDEN_DIM, DROPOUT)
    if MODEL_TYPE == "set_transformer":
        return SetTransformer(in_dim, HIDDEN_DIM, NUM_HEADS, DROPOUT)
    raise ValueError(MODEL_TYPE)

def evaluate(model, pids, prep, device, thr=0.5):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for pid in pids:
            x = transform_patient(pid, prep)
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            logit, _ = model(xt)
            prob = torch.sigmoid(logit).item()
            ys.append(patient_labels[pid])
            ps.append(prob)
    return metrics(ys, ps, thr), ys, ps

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
label_counts = Counter(patient_labels[p] for p in patient_ids)

print("=" * 100, flush=True)
print("Baseline-only Whole-Body Lesion Set Modeling", flush=True)
print(f"MODEL_TYPE: {MODEL_TYPE}", flush=True)
print(f"ENDPOINT: {ENDPOINT}", flush=True)
print(f"Patients: {len(patient_ids)}", flush=True)
print(f"Label counts: {dict(label_counts)}", flush=True)
print(f"Numeric columns used: {len(numeric_cols)}", flush=True)
print(numeric_cols, flush=True)
print(f"Bool columns: {bool_cols}", flush=True)
print(f"Organs: {organs}", flush=True)
print(f"Device: {device}", flush=True)
print("=" * 100, flush=True)

folds = stratified_folds(patient_ids, patient_labels, 5)

fold_rows = []
oof_rows = []
attn_rows = []

for fold_idx in range(5):
    test_pids = sorted(folds[fold_idx])
    trainval = sorted([pid for i, f in enumerate(folds) if i != fold_idx for pid in f])
    train_pids, val_pids = inner_split(trainval, patient_labels, 0.20, fold_idx)

    prep = fit_prep(train_pids)
    in_dim = transform_patient(train_pids[0], prep).shape[1]

    y_train = np.asarray([patient_labels[p] for p in train_pids])
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32).to(device)

    model = make_model(in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc = -1
    best_state = None
    best_epoch = -1
    bad = 0
    best_val_y, best_val_p = None, None

    print("-" * 100, flush=True)
    print(f"Fold {fold_idx}: train={len(train_pids)} val={len(val_pids)} test={len(test_pids)}", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(train_pids)
        losses = []

        for pid in train_pids:
            x = transform_patient(pid, prep)
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            yt = torch.tensor([float(patient_labels[pid])], dtype=torch.float32).to(device)

            opt.zero_grad(set_to_none=True)
            logit, _ = model(xt)
            loss = loss_fn(logit.view(1), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_m, val_y, val_p = evaluate(model, val_pids, prep, device)
        val_auc = val_m["auroc"]

        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            best_val_y = list(val_y)
            best_val_p = list(val_p)
            bad = 0
        else:
            bad += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"fold={fold_idx} epoch={epoch:03d} loss={np.mean(losses):.4f} "
                f"val_auc={val_auc:.4f} best={best_auc:.4f}@{best_epoch} bad={bad}",
                flush=True,
            )

        if bad >= PATIENCE:
            print(f"Early stopping fold {fold_idx} at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    model.to(device)

    thr = choose_threshold(best_val_y, best_val_p)

    train_m, _, _ = evaluate(model, train_pids, prep, device)
    val_m, _, _ = evaluate(model, val_pids, prep, device)
    test_m, test_y, test_p = evaluate(model, test_pids, prep, device)
    test_m_thr, _, _ = evaluate(model, test_pids, prep, device, thr)

    fold_rows.append({
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "train_n": len(train_pids),
        "val_n": len(val_pids),
        "test_n": len(test_pids),
        "train_auroc": train_m["auroc"],
        "val_auroc": val_m["auroc"],
        "test_auroc": test_m["auroc"],
        "test_auprc": test_m["auprc"],
        "test_bacc_0_5": test_m["balanced_accuracy"],
        "val_selected_threshold": thr,
        "test_bacc_val_threshold": test_m_thr["balanced_accuracy"],
    })

    print(
        f"Fold {fold_idx} final: train_auc={train_m['auroc']:.4f} "
        f"val_auc={val_m['auroc']:.4f} test_auc={test_m['auroc']:.4f}",
        flush=True,
    )

    model.eval()
    with torch.no_grad():
        for pid, y, p in zip(test_pids, test_y, test_p):
            oof_rows.append({
                "fold": fold_idx,
                "patient_id": pid,
                "y_true": int(y),
                "y_prob": float(p),
                "val_selected_threshold": thr,
                "n_baseline_lesions": len(by_patient_features[pid]),
            })

            x = transform_patient(pid, prep)
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            logit, aw = model(xt)
            aw_np = aw.squeeze(0).detach().cpu().numpy()

            for r, w in zip(by_patient_features[pid], aw_np):
                attn_rows.append({
                    "fold": fold_idx,
                    "patient_id": pid,
                    "lesion_id": r.get("lesion_id", ""),
                    "lesion_type": r.get("lesion_type", ""),
                    "volume_bl": r.get("volume_bl", ""),
                    "attention_weight": float(w),
                    "patient_y_true": int(y),
                    "patient_y_prob": float(p),
                })

overall = metrics([r["y_true"] for r in oof_rows], [r["y_prob"] for r in oof_rows])

def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

fold_csv = OUT / f"24_{MODEL_TYPE}_{ENDPOINT}_fold_metrics.csv"
oof_csv = OUT / f"24_{MODEL_TYPE}_{ENDPOINT}_patient_oof_predictions.csv"
attn_csv = OUT / f"24_{MODEL_TYPE}_{ENDPOINT}_baseline_lesion_attention.csv"
summary_txt = OUT / f"24_{MODEL_TYPE}_{ENDPOINT}_summary.txt"

write_csv(fold_csv, fold_rows)
write_csv(oof_csv, oof_rows)
write_csv(attn_csv, attn_rows)

summary = []
summary.append("=" * 100)
summary.append("Baseline-only Whole-Body Lesion Set Modeling")
summary.append("=" * 100)
summary.append(f"MODEL_TYPE: {MODEL_TYPE}")
summary.append(f"ENDPOINT: {ENDPOINT}")
summary.append(f"Patients: {len(patient_ids)}")
summary.append(f"Label counts: {dict(label_counts)}")
summary.append(f"Input: baseline-only lesion features. No follow-up volume, no topology class, no response phenotype.")
summary.append("")
summary.append("OOF metrics at threshold 0.5:")
for k, v in overall.items():
    summary.append(f"{k}: {v}")
summary.append("")
summary.append("Fold metrics:")
for r in fold_rows:
    summary.append(str(r))
summary.append("")
summary.append(f"Saved: {fold_csv}")
summary.append(f"Saved: {oof_csv}")
summary.append(f"Saved: {attn_csv}")
summary.append("=" * 100)

summary_txt.write_text("\n".join(summary), encoding="utf-8")
print("\n".join(summary), flush=True)
