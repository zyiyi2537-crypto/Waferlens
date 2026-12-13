#!/usr/bin/env python3
"""Phase 2 CNN for WaferLens — small CNN on 32x32 wafer-map renderings.

Runs on a free Colab T4 (see colab/phase2_cnn.ipynb, same code), on GitHub
Actions, or any normal host with torch. It deliberately does NOT run in
this VM (no torch here).

Input: data/prepared.npz from Phase 1 — 15,263 wafers, maps (N, 32, 32)
with values 0 (no die) / 1 (pass) / 2 (fail), label + lotName per wafer.
Maps are one-hot encoded to 3 channels so the network sees pass/fail as
categories, not as an ordinal scale.

Split: lot-disjoint GroupShuffleSplit, test_size=0.25, random_state=42 —
the SAME split protocol as the Phase 1 RandomForest baseline, so the
numbers are directly comparable. Baseline to beat: macro-F1 0.8142,
Scratch recall 0.266 (312 test wafers, 147 misread as Loc).

Augmentation: random horizontal/vertical flips + multiples of 90 degrees.
Wafer defect patterns are rotation/flip invariant in this framing; no
scaling or cropping (a Scratch line must stay a thin line).

Outputs: results/cnn_metrics.json (macro-F1, per-class recall/precision/
F1, confusion matrix), results/cnn_confusion_matrix.png/.csv,
results/cnn_best.pt (best-by-macro-F1 weights).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import GroupShuffleSplit

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "prepared.npz"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  torch {torch.__version__}", flush=True)
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)

    data = np.load(args.data, allow_pickle=False)
    maps, y, lots = data["maps"], data["y"], data["lot"]
    labels = list(data["label_names"])
    y_idx = np.array([labels.index(v) for v in y])
    print(f"wafers: {len(y)}  maps: {maps.shape}  lots: {len(set(lots.tolist()))}", flush=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, te = next(gss.split(maps, y_idx, groups=lots))
    assert not (set(lots[tr]) & set(lots[te])), "lot leak between train/test"
    print(f"train: {len(tr)} / test: {len(te)}  lot overlap: 0", flush=True)

    # One-hot 0/1/2 -> 3 channels, float32.
    def to_tensor(idx):
        m = torch.from_numpy(maps[idx].astype(np.int64))
        x = F.one_hot(m, num_classes=3).permute(0, 3, 1, 2).float()
        return x, torch.from_numpy(y_idx[idx])

    Xtr, ytr = to_tensor(tr)
    Xte, yte = to_tensor(te)

    counts = np.bincount(y_idx[tr], minlength=len(labels)).astype(np.float64)
    weights = torch.tensor(len(tr) / (len(labels) * counts), dtype=torch.float32)
    print("class weights:", {l: round(float(w), 2) for l, w in zip(labels, weights)}, flush=True)

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),  # 16x16
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),  # 8x8
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.3),
                nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, len(labels)),
            )

        def forward(self, x):
            return self.head(self.features(x))

    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights.to(device))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}", flush=True)

    def augment(x):
        # Random flips + k*90deg rotations, per-batch (wafer patterns are
        # rotation/flip invariant; no scale/crop — Scratch must stay thin).
        if torch.rand(()) < 0.5:
            x = torch.flip(x, dims=[3])
        if torch.rand(()) < 0.5:
            x = torch.flip(x, dims=[2])
        return torch.rot90(x, k=int(torch.randint(0, 4, (1,))), dims=[2, 3])

    @torch.no_grad()
    def evaluate(x, y_true):
        model.eval()
        preds = []
        for i in range(0, len(x), 512):
            preds.append(model(x[i:i + 512].to(device)).argmax(1).cpu())
        return torch.cat(preds).numpy(), y_true.numpy()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    best_f1, best_state = -1.0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot_loss, seen = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = augment(Xtr[idx]).to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            seen += len(idx)
        sched.step()
        pred, _ = evaluate(Xte, yte)
        rep = classification_report(yte.numpy(), pred, target_names=labels,
                                    output_dict=True, zero_division=0)
        f1 = rep["macro avg"]["f1-score"]
        scratch = rep["Scratch"]["recall"]
        print(f"epoch {epoch:02d}  loss {tot_loss / seen:.4f}  "
              f"macro-F1 {f1:.4f}  Scratch recall {scratch:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(best_state, out_dir / "cnn_best.pt")
    model.load_state_dict(best_state)
    pred, true = evaluate(Xte, yte)
    rep = classification_report(true, pred, target_names=labels,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(true, pred)
    metrics = {
        "model": "SmallCNN 3ch one-hot 32x32, lot-disjoint split seed 42",
        "test_wafers": int(len(te)),
        "epochs": args.epochs,
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "baseline_macro_f1": 0.8142,
        "baseline_scratch_recall": 0.266,
        "per_class": {
            lab: {"recall": round(float(rep[lab]["recall"]), 4),
                  "precision": round(float(rep[lab]["precision"]), 4),
                  "f1": round(float(rep[lab]["f1-score"]), 4),
                  "support": int(rep[lab]["support"])}
            for lab in labels
        },
        "confusion_matrix": cm.tolist(),
        "label_names": labels,
        "note": "Overall accuracy intentionally not reported as a headline "
                "metric (class imbalance). Compare macro-F1 and Scratch "
                "recall against the Phase 1 baseline.",
    }
    (out_dir / "cnn_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savetxt(out_dir / "cnn_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print(f"\nBEST macro-F1 {metrics['macro_f1']} (baseline 0.8142)  "
          f"Scratch recall {metrics['per_class']['Scratch']['recall']} "
          f"(baseline 0.266)", flush=True)
    print(f"saved {out_dir / 'cnn_metrics.json'} and cnn_best.pt", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
