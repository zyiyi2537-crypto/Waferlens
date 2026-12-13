#!/usr/bin/env python3
"""Phase 1 baseline training.

Model: RandomForest on hand-crafted geometric features.
Split: **lot-disjoint** — GroupShuffleSplit on lotName, so no lot appears in
both train and test. Wafers from the same lot look alike; a random split
would leak and inflate the metrics.

Outputs results/predictions.npz (y_true, y_pred, lot for the test split)
and results/train_log.txt.
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    data = np.load(ROOT / "data" / "prepared.npz", allow_pickle=False)
    X, y, lots = data["X"], data["y"], data["lot"]
    log(f"prepared wafers: {len(y)}  feature dim: {X.shape[1]}  unique lots: {len(set(lots.tolist()))}")
    for lab in data["label_names"]:
        log(f"  class {lab}: {int((y == lab).sum())}")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=lots))
    overlap = set(lots[train_idx]) & set(lots[test_idx])
    log(f"train: {len(train_idx)} wafers / {len(set(lots[train_idx].tolist()))} lots")
    log(f"test:  {len(test_idx)} wafers / {len(set(lots[test_idx].tolist()))} lots")
    log(f"lot overlap train/test: {len(overlap)} (must be 0)")
    assert not overlap

    clf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample",
        n_jobs=2, random_state=42,
    )
    t0 = time.time()
    clf.fit(X[train_idx], y[train_idx])
    log(f"train time: {time.time() - t0:.0f}s")
    pred = clf.predict(X[test_idx])

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    np.savez_compressed(
        results / "predictions.npz",
        y_true=y[test_idx], y_pred=pred, lot=lots[test_idx],
        maps=data["maps"][test_idx], label_names=data["label_names"],
    )
    (results / "train_log.txt").write_text("\n".join(log_lines) + "\n")
    log("saved results/predictions.npz and results/train_log.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
