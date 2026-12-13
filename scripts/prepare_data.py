#!/usr/bin/env python3
"""Prepare a feasible labeled subset of WM-811K for Phase 1.

Strategy (driven by this machine's limits and by honesty about imbalance):
- keep ALL labeled wafers of the rare defect classes,
- cap the huge classes (none / Edge-Ring / ...) at --cap per class,
- extract hand-crafted features (src/waferlens/features.py),
- also store a 32x32 nearest-neighbour rendering of each kept wafer map
  for visualisation / dashboard,
- save everything to data/prepared.npz with label + lotName per wafer.

The lotName is preserved so train/test splitting can be lot-disjoint.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferlens.data import LABELS, find_pkl, labeled_frame, load_raw  # noqa: E402
from waferlens.features import extract_features  # noqa: E402


def render32(wafer_map: np.ndarray) -> np.ndarray:
    img = Image.fromarray((np.asarray(wafer_map) * 80).astype(np.uint8))
    img = img.resize((32, 32), Image.NEAREST)
    return (np.asarray(img) // 80).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--cap", type=int, default=2500, help="max wafers per class")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data_dir)

    t0 = time.time()
    pkl = find_pkl(data_dir)
    print(f"loading {pkl} ...", flush=True)
    df = load_raw(pkl)
    print(f"raw rows: {len(df)}  load time {time.time() - t0:.0f}s", flush=True)
    lab = labeled_frame(df)
    print("labeled distribution:")
    print(lab["label"].value_counts().to_string())

    kept_idx: list[int] = []
    for label in LABELS:
        idx = np.flatnonzero(lab["label"].to_numpy() == label)
        if len(idx) > args.cap:
            idx = rng.choice(idx, size=args.cap, replace=False)
        kept_idx.extend(idx.tolist())
        print(f"  keep {label}: {len(idx)}")
    kept_idx.sort()
    sub = lab.iloc[kept_idx]

    feats, maps, labels, lots = [], [], [], []
    t1 = time.time()
    for n, (_, row) in enumerate(sub.iterrows()):
        wm = np.asarray(row["waferMap"])
        feats.append(extract_features(wm))
        maps.append(render32(wm))
        labels.append(row["label"])
        lots.append(str(row["lotName"]))
        if (n + 1) % 2000 == 0:
            print(f"  processed {n + 1}/{len(sub)} ({time.time() - t1:.0f}s)", flush=True)
    out = data_dir / "prepared.npz"
    np.savez_compressed(
        out,
        X=np.vstack(feats),
        maps=np.stack(maps),
        y=np.asarray(labels),
        lot=np.asarray(lots),
        label_names=np.asarray(LABELS),
    )
    print(f"saved {out}: {len(labels)} wafers, feature dim {np.vstack(feats).shape[1]}, "
          f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
