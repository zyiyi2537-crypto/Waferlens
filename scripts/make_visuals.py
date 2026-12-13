#!/usr/bin/env python3
"""Render a per-class sample grid from the REAL prepared wafer maps."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CMAP = ListedColormap(["#111418", "#3ddc84", "#ff5252"])  # bg, pass die, fail die


def main() -> int:
    d = np.load(ROOT / "data" / "prepared.npz", allow_pickle=False)
    maps, y = d["maps"], d["y"]
    labels = [str(x) for x in d["label_names"]]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(labels), 4, figsize=(9, 18))
    for row, lab in enumerate(labels):
        idx = np.flatnonzero(y == lab)
        pick = rng.choice(idx, size=min(4, len(idx)), replace=False)
        for col in range(4):
            ax = axes[row, col]
            if col < len(pick):
                ax.imshow(maps[pick[col]], cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{lab}\n(n={len(idx)})", fontsize=9)
    fig.suptitle("WM-811K real wafer maps — samples per class (WaferLens prepared subset)", fontsize=11)
    fig.tight_layout()
    out = ROOT / "results" / "sample_grid.png"
    fig.savefig(out, dpi=110)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
