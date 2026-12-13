#!/usr/bin/env python3
"""SYNTHETIC placeholder visuals — NOT real data.

Only used because loading the real WM-811K pickle was stopped by a
security check (pickle deserialisation executes arbitrary code and needs
explicit user approval). These patterns are drawn from geometric rules to
show the dashboard layout. They must never be presented as real wafer
maps; the output file and the figure title both say SYNTHETIC.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CMAP = ListedColormap(["#111418", "#3ddc84", "#ff5252"])
LABELS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
          "Near-full", "Random", "Scratch", "none"]


def synth(label: str, rng) -> np.ndarray:
    n = 32
    y, x = np.mgrid[0:n, 0:n]
    r = np.sqrt((y - 15.5) ** 2 + (x - 15.5) ** 2)
    wm = (r <= 15).astype(np.uint8)
    fail = np.zeros_like(wm, dtype=bool)
    if label == "Center":
        fail = r <= 5
    elif label == "Donut":
        fail = (r >= 6) & (r <= 9)
    elif label == "Edge-Ring":
        fail = r >= 13
    elif label == "Edge-Loc":
        fail = (r >= 11) & (x < 10)
    elif label == "Loc":
        fail = (np.sqrt((y - 10) ** 2 + (x - 20) ** 2) <= 4)
    elif label == "Near-full":
        fail = (r <= 15) & (rng.random((n, n)) < 0.8)
    elif label == "Random":
        fail = (r <= 15) & (rng.random((n, n)) < 0.08)
    elif label == "Scratch":
        fail = np.abs(y - x - 3) <= 1
    wm[fail & (wm > 0)] = 2
    return wm


def main() -> int:
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(len(LABELS), 4, figsize=(9, 18))
    for row, lab in enumerate(LABELS):
        for col in range(4):
            ax = axes[row, col]
            ax.imshow(synth(lab, rng), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(lab, fontsize=9)
    fig.suptitle("SYNTHETIC placeholder - NOT real data", fontsize=13, color="red")
    fig.tight_layout()
    out = ROOT / "results" / "sample_grid_SYNTHETIC.png"
    fig.savefig(out, dpi=110)
    print(f"saved {out} (SYNTHETIC, not real data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
