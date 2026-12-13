"""Hand-crafted features for wafer maps.

Phase 1 deliberately uses interpretable geometric features instead of a CNN:
they train in seconds on a small CPU box, and every feature maps to a
physical intuition a yield engineer would recognise (where on the wafer the
failures sit, how clustered / elongated they are, how dense they are).

Feature groups:
- density: overall fail-die ratio
- radial profile: fail ratio in 5 concentric rings (centre -> edge)
- angular profile: fail ratio in 8 angular sectors
- geometry of the fail mask: connected components, largest component share,
  bounding-box fill, elongation (scratch detector), centroid offset
- downsampled map: fail ratio in a coarse 6x6 grid (spatial layout)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

N_RINGS = 5
N_SECTORS = 8
GRID = 6


def _normalised_coords(shape):
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = np.sqrt(((y - cy) / max(h / 2.0, 1)) ** 2 + ((x - cx) / max(w / 2.0, 1)) ** 2)
    theta = np.arctan2(y - cy, x - cx)
    return r, theta


def extract_features(wafer_map: np.ndarray) -> np.ndarray:
    wm = np.asarray(wafer_map)
    die = wm > 0
    fail = wm == 2
    n_die = max(int(die.sum()), 1)
    n_fail = int(fail.sum())
    feats: list[float] = [n_fail / n_die, np.log1p(n_fail), np.log1p(n_die)]

    r, theta = _normalised_coords(wm.shape)
    # radial profile
    for i in range(N_RINGS):
        lo, hi = i / N_RINGS * 1.42, (i + 1) / N_RINGS * 1.42
        ring_die = die & (r >= lo) & (r < hi)
        ring_fail = fail & (r >= lo) & (r < hi)
        feats.append(int(ring_fail.sum()) / max(int(ring_die.sum()), 1))
    # angular profile
    for i in range(N_SECTORS):
        lo, hi = -np.pi + i * 2 * np.pi / N_SECTORS, -np.pi + (i + 1) * 2 * np.pi / N_SECTORS
        sec_die = die & (theta >= lo) & (theta < hi)
        sec_fail = fail & (theta >= lo) & (theta < hi)
        feats.append(int(sec_fail.sum()) / max(int(sec_die.sum()), 1))
    # geometry of fail mask
    if n_fail:
        lab, n_comp = ndimage.label(fail)
        sizes = ndimage.sum_labels(fail, lab, index=np.arange(1, n_comp + 1))
        largest = float(sizes.max()) if len(sizes) else 0.0
        ys, xs = np.nonzero(fail)
        h_span = (ys.max() - ys.min() + 1) / wm.shape[0]
        w_span = (xs.max() - xs.min() + 1) / wm.shape[1]
        bbox_fill = n_fail / max((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1), 1)
        # elongation via second moments of fail coordinates
        yc, xc = ys - ys.mean(), xs - xs.mean()
        cov = np.array([[np.mean(yc * yc), np.mean(yc * xc)],
                        [np.mean(yc * xc), np.mean(xc * xc)]])
        eig = np.linalg.eigvalsh(cov)
        elong = float(np.sqrt(eig.max() / eig.min())) if eig.min() > 1e-9 else 0.0
        centroid_off = float(np.sqrt((ys.mean() / wm.shape[0] - 0.5) ** 2
                                     + (xs.mean() / wm.shape[1] - 0.5) ** 2))
        feats += [float(n_comp), largest / n_fail, float(h_span), float(w_span),
                  float(bbox_fill), elong, centroid_off]
    else:
        feats += [0.0] * 7
    # coarse spatial grid of fail ratios
    grid = np.zeros((GRID, GRID), dtype=np.float64)
    hs = np.linspace(0, wm.shape[0], GRID + 1).astype(int)
    ws = np.linspace(0, wm.shape[1], GRID + 1).astype(int)
    for i in range(GRID):
        for j in range(GRID):
            cell_die = die[hs[i]:hs[i + 1], ws[j]:ws[j + 1]]
            cell_fail = fail[hs[i]:hs[i + 1], ws[j]:ws[j + 1]]
            grid[i, j] = int(cell_fail.sum()) / max(int(cell_die.sum()), 1)
    feats.extend(grid.ravel().tolist())
    return np.asarray(feats, dtype=np.float64)


FEATURE_DIM = 3 + N_RINGS + N_SECTORS + 7 + GRID * GRID
