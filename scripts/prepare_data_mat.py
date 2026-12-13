#!/usr/bin/env python3
"""Prepare WM-811K from the MATLAB (.mat, HDF5 v7.3) copy — no pickle.

Why this file exists: WM811K.pkl can only be loaded with pickle.load, which
can execute arbitrary code, so loading it needs the user's explicit approval.
The same MIR-WM811K.zip also contains MIR-WM811K/MATLAB/WM811K.mat
(3,596,549,129 bytes uncompressed), a MATLAB v7.3 file = plain HDF5.
h5py only parses data, it never executes anything stored in the file, so
this route is clean by construction. Layout verified 2026-12-11: top-level
`data` is a group of six columnar (1, 811457) object-reference datasets
(waferMap / dieSize / lotName / waferIndex / trainTestLabel / failureType);
waferMap rows are uint8 2-D arrays (values 0/1/2, varying shapes), the text
fields are uint16 char columns with plain labels like "Center"/"none".

Output is identical in format to scripts/prepare_data.py so the rest of
Phase 1 (train_baseline.py / evaluate.py / make_visuals.py / lot_alerts.py)
works unchanged: data/prepared.npz with X (59-dim features), maps (32x32),
y (labels), lot (lotName), label_names.

Usage:
  # 1. inspect only — prints the .mat layout, writes nothing but the extract
  .venv/bin/python scripts/prepare_data_mat.py --inspect-only
  # 2. full conversion (extracts the 3.6 GB .mat once, streams row by row)
  .venv/bin/python scripts/prepare_data_mat.py [--cap 2500]

Requires: h5py (pinned 3.12.1 in the venv, numpy==1.26.4 kept).
Disk: ~3.6 GB for the extracted .mat + ~2 GB already used by the .pkl.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferlens.data import LABELS  # noqa: E402
from waferlens.features import extract_features  # noqa: E402

MAT_IN_ZIP = "MIR-WM811K/MATLAB/WM811K.mat"
FIELDS = ("waferMap", "dieSize", "lotName", "waferIndex",
          "trainTestLabel", "failureType")


def extract_mat(data_dir: Path) -> Path:
    mat = data_dir / "extracted" / "MIR-WM811K" / "MATLAB" / "WM811K.mat"
    if mat.exists():
        return mat
    zip_path = data_dir / "MIR-WM811K.zip"
    with zipfile.ZipFile(zip_path) as zf:
        print(f"extracting {MAT_IN_ZIP} (3.6 GB, one-off) ...", flush=True)
        zf.extract(MAT_IN_ZIP, data_dir / "extracted")
    return mat


def _decode_matlab_char(arr) -> str:
    """MATLAB char arrays come back as uint16 code units (often column)."""
    a = np.asarray(arr).ravel()
    if a.dtype == np.uint16 or a.dtype == np.uint8:
        return "".join(chr(int(c)) for c in a if int(c) != 0)
    return str(a[0]) if len(a) else ""


def _deref(f: h5py.File, ref):
    obj = f[ref]
    if isinstance(obj, h5py.Dataset):
        return obj[()]
    return obj  # group


def _read_field(f: h5py.File, col: h5py.Dataset, i: int):
    """Read row i of one columnar field dataset (object refs)."""
    return _deref(f, col[0, i])


def inspect(mat_path: Path) -> None:
    with h5py.File(mat_path, "r") as f:
        print("top-level keys:", list(f.keys()))
        data = f["data"]
        print("data:", type(data).__name__, "fields:", list(data.keys()))
        for name in FIELDS:
            col = data[name]
            val = _read_field(f, col, 0)
            arr = np.asarray(val)
            print(f"  {name}: column shape={col.shape} dtype={col.dtype} "
                  f"row0 shape={arr.shape} dtype={arr.dtype} "
                  f"sample={str(arr.ravel()[:4])[:80]}")


def render32(wafer_map: np.ndarray) -> np.ndarray:
    img = Image.fromarray((np.asarray(wafer_map) * 80).astype(np.uint8))
    img = img.resize((32, 32), Image.NEAREST)
    return (np.asarray(img) // 80).astype(np.uint8)


def parse_failure_type(value) -> str | None:
    text = _decode_matlab_char(value).strip() if value is not None else ""
    # MATLAB stores e.g. "['Center']" or "[]" — same convention as the .pkl
    text = text.strip("[]").strip("'\" ")
    return text or None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--cap", type=int, default=2500,
                    help="max wafers per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    t0 = time.time()
    mat_path = extract_mat(data_dir)
    print(f"mat file: {mat_path} ({mat_path.stat().st_size:,} bytes)",
          flush=True)
    if args.inspect_only:
        inspect(mat_path)
        print(f"inspect done in {time.time() - t0:.0f}s (no data converted)")
        return 0

    rng = np.random.default_rng(args.seed)
    # Pass 1: collect (index, label, lot) for labeled rows only, streaming.
    kept: dict[str, list[tuple[int, str]]] = {lab: [] for lab in LABELS}
    with h5py.File(mat_path, "r") as f:
        data = f["data"]
        n = data["waferMap"].shape[1]
        ft_col, lot_col = data["failureType"], data["lotName"]
        print(f"scanning {n} rows for labels ...", flush=True)
        for i in range(n):
            label = parse_failure_type(_read_field(f, ft_col, i))
            if label in LABELS:
                lot = _decode_matlab_char(_read_field(f, lot_col, i))
                kept[label].append((i, lot))
            if (i + 1) % 100_000 == 0:
                print(f"  scanned {i + 1}/{n} ({time.time() - t0:.0f}s)",
                      flush=True)
    for lab in LABELS:
        print(f"  labeled {lab}: {len(kept[lab])}")
    # Same sampling rule as prepare_data.py: keep all rare classes,
    # cap the huge ones, seeded identically.
    chosen: list[tuple[int, str, str]] = []
    for lab in LABELS:
        rows = kept[lab]
        if len(rows) > args.cap:
            idx = rng.choice(len(rows), size=args.cap, replace=False)
            rows = [rows[j] for j in sorted(idx)]
        chosen.extend((i, lab, lot) for i, lot in rows)
        print(f"  keep {lab}: {len(rows)}")
    chosen.sort()
    # Pass 2: features + 32x32 renderings for chosen rows only.
    feats, maps, labels, lots = [], [], [], []
    with h5py.File(mat_path, "r") as f:
        wm_col = f["data"]["waferMap"]
        t1 = time.time()
        for k, (i, lab, lot) in enumerate(chosen):
            wm = np.asarray(_read_field(f, wm_col, i))
            feats.append(extract_features(wm))
            maps.append(render32(wm))
            labels.append(lab)
            lots.append(lot)
            if (k + 1) % 2000 == 0:
                print(f"  processed {k + 1}/{len(chosen)} "
                      f"({time.time() - t1:.0f}s)", flush=True)
    out = data_dir / "prepared.npz"
    np.savez_compressed(
        out,
        X=np.vstack(feats),
        maps=np.stack(maps),
        y=np.asarray(labels),
        lot=np.asarray(lots),
        label_names=np.asarray(LABELS),
    )
    print(f"saved {out}: {len(labels)} wafers, feature dim "
          f"{np.vstack(feats).shape[1]}, total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
