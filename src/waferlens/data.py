"""Loading and parsing of the WM-811K (LSWMD) dataset.

The MIR Lab distribution (MIR-WM811K.zip) contains ``WM811K.pkl``: a pandas
DataFrame with 811,457 rows and columns
``waferMap, dieSize, lotName, waferIndex, trainTestLabel, failureType``.
Only 172,950 rows carry an expert label in ``failureType``; the rest are
empty. Wafer maps are 2-D numpy arrays with values 0 (no die), 1 (pass die),
2 (fail die) and varying shapes.
"""
from __future__ import annotations

import ast
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
    "Near-full", "Random", "Scratch", "none",
]


def find_pkl(data_dir: Path) -> Path:
    """Locate WM811K.pkl, extracting it from MIR-WM811K.zip if needed."""
    direct = data_dir / "WM811K.pkl"
    if direct.exists():
        return direct
    zip_path = data_dir / "MIR-WM811K.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            names = [n for n in zf.namelist() if n.endswith("WM811K.pkl")]
            if not names:
                raise FileNotFoundError("WM811K.pkl not found inside MIR-WM811K.zip")
            zf.extract(names[0], data_dir / "extracted")
            return data_dir / "extracted" / names[0]
    raise FileNotFoundError(
        "No WM811K.pkl / MIR-WM811K.zip in data dir. Run scripts/download_data.py first."
    )


def load_raw(pkl_path: Path) -> pd.DataFrame:
    with open(pkl_path, "rb") as fh:
        df = pickle.load(fh)
    return df


def parse_failure_type(value) -> str | None:
    """failureType is stored as e.g. "['Center']" or "[]" — return label or None."""
    if value is None:
        return None
    if isinstance(value, (list, np.ndarray)):
        return str(value[0]) if len(value) else None
    text = str(value).strip()
    if not text or text in ("[]", "nan"):
        return None
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return str(parsed[0]) if parsed else None
    except (ValueError, SyntaxError):
        pass
    return text


def labeled_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the expert-labeled rows, with a clean ``label`` column."""
    out = df.copy()
    out["label"] = out["failureType"].map(parse_failure_type)
    out = out[out["label"].isin(LABELS)]
    return out
