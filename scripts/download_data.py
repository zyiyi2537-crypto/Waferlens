#!/usr/bin/env python3
"""Download WM-811K from the verified MIR Lab route.

Verified 2026-12-11 from this machine:
- http://mirlab.org/dataset/public/MIR-WM811K.zip -> HTTP 200,
  Content-Length 344,542,743 bytes (~329 MiB), contains Python/WM811K.pkl.
- The often-cited http://mirlab.org/dataset/public/LSWMD.pkl -> HTTP 404.
- Kaggle (qingyi/wm811k-wafer-map, LSWMD.pkl 2.1 GB) requires a Kaggle
  account/API token; kept as fallback only.

Usage: python3 scripts/download_data.py [--out data/]
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

URL = "http://mirlab.org/dataset/public/MIR-WM811K.zip"
EXPECTED_BYTES = 344_542_743


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "MIR-WM811K.zip"
    if target.exists() and target.stat().st_size == EXPECTED_BYTES:
        print(f"already downloaded: {target} ({EXPECTED_BYTES} bytes)")
    else:
        subprocess.run(["curl", "-sL", "-o", str(target), URL], check=True)
    size = target.stat().st_size
    print(f"file: {target}  size: {size} bytes (expected {EXPECTED_BYTES})")
    if size != EXPECTED_BYTES:
        print("WARNING: size differs from the verified Content-Length", file=sys.stderr)
        return 1
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"sha256: {digest}")
    (out / "MIR-WM811K.zip.sha256").write_text(f"{digest}  MIR-WM811K.zip\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
