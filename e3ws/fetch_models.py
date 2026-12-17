"""Download the six E3WS model files the fast path uses (the 3-second set + PICK).

The upstream repository keeps 58 windows for each of MAG/DIS/DEP and 100 BAZ models
(about 10 GB). The first estimate needs only the 3 s window; the longer ones refine the
magnitude later and are deliberately not downloaded here.

    python fetch_models.py [--dir models]
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/PabloELara/E3WS/main/models"
FILES = [
    ("MAG/MAG_Whole_StackingXGB_7tp3f45_v16.0.joblib", 28_527_936),
    ("DIS/DIS_Whole_StackingXGB_7tp3f45_v16.0.joblib", 28_352_877),
    ("DEP/DEP_Whole_StackingXGB_7tp3f45_v16.0.joblib", 28_284_406),
    ("BAZ/welloriented_BAZ_Cos_STEAD_StackingXGB_7tp3f45_v16.0.joblib", 28_251_343),
    ("BAZ/welloriented_BAZ_Sin_STEAD_StackingXGB_7tp3f45_v16.0.joblib", 28_257_482),
    ("PICK/PICK_CLF_XGBdep4n6000bytree0.46level1.0node1.0_P0.5_NPS_eachpoint_spike_v16.joblib", 7_944_807),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch the E3WS 3-second models")
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent / "models"))
    args = parser.parse_args()
    root = Path(args.dir)
    for relative, size in FILES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == size:
            print(f"have  {relative} ({size / 1e6:.1f} MB)")
            continue
        url = f"{BASE}/{relative}"
        print(f"fetch {relative} ({size / 1e6:.1f} MB)")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as exc:  # noqa: BLE001
            print(f"failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        got = target.stat().st_size
        if got != size:
            print(f"size mismatch for {relative}: {got} != {size}", file=sys.stderr)
            return 1
    print("models ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
