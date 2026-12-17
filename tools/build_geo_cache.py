"""Build data/geo_cache.npz: the country / region polygons GlobalQuake names earthquakes with.

Source: the polygon GeoJSON files shipped in the published GlobalQuake 0.11.0_pre-1 server jar
(MIT licensed). Extract them first:

    unzip -o -q GlobalQuakeServer-0.11.0_pre-1.jar "polygons/*" "polygons_converted/*" -d <dir>
    python tools/build_geo_cache.py <dir>

Usage: python tools/build_geo_cache.py [dir-with-polygons-folders]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.engine.geo import build_geo_cache  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tmp" / "gq011" / "poly"
    dst = ROOT / "data" / "geo_cache.npz"
    t0 = time.time()
    build_geo_cache(src, dst)
    print(f"wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
