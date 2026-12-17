"""Convert the coefficients printed by the client's iirj (tools/gqjava/GQCoefficients.java, run by
tools/gqjava/ref.sh into tmp/ref/coeffs.txt) into gqproxy/engine/coefficients.py.

Usage: python tools/gen_coefficients.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANDS = {"default": (2.0, 5.0), "low": (0.4, 5.0), "ultra_low": (0.01, 5.0)}


def main() -> int:
    source = ROOT / "tmp" / "ref" / "coeffs.txt"
    if not source.exists():
        print(f"missing {source}: run tools/gqjava/ref.sh")
        return 1
    entries = []
    for line in source.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if not words or words[0] != "K":
            continue
        rate, band = float(words[1]), list(BANDS)[int(words[2])]
        sections = [part.split() for part in " ".join(words[3:]).split(";") if part.strip()]
        rows = ",\n            ".join(
            "(" + ", ".join(f"float.fromhex('{value}')" for value in section) + ")" for section in sections)
        entries.append(f'    ({rate!r}, {BANDS[band]!r}): (\n            {rows},\n        ),')
    target = ROOT / "gqproxy" / "engine" / "coefficients.py"
    target.write_text('''"""Exact coefficients of the client's iirj 1.7 for GlobalQuake's three Butterworth band-passes.

They were printed by the library itself (tools/gqjava/GQCoefficients.java, converted by
tools/gen_coefficients.py), so with them the detector is identical to the original server bit for
bit at these sample rates. Each entry maps (sample rate, (low edge, high edge)) to the cascade's
rows (b0, b1, b2, a1, a2), a0 normalised to 1 and the gain folded into the first row. Other
sample rates fall back to the analytic design in filters.py, which agrees to about 1e-16.
"""

COEFFICIENTS = {
''' + "\n".join(entries) + '''
}
''', encoding="utf-8", newline="\n")
    print(f"wrote {target} ({len(entries)} sample rate / band pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
