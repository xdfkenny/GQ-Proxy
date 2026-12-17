"""Compile the optional native accelerators (native/*.c) into gqproxy/_native/*.dll with MinGW-w64 gcc.

Everything works without them (the numpy implementations are used instead); they only make
decoding and detection cheaper.  Run:  python tools/build_native.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "native"
TARGET = ROOT / "gqproxy" / "_native"


def find_gcc() -> str | None:
    for name in ("gcc", "x86_64-w64-mingw32-gcc", "clang"):
        path = shutil.which(name)
        if path:
            return path
    for candidate in (Path.home() / "scoop" / "apps" / "mingw-winlibs" / "current" / "bin" / "gcc.exe",
                      Path("C:/msys64/mingw64/bin/gcc.exe"), Path("C:/mingw64/bin/gcc.exe")):
        if candidate.exists():
            return str(candidate)
    return None


def main() -> int:
    gcc = find_gcc()
    if gcc is None:
        print("no C compiler found (gcc); the numpy implementations will be used")
        return 1
    TARGET.mkdir(parents=True, exist_ok=True)
    status = 0
    for source in sorted(SOURCE.glob("*.c")):
        dll = TARGET / (source.stem + ".dll")
        command = [gcc, "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-shared", "-static-libgcc",
                   "-o", str(dll), str(source)]
        if sys.platform != "win32":
            command = [gcc, "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-shared", "-fPIC", "-fvisibility=hidden",
                       "-o", str(TARGET / (source.stem + ".so")), str(source)]
        print(" ".join(command))
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            status = 1
            print(result.stderr)
        else:
            print(f"built {dll if sys.platform == 'win32' else TARGET / (source.stem + '.so')}")
            if sys.platform == "win32" and result.stderr.strip():
                print(result.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
