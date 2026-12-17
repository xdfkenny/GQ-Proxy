"""Native accelerators: the small C routines in native/, compiled by tools/build_native.py into
_native/gqmseed.dll on this PC, and into gqmseed.so by the Dockerfile on the server; loaded
with ctypes.

They are optional. Every routine has a numpy twin with exactly the same results, used
automatically when the library is not there, and tests/test_mseed.py verifies both paths.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_DIR = Path(__file__).parent / "_native"
_MAX_SAMPLES = 65536                      # a miniSEED record cannot hold more
_state = None                             # None = not tried yet, False = unavailable, else (library, buffer, view)


def _load():
    # Only the Windows file was looked for until 2026-12-10: the Docker image compiles gqmseed.so
    # and then decoded every record with numpy, 22 times slower, on the event loop.
    dll = _DIR / ("gqmseed.dll" if os.name == "nt" else "gqmseed.so")
    if os.environ.get("GQPROXY_NO_NATIVE") or not dll.exists():
        return False
    try:
        lib = ctypes.CDLL(str(dll))
        lib.gq_decode_steim.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_int32)]
        lib.gq_decode_steim.restype = ctypes.c_int
        if lib.gq_decode_steim(b"\0" * 64, 64, 0, 2, 0, (ctypes.c_int32 * 1)()) != 0:
            return False                  # the library answers something unexpected
    except (OSError, AttributeError, ValueError):
        return False
    buffer = (ctypes.c_int32 * _MAX_SAMPLES)()
    return lib, buffer, np.frombuffer(buffer, dtype=np.int32)


def _get():
    global _state
    if _state is None:
        _state = _load()
    return _state


def available() -> bool:
    """True when the compiled routines are in use."""
    return _get() is not False


def decode_steim(data: bytes, nsamp: int, steim: int, swap: bool = False) -> np.ndarray | None:
    """Samples of one Steim record body (int32), or None where the client's library would reject it.

    The scratch buffer is shared, so this must not be called from several threads at once.
    """
    state = _get()
    if state is False or not 0 < nsamp <= _MAX_SAMPLES or len(data) == 0 or len(data) % 64:
        return None
    lib, buffer, view = state
    if not lib.gq_decode_steim(data, len(data), nsamp, steim, 1 if swap else 0, buffer):
        return None
    return view[:nsamp].copy()
