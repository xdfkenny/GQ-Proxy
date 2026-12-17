"""Small helpers shared by the proxy's modules."""
from __future__ import annotations

import ctypes
import sys
import time


def now_ms() -> int:
    return int(time.time() * 1000)


def process_memory_mb() -> tuple[float, float]:
    """(resident, committed) memory of this process in MB (0, 0 where it cannot be read).
    On Linux the second figure is what the process occupies counting the swap it uses."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="ascii") as handle:
                fields = dict(line.split(":", 1) for line in handle if ":" in line)
            resident = int(fields["VmRSS"].split()[0]) / 1024
            swapped = int(fields.get("VmSwap", "0 kB").split()[0]) / 1024
            return resident, resident + swapped
        except (OSError, ValueError, KeyError, IndexError):
            return 0.0, 0.0
    if sys.platform != "win32":
        return 0.0, 0.0

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.WorkingSetSize / 2 ** 20, counters.PagefileUsage / 2 ** 20


def format_count(value: float) -> str:
    """1234 -> "1 234", 1234567 -> "1.23 M"."""
    if abs(value) >= 1e9:
        return f"{value / 1e9:.2f} G"
    if abs(value) >= 1e6:
        return f"{value / 1e6:.2f} M"
    return f"{value:,.0f}".replace(",", " ")
