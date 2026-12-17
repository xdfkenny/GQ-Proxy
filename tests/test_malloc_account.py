"""The allocator's own account: what glibc holds for the process, and how much of it is in use.

    python tests/test_malloc_account.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy import __main__ as entry  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


account = entry.malloc_account()
if account is None:
    print("SKIP the allocator's account: no glibc here (this is not Linux)")
    print("RESULT test_malloc_account: PASS (skipped: no glibc)")
    sys.exit(0)

text = account["text"]
print("   what glibc prints (first lines):", " | ".join(text.splitlines()[:8]))
check("the text glibc prints came back, arena by arena", "Arena 0:" in text and "system bytes" in text and "in use bytes" in text, repr(text[:200]))
check("the main heap is the first arena, in whole MB",
      isinstance(account["main_heap_mb"]["system"], int) and isinstance(account["main_heap_mb"]["in_use"], int)
      and account["main_heap_mb"]["system"] >= account["main_heap_mb"]["in_use"] > 0, str(account["main_heap_mb"]))
check("the total covers every arena", account["total_mb"]["in_use"] <= account["total_mb"]["system"]
      and account["total_mb"]["system"] >= account["main_heap_mb"]["system"] and account["arenas"] >= 1,
      str(account))
keep = bytearray(os.urandom(64 * 2 ** 20))               # 64 MB held by this process
later = entry.malloc_account()
check("memory this process holds shows as in use", later["total_mb"]["in_use"] >= account["total_mb"]["in_use"] + 60,
      f"{account['total_mb']} -> {later['total_mb']}")
del keep
freed = entry.malloc_account()
check("and is given back when it is released (big blocks go straight to the system, as in the proxy)",
      freed["total_mb"]["in_use"] <= later["total_mb"]["in_use"] - 60, f"{later['total_mb']} -> {freed['total_mb']}")
check("stderr still works after the call", (sys.stderr.write(""), True))
report = entry.memory_report(False, True)
check("the report carries it under \"allocator\" and stays JSON", "allocator" in report and json.dumps(report["allocator"]["text"])[:1] == '"')
check("without the flag the report is as before", "allocator" not in entry.memory_report(False) and "trim" not in entry.memory_report(False))

print(f"RESULT test_malloc_account: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
