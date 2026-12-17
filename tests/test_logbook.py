"""The log file that outlives the container: lines as given, a date line when the day changes
and at the top of every piece, pieces that rotate and are trimmed, and a path that cannot be
written never stops the proxy.

    python tests/test_logbook.py
"""
from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import time   # noqa: E402

from gqproxy.logbook import LogBook   # noqa: E402

fails: list[str] = []
real_strftime = time.strftime
today = {"day": "2026-12-10"}
time.strftime = lambda fmt, *a: today["day"] if fmt == "%Y-%m-%d" else real_strftime(fmt, *a)   # type: ignore[assignment]


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def age(name: str) -> int:
    """engine.log.3 is older than engine.log.1, which is older than engine.log."""
    tail = name.rsplit(".", 1)[1]
    return -int(tail) if tail.isdigit() else 0


def pieces(path: Path) -> list[tuple[str, str]]:
    """(name, text) of the pieces of the log, the oldest first."""
    found = [(p.name, p.read_text(encoding="utf-8")) for p in path.parent.iterdir()]
    return sorted(found, key=lambda item: age(item[0]))


HEAD_10 = "=== 2026-12-10 (times as the proxy prints them) ===\n"
HEAD_11 = "=== 2026-12-11 (times as the proxy prints them) ===\n"

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "logs" / "engine.log"
    book = LogBook(path, max_bytes=1500, keep=5)
    book("[23:50:00] first line")
    check("a line is on the disk the moment it is written, the file still open",
          path.read_text(encoding="utf-8") == HEAD_10 + "[23:50:00] first line\n")
    book("[23:50:01] a line of many lines\nand another\n")
    today["day"] = "2026-12-11"
    book("[00:00:01] past midnight")
    check("and the next ones too",
          path.read_text(encoding="utf-8").endswith("\n\n" + HEAD_11 + "[00:00:01] past midnight\n"))
    lines = [f"[00:00:{k:02d}] line {k} of the night, long enough to fill a piece or two" for k in range(40)]
    for line in lines:
        book(line)
    book.close()
    found = pieces(path)
    check("the night took more than one piece", 2 <= len(found) <= 3, str([n for n, _ in found]))
    check("every piece opens with its date, and the first one with the first day",
          found[0][1].startswith(HEAD_10) and all(text.startswith(HEAD_11) for _, text in found[1:]))
    check("the change of day is marked where it happened",
          f"and another\n\n{HEAD_11}[00:00:01] past midnight\n" in found[0][1], repr(found[0][1][:200]))
    whole = "".join(text for _, text in found)
    wanted = ["[23:50:00] first line\n", "[23:50:01] a line of many lines\nand another\n",
              "[00:00:01] past midnight\n"] + [line + "\n" for line in lines]
    body = "".join(line for line in whole.splitlines(keepends=True) if not line.startswith("=== ") and line != "\n")
    check("the lines are all there, as given, in order", body == "".join(wanted),
          f"{len(body)} against {len(''.join(wanted))} characters")
    check("no piece is longer than it was allowed to get", all(len(text.encode("utf-8")) <= 1500 + 120 for _, text in found),
          str([len(text.encode("utf-8")) for _, text in found]))

    trimmed = LogBook(path, max_bytes=300, keep=3)
    today["day"] = "2026-12-12"
    for k in range(60):
        trimmed(f"[01:00:{k:02d}] another line {k}, short")
    trimmed.close()
    found = pieces(path)
    check("no more pieces than asked for", [name for name, _ in found] == ["engine.log.3", "engine.log.2", "engine.log.1", "engine.log"],
          str([name for name, _ in found]))
    check("what is gone is gone, and every piece left opens with its date",
          "first line" not in "".join(text for _, text in found)
          and all(text.startswith("=== 2026-12-12 (times as the proxy prints them) ===\n") for _, text in found))

    blocked = Path(folder) / "not-a-folder"
    blocked.write_text("a file where a folder should be", encoding="utf-8")
    complaints = io.StringIO()
    dead = LogBook(blocked / "logs" / "engine.log")
    try:
        with redirect_stderr(complaints):
            dead("[00:02:00] nowhere to write")
            dead("[00:02:01] nothing said twice")
            dead.close()
        ok = True
    except OSError as e:
        ok = False
        check("an impossible path raises nothing", False, repr(e))
    check("an impossible path raises nothing", ok)
    check("and is complained about once, on stderr", complaints.getvalue().count("cannot be written") == 1,
          repr(complaints.getvalue()))

time.strftime = real_strftime   # type: ignore[assignment]
print(f"RESULT test_logbook: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
