"""The log lines, also kept in a file that outlives the container.

    book = LogBook(path)
    book("[12:01:03] something happened")      written as it is, like the container's log

Docker keeps a container's log with the container: every deploy recreates the container and
the log goes with it. On 2026-12-10 that cost the record of two things worth reading again:
the minutes of the M4.6 near Caracas, and an afternoon of loop stalls whose stacks were gone
before anybody asked what caused them.

The file lives under data/, which is mounted, and is cut into pieces of ``max_bytes``:
``name``, then ``name.1`` ... ``name.keep``. A line with the date is written whenever the day
changes, because the times themselves have no date and a piece lasts for days.

Every line reaches the file as it is written (line-buffered): this log is read during an incident
and after a hard kill, when the last lines are the ones that matter.

A file that cannot be written is complained about once, on stderr, and then left alone: the log
must never be what stops the proxy.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path


class LogBook:
    def __init__(self, path: Path, max_bytes: int = 20 * 2 ** 20, keep: int = 5):
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.keep = keep
        self._lock = threading.Lock()
        self._file = None
        self._day = ""
        self._dead = False

    def __call__(self, line: str) -> None:
        if self._dead:
            return
        with self._lock:
            try:
                if self._file is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._file = self.path.open("a", encoding="utf-8", errors="replace", buffering=1)
                if self._file.tell() >= self.max_bytes:
                    self._rotate()
                day = time.strftime("%Y-%m-%d")
                if day != self._day:
                    head = f"=== {day} (times as the proxy prints them) ===\n"
                    self._file.write(head if self._file.tell() == 0 else "\n" + head)
                    self._day = day
                self._file.write(line.rstrip("\n") + "\n")
            except OSError as e:
                self._give_up(e)

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                except OSError:
                    pass
                self._file = None

    def _rotate(self) -> None:
        """The lock held: the oldest piece goes, the others move down one, a new one starts."""
        self._file.close()
        for index in range(self.keep - 1, 0, -1):
            piece = self.path.with_name(f"{self.path.name}.{index}")
            if piece.exists():
                os.replace(piece, self.path.with_name(f"{self.path.name}.{index + 1}"))
        os.replace(self.path, self.path.with_name(f"{self.path.name}.1"))
        self._file = self.path.open("a", encoding="utf-8", errors="replace", buffering=1)
        self._day = ""

    def _give_up(self, error: OSError) -> None:
        try:
            if self._file is not None:
                self._file.close()
        except OSError:
            pass
        self._file = None
        self._dead = True                        # from now on nothing is tried again
        print(f"the log file {self.path} cannot be written ({error}); the log stays on stdout only",
              file=sys.stderr, flush=True)
