"""The archive is written from text that is made once per earthquake, and says the same as
before: the file byte for byte, the status with the same archived quakes in the same shape.

    python tests/test_archive_text.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.__main__ import status_json   # noqa: E402
from gqproxy.engine.archive import BRIEF, ArchivedQuake, EarthquakeArchive   # noqa: E402


class Ctx:
    def __init__(self) -> None:
        self.logs: list[str] = []

    def log(self, message: str) -> None:
        self.logs.append(message)


def quake(k: int, source: str = "usgs") -> ArchivedQuake:
    q = ArchivedQuake(uuid=f"uuid-{k:03d}", lat=-89 + 0.071 * k, lon=-179 + 0.137 * k, depth=10.0 + k,
                      magnitude=1.5 + 0.01 * k, origin=1_796_000_000_000 + 3_600_000 * k,
                      quality=None if k % 3 else k % 5, final_update=1_796_000_000_000 + k,
                      region=("Valparaíso, 字京" if k % 4 == 0 else f"region {k}") if k % 7 else "",
                      source=source)
    if k % 2:
        q.events = [[q.lat, q.lon, 1.0 + k, 3.5 + k], [10.5, -66.9, 2.0, 4.25]]
    return q


def as_before(archive: EarthquakeArchive) -> bytes:
    """What save() wrote before the text was kept: the whole archive encoded in one go."""
    return json.dumps({"version": 1, "quakes": [asdict(q) for q in archive.quakes]}).encode("utf-8")


def status_before(archive: EarthquakeArchive) -> list:
    """What /api/status said of the archive before."""
    return [{"uuid": a.uuid, "lat": a.lat, "lon": a.lon, "depth": a.depth, "magnitude": a.magnitude,
             "origin": a.origin, "region": a.region, "source": a.source} for a in archive.quakes]


fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "data" / "archive.json"
    archive = EarthquakeArchive(path, Ctx(), max_quakes=400)
    for k in range(250):
        archive.add(quake(k))
    archive.add(quake(900, "local"))
    text = path.read_bytes()
    check("the file is what it was", text == as_before(archive))
    check("and the status says what it said", json.loads(archive.status_text()) == status_before(archive))

    again = EarthquakeArchive(path, Ctx(), max_quakes=400)
    again.save()
    check("loaded from that file and saved again, byte for byte", path.read_bytes() == text)

    revised = quake(900, "local")
    revised.magnitude = 7.3
    revised.events.append([10.0, -66.0, 9.0, 5.0])
    again.add(revised)
    body = json.loads(path.read_text(encoding="utf-8"))
    entry = next(q for q in body["quakes"] if q["uuid"] == "uuid-900")
    check("a revision under the same uuid reaches the file", entry["magnitude"] == 7.3 and entry["events"] == [[10.0, -66.0, 9.0, 5.0]],
          str(entry))
    check("and the status", any(q["uuid"] == "uuid-900" and q["magnitude"] == 7.3
                               for q in json.loads(again.status_text())))
    check("the file is still what it was", path.read_bytes() == as_before(again))

    dropped = again.prune(lambda q: q.source != "usgs" or int(q.uuid[-3:]) >= 100)
    check("prune drops the old catalogue entries", dropped == 100, f"dropped {dropped}")
    again.add(quake(2000, "rshake"))
    check("after a prune and an add: the file", path.read_bytes() == as_before(again))
    check("after a prune and an add: the status", json.loads(again.status_text()) == status_before(again))
    for k in range(300, 600):
        again.add(quake(k, "upstream"))
    check("over the limit, the oldest go", len(again.quakes) == 400, f"{len(again.quakes)}")
    check("with a full archive: the file", path.read_bytes() == as_before(again))
    check("with a full archive: the status", json.loads(again.status_text()) == status_before(again))

    stale = len(again._full), len(again._brief)
    check("nothing lingers in the texts that is not archived", stale == (400, 400), f"{stale}")

    whole = status_json({"time_ms": 1, "earthquakes": []}, again.status_text())
    answer = json.loads(whole.decode("utf-8"))
    check("the status answer carries the archive as it did", answer["archived"] == status_before(again)
          and answer["time_ms"] == 1 and answer["earthquakes"] == [])
    check("and the key is there once", whole.decode("utf-8").count('"archived"') == 1)
    tiny = json.loads(status_json({"a": 1}, "[]").decode("utf-8"))
    check("also with an empty archive", tiny == {"a": 1, "archived": []})
    check("every brief field is a field of the quake", set(BRIEF) <= set(ArchivedQuake.__dataclass_fields__))

    nothing = EarthquakeArchive(None, Ctx())
    nothing.add(quake(1))
    check("an archive without a file saves nothing and breaks nothing", not nothing.dirty)

print(f"RESULT test_archive_text: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
