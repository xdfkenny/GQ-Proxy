"""Offline checks for the catalogue archived-quake feeds: USGS fdsnws-event and
the RaspberryShake StationView aggregator (no network)."""
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.engine.archive import ArchivedQuake, EarthquakeArchive  # noqa: E402
from gqproxy.gqwire import PacketReader, PacketWriter                # noqa: E402
from gqproxy.usgs import UsgsEvents, USGS_NS, _caps_date, _iso_to_ms  # noqa: E402
import gqproxy.gqwire as wire                                        # noqa: E402
import uuid as _uuid                                                 # noqa: E402


class Ctx:
    def __init__(self):
        self.fired = []
        self.regions = FakeRegions()

    def fire(self, kind, payload):
        self.fired.append((kind, payload))

    def log(self, message):
        pass


class FakeRegions:
    def get_region(self, lat, lon):
        return f"Region@{lat:.1f},{lon:.1f}"

    # get_max_pga needs these; a constant is fine for the test
    def ocean_distance(self, lat, lon, flag, depth):
        return 0.0


def feature(event_id, lat, lon, depth, mag, age_s=3600, mag_type="ml"):
    now = int(time.time() * 1000)
    return {
        "id": event_id,
        "properties": {"mag": mag, "magType": mag_type, "type": "earthquake",
                       "time": now - int(age_s * 1000), "updated": now - 60_000,
                       "place": "somewhere"},
        "geometry": {"coordinates": [lon, lat, depth]},
    }


def rs_event(event_id, lat, lon, depth, mag, otime_iso, updated_iso,
             agency="SGC", region="Northern Colombia"):
    return {"eventID": event_id, "otime": otime_iso, "updated": updated_iso,
            "mag": mag, "magType": "ml", "lat": lat, "lon": lon, "depth": depth,
            "agency": agency, "status": "M", "estatus": "confirmed",
            "emode": "manual", "felt": False, "region": region}


def make_usgs(tmp_path):
    ctx = Ctx()
    ctx.archive = EarthquakeArchive(tmp_path / "archive.json", ctx, max_quakes=600)
    usgs = UsgsEvents(ctx, {"usgs": {"enabled": True, "min_magnitude": 1.5}})
    return ctx, usgs


def ingest(usgs, items):
    """The catalogue walk as the pollers call it: in stretches, giving the loop back between them."""
    return asyncio.run(usgs._ingest(items, lambda q: q))


def main() -> None:
    tmp = Path(__import__("tempfile").mkdtemp(prefix="gqusgs-"))
    ctx, usgs = make_usgs(tmp)

    # 0. date helpers
    dt = datetime(2026, 11, 23, 14, 5, 9, 474000, tzinfo=timezone.utc)
    assert _caps_date(int(dt.timestamp() * 1000)) == "2026,11,23,14,5,9,474", _caps_date(int(dt.timestamp() * 1000))
    assert _iso_to_ms("2026-11-22T13:57:32.99Z") == _iso_to_ms("2026-11-22T13:57:32.99+00:00")
    assert abs(_iso_to_ms("2026-11-22T13:57:32.99Z") - datetime(2026, 11, 22, 13, 57, 32, 990000,
               tzinfo=timezone.utc).timestamp() * 1000) < 2

    # 1. USGS conversion: deterministic uuid, fields, clamps
    f = feature("us7000abcd", 10.5, -66.9, -2.0, 4.2)          # negative depth clamps to 0
    q = usgs._from_usgs(f)
    assert q is not None, "feature must convert"
    assert q.uuid == str(_uuid.uuid5(USGS_NS, "us7000abcd"))
    assert q.depth == 0.0 and q.source == "usgs" and q.quality == 4
    assert q.region.startswith("Region@"), q.region
    assert q.magnitude == 4.2 and q.max_pga >= 0.0
    again = usgs._from_usgs(feature("us7000abcd", 10.5, -66.9, 3.0, 4.2))
    assert again.uuid == q.uuid, "same event id must map to the same uuid"

    # non-earthquake types and sub-threshold magnitudes are dropped
    f2 = feature("us7000blast", 0, 0, 10, 3.0); f2["properties"]["type"] = "quarry blast"
    assert usgs._from_usgs(f2) is None
    assert usgs._from_usgs(feature("us7000tiny", 0, 0, 10, 0.9)) is None
    assert usgs._from_usgs(feature("us7000nomag", 0, 0, 10, None)) is None

    # 2. ingest: adds and fires; a nearby local quake blocks the same event
    ctx.archive.add(ArchivedQuake(uuid="local-1", lat=10.4, lon=-67.0, depth=5.0, magnitude=4.0,
                                  origin=q.origin + 30_000, quality=1, final_update=q.origin,
                                  region="Venezuela", source="local"), save=False)
    fired_before = len(ctx.fired)
    new, updated = ingest(usgs, [usgs._from_usgs(f)])
    assert (new, updated) == (0, 0), f"near-known must block the event, got {new}/{updated}"
    assert len(ctx.fired) == fired_before

    far = usgs._from_usgs(feature("us7000far", -30.0, 170.0, 20.0, 5.1))
    new, updated = ingest(usgs, [far])
    assert new == 1, "distant event must be added"
    stored = ctx.archive.by_uuid[far.uuid]
    assert stored.source == "usgs"

    # 3. revision of a stored event: replaces without re-firing
    far2 = usgs._from_usgs(feature("us7000far", -30.0, 170.0, 20.0, 5.4))
    fired_before = len(ctx.fired)
    new, updated = ingest(usgs, [far2])
    assert (new, updated) == (0, 1)
    assert len(ctx.fired) == fired_before
    assert ctx.archive.by_uuid[far.uuid].magnitude == 5.4

    # 4. the stored entry encodes to a wire packet the client can decode
    stored = ctx.archive.by_uuid[far.uuid]
    blob = PacketWriter().encode(wire.archived_quake_packet(
        uuid_=_uuid.UUID(stored.uuid), lat=stored.lat, lon=stored.lon, depth=stored.depth,
        magnitude=stored.magnitude, origin=stored.origin, quality_id=stored.quality or 4,
        final_update=stored.final_update, region=stored.region, max_pga=stored.max_pga,
        events=[(e[0], e[1], e[2], e[3]) for e in stored.events]))
    reader = PacketReader()
    reader.push(blob)
    name, fields = reader.pop()
    assert name == "ArchivedQuakePacket", name
    data = fields["archivedQuakeData"]
    assert data["uuid"] == _uuid.UUID(stored.uuid)
    assert abs(data["magnitude"] - stored.magnitude) < 1e-6
    assert data["qualityID"] == 4 and data["region"] == stored.region

    # 5. prune: old usgs/upstream entries go, local ones stay
    old_usgs = ArchivedQuake(uuid=str(_uuid.uuid5(USGS_NS, "old")), lat=0, lon=0, depth=5, magnitude=3.0,
                             origin=int(time.time() * 1000) - 50 * 3600_000, quality=4,
                             final_update=0, region="old", source="usgs")
    old_up = ArchivedQuake(uuid="up-old", lat=1, lon=1, depth=5, magnitude=3.0,
                           origin=int(time.time() * 1000) - 50 * 3600_000, quality=4,
                           final_update=0, region="old", source="upstream")
    fresh_up = ArchivedQuake(uuid="up-new", lat=2, lon=2, depth=5, magnitude=3.0,
                             origin=int(time.time() * 1000) - 3600_000, quality=4,
                             final_update=0, region="new", source="upstream")
    for add in (old_usgs, old_up, fresh_up):
        ctx.archive.add(add, save=False)
    pruned = usgs._prune()
    assert pruned == 2, f"expected 2 pruned, got {pruned}"
    left = {q.uuid for q in ctx.archive.quakes}
    assert old_usgs.uuid not in left and "up-old" not in left
    assert "up-new" in left and "local-1" in left, left

    # 6. RaspberryShake StationView conversion: ISO dates, rs: uuid prefix, feed region
    o_iso = "2026-11-22T13:57:32.99Z"
    u_iso = "2026-11-22T14:00:09.424258Z"
    rs1 = usgs._from_rshake(rs_event("rs2026abc", 5.0, -72.5, 120.0, 3.4, o_iso, u_iso))
    assert rs1 is not None and rs1.source == "rshake"
    assert rs1.uuid == str(_uuid.uuid5(USGS_NS, "rs:rs2026abc"))
    assert rs1.origin == _iso_to_ms(o_iso) and rs1.final_update == _iso_to_ms(u_iso)
    assert rs1.region == "Northern Colombia" and rs1.depth == 120.0 and rs1.magnitude == 3.4
    assert usgs._from_rshake(rs_event("rs2026nomag", 5.0, -72.5, 10, None, o_iso, u_iso)) is None
    assert usgs._from_rshake({"eventID": "", "lat": 1, "lon": 1, "mag": 2}) is None
    assert usgs._from_rshake(rs_event("rs2026nodepth", 5.0, -72.5, None, 2.0, o_iso, u_iso)).depth == 0.0

    # 7. the same quake from two agencies inside one RS batch: the second is skipped
    fired_before = len(ctx.fired)
    new, updated = ingest(usgs, [
        usgs._from_rshake(rs_event("rs2026aa1", 5.2, -72.6, 10, 3.9, "2026-11-22T18:00:00Z",
                                   "2026-11-22T18:01:00Z", agency="USGS")),
        usgs._from_rshake(rs_event("rs2026bb2", 5.3, -72.7, 12, 3.7, "2026-11-22T18:00:08Z",
                                   "2026-11-22T18:02:00Z", agency="SGC")),
    ])
    assert new == 1, f"second agency copy must be deduped, got new={new}"
    assert updated == 0 and len(ctx.fired) == fired_before + 1
    stored_agencies = {q.uuid: q for q in ctx.archive.quakes
                       if abs(q.origin - _iso_to_ms("2026-11-22T18:00:00Z")) < 300_000}
    assert len(stored_agencies) == 1, stored_agencies

    # 8. StationView query body: full window first, incremental after the token
    body = usgs._rs_body()
    assert body.startswith("otime>=") and "mag>=1.5" in body, body
    usgs.rs_token = "2026,11,23,13,52,16,474"
    body = usgs._rs_body()
    assert body.startswith("mag>=1.5 and updated>2026,11,23,13,52,16,474"), body

    # 9. upstream archive storage path (nativeserver.store_upstream_archive)
    from gqproxy.nativeserver import NativeServer  # late import: pulls the engine module
    fields = {"archivedQuakeData": {"uuid": _uuid.uuid4(), "lat": 12.0, "lon": -70.0, "depth": 15.0,
                                    "magnitude": 3.7, "origin": int(time.time() * 1000),
                                    "qualityID": 2, "finalUpdateMillis": int(time.time() * 1000),
                                    "region": "Windward Islands", "maxPGA": 0.4},
              "archivedEventDataList": [{"lat": 12.1, "lon": -70.1, "maxRatio": 2.0,
                                         "pWave": int(time.time() * 1000)}]}
    fired_before = len(ctx.fired)
    # call the real method against a tiny stand-in with the needed attributes
    class _NS:
        engine = ctx
        def log(self, m): pass
    _NS.store_upstream_archive = NativeServer.store_upstream_archive
    _NS.store_upstream_archive(_NS(), fields)
    up_stored = ctx.archive.by_uuid[str(fields["archivedQuakeData"]["uuid"])]
    assert up_stored.source == "upstream" and up_stored.region == "Windward Islands"
    assert up_stored.events and up_stored.events[0][0] == 12.1
    assert len(ctx.fired) == fired_before + 1          # fresh uuid -> broadcast fired
    _NS.store_upstream_archive(_NS(), fields)          # repeat: no double broadcast
    assert len(ctx.fired) == fired_before + 1

    # 10. dedupe: one entry per earthquake, local solution wins over catalogues
    now = int(time.time() * 1000)
    def mk(uuid, lat, lon, source, mag=2.5, origin=None):
        return ArchivedQuake(uuid=uuid, lat=lat, lon=lon, depth=8.0, magnitude=mag,
                             origin=origin or now, quality=4, final_update=now,
                             region="x", source=source)
    ctx2, usgs2 = make_usgs(Path(__import__("tempfile").mkdtemp(prefix="gqusgs2-")))
    arch = ctx2.archive
    arch.add(mk("u1", 12.0, -70.0, "usgs", 2.0, origin=now - 90_000), save=False)      # usgs, 90 s before
    arch.add(mk("u2", 12.05, -70.05, "usgs", 2.1, origin=now - 90_000), save=False)    # usgs duplicate pair
    arch.add(mk("s1", 5.0, -72.0, "rshake"), save=False)
    arch.add(mk("up1", 20.0, -100.0, "upstream"), save=False)                          # twin of the local one
    arch.add(mk("l1", 20.01, -100.02, "local", 2.6), save=False)                       # local solution
    arch.add(mk("far", -30.0, 170.0, "usgs"), save=False)                              # unrelated
    dropped = arch.dedupe()
    left = {q.uuid: q for q in arch.quakes}
    assert dropped == 2, f"expected 2 duplicates dropped (usgs pair + upstream twin), got {dropped}"
    assert "l1" in left and "up1" not in left, "the local solution must win"
    assert ("u1" in left) != ("u2" in left), "exactly one of the usgs pair must survive"
    assert "s1" in left and "far" in left

    # 11. the local solution of a stored catalogue quake replaces it on archive
    class FakeCluster:
        last_valid = None
        assigned = {}
    class FakeEq:
        pass
    eq = FakeEq()
    eq.uuid = "local-new"; eq.lat = 12.0; eq.lon = -70.0; eq.depth = 6.0; eq.mag = 2.4
    eq.origin = now - 60_000; eq.last_update = now; eq.region = "Antofagasta, Chile"
    eq.cluster = FakeCluster()
    fired_before = len(ctx2.fired)
    q_local = arch.archive_quake(eq)
    assert q_local.source == "local"
    left = {q.uuid: q for q in arch.quakes}
    assert "u1" not in left and "u2" not in left, "the catalogue entry of the archived quake must be replaced"
    assert "l1" in left and "local-new" in left
    assert len(ctx2.fired) == fired_before + 1

    # 12. upstream archive store skips a quake the archive already represents
    from gqproxy.nativeserver import NativeServer
    dup_fields = {"archivedQuakeData": {"uuid": _uuid.uuid4(), "lat": 20.02, "lon": -100.03,
                                        "depth": 10.0, "magnitude": 2.5,
                                        "origin": now - 30_000, "qualityID": 2,
                                        "finalUpdateMillis": now,
                                        "region": "Michoacan", "maxPGA": 0.5},
                  "archivedEventDataList": []}
    class _NS2:
        engine = ctx2
        def log(self, m): pass
    _NS2.store_upstream_archive = NativeServer.store_upstream_archive
    _NS2.store_upstream_archive(_NS2(), dup_fields)
    left = {q.uuid for q in ctx2.archive.quakes}
    assert str(dup_fields["archivedQuakeData"]["uuid"]) not in left, \
        "upstream twin of a stored entry must be skipped"

    # 13. geo.same_event sanity
    from gqproxy.engine.geo import same_event
    assert same_event(12.0, -70.0, now, 12.05, -70.05, now - 90_000)
    assert not same_event(12.0, -70.0, now, 12.05, -70.05, now - 300_000)
    assert not same_event(12.0, -70.0, now, -30.0, 170.0, now)

    # 14. a big catalogue neither holds the event loop nor takes a quarter of a minute: 300
    #     earthquakes at sea (every lookup of the nearest land was 24 ms on the loop's own time)
    catalogue = [rs_event(f"rs2026x{i:03d}", -14.0 - (i % 7) * 0.01, -150.0 - (i % 11) * 0.01, 10, 2.0 + (i % 30) / 10,
                          f"2026-11-22T{(i // 20) % 24:02d}:{(i * 3) % 60:02d}:00Z", "2026-11-23T00:00:00Z")
                 for i in range(300)]

    async def timed():
        worst = [0.0]

        async def ticker():
            while True:                                  # how late a wake-up can be while the walk goes on
                before = time.monotonic()
                await asyncio.sleep(0.05)
                worst[0] = max(worst[0], time.monotonic() - before - 0.05)

        task = asyncio.ensure_future(ticker())
        started = time.monotonic()
        new, _updated = await usgs._ingest(catalogue, usgs._from_rshake)
        task.cancel()
        return new, time.monotonic() - started, worst[0]

    new, took, worst = asyncio.run(timed())
    assert new == 300, f"300 distinct earthquakes should all be new ({new})"
    assert took < 10.0 and worst < 0.5, f"the walk took {took:.2f} s and kept the loop {worst * 1000:.0f} ms"
    print(f"300 earthquakes at sea: {took:.2f} s, the loop was never kept more than {worst * 1000:.0f} ms")

    print("test_usgs: PASS")


if __name__ == "__main__":
    main()
