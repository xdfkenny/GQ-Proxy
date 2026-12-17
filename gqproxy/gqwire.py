"""GlobalQuake 1.1.2 native wire protocol: packet schemas, builders and decoders.

Every packet of the thin client is a small serializable class in
``net.globalquake.api``. A :class:`Spec` holds one class descriptor (field name ->
type) together with the canonical component order, so packets can be built with
keyword arguments and decoded back into plain dicts.

Orientation (who sends what):

    client -> server   HandshakePacket, HeartbeatPacket, StationsRequestPacket,
                       EarthquakesRequestPacket, EarthquakeRequestPacket,
                       ArchivedQuakesRequestPacket, DataRequestPacket
    server -> client   HandshakeSuccessfulPacket, TerminationPacket,
                       StationsInfoPacket, StationsIntensityPacket, ClusterPacket,
                       ClusterRemovePacket, HypocenterDataPacket,
                       EarthquakeCheckPacket, ArchivedQuakePacket, DataRecordPacket
"""
from __future__ import annotations

import uuid

from .jser import (ClassDesc, JArray, JEnum, JFloat, JList, JObj, JUUID, JavaReader, JavaWriter,
                   JObject, enum_desc)

COMPAT_VERSION = 15                 # sent by the 1.1.2 client
EARTHQUAKE_REMOVED = -1             # EarthquakeInfo.REMOVED
P = "net.globalquake.api."
UUID_T = "Ljava/util/UUID;"
LIST_T = "Ljava/util/List;"
STRING_T = "Ljava/lang/String;"
INPUT_TYPE_T = "Lnet/globalquake/utils/InputType;"
BYTES_T = "[B"
D = lambda rel: "L" + (P + rel).replace(".", "/") + ";"  # noqa: E731

INPUT_TYPE = enum_desc("net.globalquake.utils.InputType")
INPUT_TYPES = ("UNKNOWN", "ACCELERATION", "VELOCITY", "DISPLACEMENT")
_SENSORS = {name: JEnum(INPUT_TYPE, name) for name in INPUT_TYPES}


def sensor(name: str) -> JEnum:
    s = _SENSORS.get((name or "UNKNOWN").upper())
    if s is None:
        raise ValueError(f"unknown InputType {name!r}")
    return s


class Spec:
    """A packet class: wire descriptor plus canonical component order."""

    __slots__ = ("rel", "components", "cd", "desc")

    def __init__(self, rel: str, components: list[tuple[str, str]]):
        self.rel = rel
        self.components = components
        self.cd = ClassDesc(P + rel, dict(components))
        self.desc = D(rel)

    def __call__(self, **values) -> JObj:
        missing = [n for n, _t in self.components if n not in values]
        if missing:
            raise TypeError(f"{self.rel}: missing fields {missing}")
        return JObj(self.cd, **values)

    def __repr__(self):
        return f"Spec({self.rel})"


ServerClientConfig = Spec("data.system.ServerClientConfig", [("earthquakeData", "Z"), ("stationData", "Z")])
ClusterData = Spec("data.cluster.ClusterData", [("uuid", UUID_T), ("centroidLat", "D"), ("centroidLon", "D"), ("level", "I")])
HypocenterData = Spec("data.earthquake.HypocenterData", [
    ("uuid", UUID_T), ("revisionID", "I"), ("lat", "F"), ("lon", "F"), ("depth", "F"), ("origin", "J"),
    ("magnitude", "F"), ("lastUpdate", "J"), ("fixedDepth", "Z"), ("region", STRING_T), ("maxPGA", "D")])
EarthquakeInfo = Spec("data.earthquake.EarthquakeInfo", [("uuid", UUID_T), ("revisionID", "I")])
ArchivedQuakeData = Spec("data.earthquake.ArchivedQuakeData", [
    ("uuid", UUID_T), ("lat", "F"), ("lon", "F"), ("depth", "F"), ("magnitude", "F"), ("origin", "J"),
    ("qualityID", "B"), ("finalUpdateMillis", "J"), ("region", STRING_T), ("maxPGA", "D")])
ArchivedEventData = Spec("data.earthquake.ArchivedEventData", [
    ("lat", "F"), ("lon", "F"), ("maxRatio", "F"), ("pWave", "J")])
HypocenterQualityData = Spec("data.earthquake.advanced.HypocenterQualityData", [
    ("errOrigin", "F"), ("errDepth", "F"), ("errNS", "F"), ("errEW", "F"), ("stations", "I"), ("pct", "F")])
DepthConfidenceIntervalData = Spec("data.earthquake.advanced.DepthConfidenceIntervalData", [
    ("minDepth", "F"), ("maxDepth", "F")])
LocationConfidenceIntervalData = Spec("data.earthquake.advanced.LocationConfidenceIntervalData", [
    ("polygonConfidenceIntervalDataList", LIST_T)])
PolygonConfidenceIntervalData = Spec("data.earthquake.advanced.PolygonConfidenceIntervalData", [
    ("n", "I"), ("offset", "F"), ("lengths", LIST_T)])
StationCountData = Spec("data.earthquake.advanced.StationCountData", [
    ("total", "I"), ("selected", "I"), ("used", "I"), ("matching", "I")])
AdvancedHypocenterData = Spec("data.earthquake.advanced.AdvancedHypocenterData", [
    ("qualityData", HypocenterQualityData.desc), ("depthIntervalData", DepthConfidenceIntervalData.desc),
    ("locationConfidenceIntervalData", LocationConfidenceIntervalData.desc),
    ("stationCountData", StationCountData.desc), ("magsData", LIST_T)])
StationInfoData = Spec("data.station.StationInfoData", [
    ("index", "I"), ("lat", "F"), ("lon", "F"), ("alt", "F"), ("network", STRING_T), ("station", STRING_T),
    ("channel", STRING_T), ("location", STRING_T), ("time", "J"), ("maxIntensity", "F"), ("eventMode", "Z"),
    ("sensitivity", "D"), ("sensorType", INPUT_TYPE_T)])
StationIntensityData = Spec("data.station.StationIntensityData", [
    ("index", "I"), ("maxIntensity", "F"), ("delayS", "F"), ("eventMode", "Z")])

HandshakePacket = Spec("packets.system.HandshakePacket", [("compatVersion", "I"), ("clientConfig", ServerClientConfig.desc)])
HandshakeSuccessfulPacket = Spec("packets.system.HandshakeSuccessfulPacket", [("instanceID", UUID_T)])
HeartbeatPacket = Spec("packets.system.HeartbeatPacket", [])
TerminationPacket = Spec("packets.system.TerminationPacket", [("cause", STRING_T)])
EarthquakesRequestPacket = Spec("packets.earthquake.EarthquakesRequestPacket", [])
EarthquakeRequestPacket = Spec("packets.earthquake.EarthquakeRequestPacket", [("uuid", UUID_T)])
EarthquakeCheckPacket = Spec("packets.earthquake.EarthquakeCheckPacket", [("info", EarthquakeInfo.desc)])
ArchivedQuakesRequestPacket = Spec("packets.earthquake.ArchivedQuakesRequestPacket", [])
StationsRequestPacket = Spec("packets.station.StationsRequestPacket", [])
DataRequestPacket = Spec("packets.data.DataRequestPacket", [
    ("dataRequestUuid", UUID_T), ("station", STRING_T), ("cancel", "Z")])

HypocenterDataPacket = Spec("packets.earthquake.HypocenterDataPacket", [
    ("data", HypocenterData.desc), ("advancedHypocenterData", AdvancedHypocenterData.desc),
    ("clusterData", ClusterData.desc)])
ArchivedQuakePacket = Spec("packets.earthquake.ArchivedQuakePacket", [
    ("archivedQuakeData", ArchivedQuakeData.desc), ("archivedEventDataList", LIST_T)])
StationsInfoPacket = Spec("packets.station.StationsInfoPacket", [
    ("stationsIndexing", UUID_T), ("stationInfoDataList", LIST_T)])
StationsIntensityPacket = Spec("packets.station.StationsIntensityPacket", [
    ("stationsIndexing", UUID_T), ("intensities", LIST_T)])
ClusterPacket = Spec("packets.cluster.ClusterPacket", [("clusterData", ClusterData.desc)])
ClusterRemovePacket = Spec("packets.cluster.ClusterRemovePacket", [("uuid", UUID_T)])
DataRecordPacket = Spec("packets.data.DataRecordPacket", [
    ("dataRequestUUID", UUID_T), ("stationIndex", "I"), ("data", BYTES_T)])

ALL_SPECS = [
    ServerClientConfig, ClusterData, HypocenterData, EarthquakeInfo, ArchivedQuakeData, ArchivedEventData,
    HypocenterQualityData, DepthConfidenceIntervalData, LocationConfidenceIntervalData,
    PolygonConfidenceIntervalData, StationCountData, AdvancedHypocenterData, StationInfoData,
    StationIntensityData, HandshakePacket, HandshakeSuccessfulPacket, HeartbeatPacket, TerminationPacket,
    EarthquakesRequestPacket, EarthquakeRequestPacket, EarthquakeCheckPacket, ArchivedQuakesRequestPacket,
    StationsRequestPacket, DataRequestPacket, HypocenterDataPacket, ArchivedQuakePacket, StationsInfoPacket,
    StationsIntensityPacket, ClusterPacket, ClusterRemovePacket, DataRecordPacket,
]
BY_SIMPLE_NAME = {s.rel.rsplit(".", 1)[-1]: s for s in ALL_SPECS}
BY_DESC = {s.desc: s for s in ALL_SPECS}
SERVER_BOUND = {  # packet classes the server may send
    "HandshakeSuccessfulPacket", "TerminationPacket", "StationsInfoPacket", "StationsIntensityPacket",
    "ClusterPacket", "ClusterRemovePacket", "HypocenterDataPacket", "EarthquakeCheckPacket",
    "ArchivedQuakePacket", "DataRecordPacket",
}


def _u(v) -> JUUID:
    return v if isinstance(v, JUUID) else JUUID(v)


# ---------------------------------------------------------------- builders

def handshake_successful(instance_id) -> JObj:
    return HandshakeSuccessfulPacket(instanceID=_u(instance_id))


def termination(cause: str) -> JObj:
    return TerminationPacket(cause=cause)


def station_info(index: int, lat: float, lon: float, alt: float, network: str, station: str, channel: str,
                 location: str, time_ms: int, max_intensity: float, event_mode: bool, sensitivity: float,
                 sensor_type: str = "VELOCITY") -> JObj:
    return StationInfoData(index=index, lat=lat, lon=lon, alt=alt, network=network.upper(), station=station.upper(),
                           channel=channel.upper(), location=location or "", time=time_ms,
                           maxIntensity=max_intensity, eventMode=bool(event_mode), sensitivity=sensitivity,
                           sensorType=sensor(sensor_type))


def station_intensity(index: int, max_intensity: float, delay_s: float, event_mode: bool) -> JObj:
    return StationIntensityData(index=index, maxIntensity=max_intensity, delayS=delay_s, eventMode=bool(event_mode))


def stations_info(indexing, stations: list) -> JObj:
    return StationsInfoPacket(stationsIndexing=_u(indexing), stationInfoDataList=JList(stations))


def stations_intensity(indexing, intensities: list) -> JObj:
    return StationsIntensityPacket(stationsIndexing=_u(indexing), intensities=JList(intensities))


def cluster_data(uuid_, lat: float, lon: float, level: int) -> JObj:
    return ClusterData(uuid=_u(uuid_), centroidLat=lat, centroidLon=lon, level=int(level))


def cluster_packet(uuid_, lat: float, lon: float, level: int) -> JObj:
    return ClusterPacket(clusterData=cluster_data(uuid_, lat, lon, level))


def cluster_remove(uuid_) -> JObj:
    return ClusterRemovePacket(uuid=_u(uuid_))


def earthquake_check(uuid_, revision: int) -> JObj:
    return EarthquakeCheckPacket(info=EarthquakeInfo(uuid=_u(uuid_), revisionID=int(revision)))


def data_record(request_uuid, station_index: int, record: bytes) -> JObj:
    return DataRecordPacket(dataRequestUUID=_u(request_uuid), stationIndex=int(station_index),
                            data=JArray("B", record))


def data_request(request_uuid, station: str, cancel: bool) -> JObj:
    return DataRequestPacket(dataRequestUuid=_u(request_uuid), station=station, cancel=bool(cancel))


def hypocenter_packet(*, uuid_, revision, lat, lon, depth, origin, magnitude, last_update, fixed_depth, region,
                      max_pga, quality=None, depth_interval=None, polygons=None, counts=None, mags=None,
                      cluster=None) -> JObj:
    """HypocenterDataPacket. ``quality``: (errOrigin, errDepth, errNS, errEW, stations, pct);
    ``depth_interval``: (min, max); ``polygons``: [(n, offset, [lengths])]; ``counts``:
    (total, selected, used, matching); ``mags``: [float]; ``cluster``: (uuid, lat, lon, level)."""
    adv = None
    if quality is not None and depth_interval is not None and polygons is not None:
        adv = AdvancedHypocenterData(
            qualityData=HypocenterQualityData(errOrigin=quality[0], errDepth=quality[1], errNS=quality[2],
                                              errEW=quality[3], stations=quality[4], pct=quality[5]),
            depthIntervalData=DepthConfidenceIntervalData(minDepth=depth_interval[0], maxDepth=depth_interval[1]),
            locationConfidenceIntervalData=LocationConfidenceIntervalData(polygonConfidenceIntervalDataList=JList([
                PolygonConfidenceIntervalData(n=n, offset=offset, lengths=JList([JFloat(x) for x in lengths]))
                for n, offset, lengths in polygons])),
            stationCountData=StationCountData(total=counts[0], selected=counts[1], used=counts[2], matching=counts[3])
            if counts is not None else None,
            magsData=JList([JFloat(x) for x in mags or []]))
    data = HypocenterData(uuid=_u(uuid_), revisionID=int(revision), lat=lat, lon=lon, depth=depth, origin=int(origin),
                          magnitude=magnitude, lastUpdate=int(last_update), fixedDepth=bool(fixed_depth),
                          region=region, maxPGA=max_pga)
    cu, clat, clon, clevel = cluster
    return HypocenterDataPacket(data=data, advancedHypocenterData=adv,
                                clusterData=cluster_data(cu, clat, clon, clevel))


def archived_quake_packet(*, uuid_, lat, lon, depth, magnitude, origin, quality_id, final_update, region, max_pga,
                          events=()) -> JObj:
    return ArchivedQuakePacket(
        archivedQuakeData=ArchivedQuakeData(uuid=_u(uuid_), lat=lat, lon=lon, depth=depth, magnitude=magnitude,
                                            origin=int(origin), qualityID=int(quality_id),
                                            finalUpdateMillis=int(final_update), region=region, maxPGA=max_pga),
        archivedEventDataList=JList([ArchivedEventData(lat=e[0], lon=e[1], maxRatio=e[2], pWave=int(e[3]))
                                     for e in events]))


# ---------------------------------------------------------------- codecs

class PacketWriter:
    """Serializes packets into one Java object stream (ObjectOutputStream semantics)."""

    def __init__(self):
        self._w = JavaWriter()
        self._w.start()

    def encode(self, packet: JObj) -> bytes:
        return self._w.write_packet(packet)


class PacketReader:
    """Incremental reader over a byte stream (ObjectInputStream semantics).
    Feed bytes with :meth:`push`, then drain with :meth:`pop`."""

    def __init__(self):
        self._buf = bytearray()
        self._pos = 0
        self._reader: JavaReader | None = None
        self._rpos = 0

    def push(self, data: bytes) -> None:
        self._buf += data

    def pop(self):
        """Return the next (simple_class_name, fields) or None if no complete object is buffered."""
        if self._reader is None:
            if len(self._buf) - self._pos < 4:
                return None
            self._reader = JavaReader(self._buf, self._pos)
            try:
                self._reader.read_header()
            except Exception as e:
                raise ValueError(f"client did not send a Java serialization stream: {e}") from None
        try:
            obj = self._reader.read_object()
        except Exception as e:
            if type(e).__name__ == "Truncated":
                self._compact()
                return None
            raise
        self._rpos = self._reader.p
        self._compact()
        return decode(obj)

    def _compact(self) -> None:
        p = self._reader.p if self._reader is not None else self._pos
        if p > 65536:
            del self._buf[:p]
            self._reader.p = 0


def decode(obj) -> tuple[str, dict]:
    """(simple class name, field dict) for a deserialized packet; raises on unknown classes."""
    if not isinstance(obj, JObject):
        raise ValueError(f"expected a GlobalQuake packet, got {obj!r}")
    simple = obj.simple
    spec = BY_SIMPLE_NAME.get(simple)
    if spec is None or not obj.name.startswith(P):
        raise ValueError(f"unexpected class on the wire: {obj.name}")
    fields = {}
    for name, _t in spec.components:
        if name in obj.fields:
            fields[name] = obj.fields[name]
    return simple, fields
