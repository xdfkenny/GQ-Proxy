"""Java Object Serialization Stream (protocol v5) reader and writer.

GlobalQuake 1.1.2 speaks Java object serialization over TCP, so GQ-Proxy needs it
for three things: reading the client's packets, writing the server's packets, and
loading GlobalQuake's serialized travel-time table.

Writing: build Python values plus a few wrappers and hand them to :class:`JavaWriter`:

    ``JObj(cd, field=value, ...)``  object of a :class:`ClassDesc`
    ``JUUID(uuid.UUID)``            java.util.UUID
    ``JFloat/JDouble/JLong/JInt``   boxed java.lang numbers
    ``JEnum(cd, "NAME")``           enum constant
    ``JList([...])``                java.util.ArrayList (writeObject form)
    ``JArray("B", data)``           primitive or object array
    ``str`` / ``None``              java.lang.String / null

Reading: :class:`JavaReader.read_object` returns ``str``, ``None``, Python
numbers for boxed numbers, ``uuid.UUID``, numpy arrays for primitive arrays,
lists/dicts for JDK collections, :class:`JEnumValue` for enums and
:class:`JObject` for everything else.

Class descriptors and serialVersionUIDs below were dumped from the JVM with the
client's own classes on the classpath (tools/gqjava/GQTool.java).
"""
from __future__ import annotations

import struct
import uuid

import numpy as np

STREAM_MAGIC = 0xACED
STREAM_HEADER = b"\xac\xed\x00\x05"

TC_NULL, TC_REFERENCE, TC_CLASSDESC, TC_OBJECT = 0x70, 0x71, 0x72, 0x73
TC_STRING, TC_ARRAY, TC_CLASS, TC_BLOCKDATA = 0x74, 0x75, 0x76, 0x77
TC_ENDBLOCKDATA, TC_RESET, TC_BLOCKDATALONG = 0x78, 0x79, 0x7A
TC_EXCEPTION, TC_LONGSTRING, TC_PROXYCLASSDESC, TC_ENUM = 0x7B, 0x7C, 0x7D, 0x7E

SC_WRITE_METHOD, SC_BLOCK_DATA, SC_SERIALIZABLE, SC_EXTERNALIZABLE, SC_ENUM = 0x01, 0x08, 0x02, 0x04, 0x10
BASE_HANDLE = 0x7E0000

PRIM_FMT = {"Z": ">B", "B": ">b", "C": ">H", "S": ">h", "I": ">i", "J": ">q", "F": ">f", "D": ">d"}
PRIM_SIZE = {"Z": 1, "B": 1, "C": 2, "S": 2, "I": 4, "J": 8, "F": 4, "D": 8}
ARRAY_DTYPE = {"Z": ">u1", "B": "i1", "C": ">u2", "S": ">i2", "I": ">i4", "J": ">i8", "F": ">f4", "D": ">f8"}


class SerError(Exception):
    """Malformed serialization data."""


class Truncated(SerError):
    """The buffer holds only the beginning of an object: more input is needed."""


# ------------------------------------------------------------------ modified UTF-8

def mutf8_encode(s: str) -> bytes:
    """DataOutput.writeUTF byte content: NUL as C0 80, supplementary chars as CESU-8."""
    if s.isascii():
        if "\x00" not in s:
            return s.encode("ascii")
        return b"".join(b"\xc0\x80" if ch == "\x00" else ch.encode("ascii") for ch in s)
    if "\x00" not in s and all(ord(c) < 0x10000 for c in s):
        return s.encode("utf-8")
    out = bytearray()
    for c in s:
        u = ord(c)
        units = (u,) if u < 0x10000 else (0xD800 + ((u - 0x10000) >> 10), 0xDC00 + ((u - 0x10000) & 0x3FF))
        for x in units:
            if x == 0:
                out += b"\xc0\x80"
            elif x < 0x80:
                out.append(x)
            elif x < 0x800:
                out += bytes((0xC0 | (x >> 6), 0x80 | (x & 0x3F)))
            else:
                out += bytes((0xE0 | (x >> 12), 0x80 | ((x >> 6) & 0x3F), 0x80 | (x & 0x3F)))
    return bytes(out)


def mutf8_decode(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        pass
    units, i, n = [], 0, len(b)
    while i < n:
        c = b[i]
        if c < 0x80:
            units.append(c)
            i += 1
        elif c < 0xE0:
            units.append(((c & 0x1F) << 6) | (b[i + 1] & 0x3F))
            i += 2
        else:
            units.append(((c & 0x0F) << 12) | ((b[i + 1] & 0x3F) << 6) | (b[i + 2] & 0x3F))
            i += 3
    return struct.pack("<%dH" % len(units), *units).decode("utf-16-le", "surrogatepass")


def _s64(v: int) -> int:
    """Wrap a Python int to a signed 64-bit value (Java long)."""
    v &= 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= (1 << 63) else v


# ================================================================== writer side

class ClassDesc:
    """Layout of a serializable class. ``fields`` maps field name -> type, where the
    type is a primitive code ('I', 'J', 'F', 'D', 'Z', 'B', 'S', 'C') or a descriptor
    string ('Ljava/util/UUID;', '[B'). The wire order is ObjectStreamClass order:
    primitives sorted by name, then object references sorted by name."""

    __slots__ = ("name", "suid", "flags", "fields", "wire", "sup", "writer")

    def __init__(self, name: str, fields: dict | None = None, suid: int = 0,
                 flags: int = SC_SERIALIZABLE, sup: "ClassDesc | None" = None, writer=None):
        self.name = name
        self.suid = suid
        self.flags = flags
        self.fields = dict(fields or {})
        prim = sorted((n, t) for n, t in self.fields.items() if t in PRIM_FMT)
        objs = sorted((n, t) for n, t in self.fields.items() if t not in PRIM_FMT)
        self.wire = prim + objs
        self.sup = sup
        self.writer = writer          # fn(writer, jobj): custom writeObject payload

    def __repr__(self):
        return f"ClassDesc({self.name})"


class JObj:
    __slots__ = ("cd", "values")

    def __init__(self, cd: ClassDesc, **values):
        self.cd = cd
        self.values = values

    def __repr__(self):
        return f"JObj({self.cd.name}, {self.values!r})"


class JUUID:
    __slots__ = ("u",)

    def __init__(self, u):
        self.u = u if isinstance(u, uuid.UUID) else uuid.UUID(str(u))


class Boxed:
    __slots__ = ("v",)
    cd: ClassDesc

    def __init__(self, v):
        self.v = v


NUMBER_CD = ClassDesc("java.lang.Number", {}, -8742448824652078965)
ENUM_SUPER_CD = ClassDesc("java.lang.Enum", {}, 0, SC_SERIALIZABLE | SC_ENUM)


class JFloat(Boxed):
    cd = ClassDesc("java.lang.Float", {"value": "F"}, -2671257302660747028, sup=NUMBER_CD)


class JDouble(Boxed):
    cd = ClassDesc("java.lang.Double", {"value": "D"}, -9172774392245257468, sup=NUMBER_CD)


class JLong(Boxed):
    cd = ClassDesc("java.lang.Long", {"value": "J"}, 4290774380558885855, sup=NUMBER_CD)


class JInt(Boxed):
    cd = ClassDesc("java.lang.Integer", {"value": "I"}, 1360826667806852920, sup=NUMBER_CD)


class JBool(Boxed):
    cd = ClassDesc("java.lang.Boolean", {"value": "Z"}, -3665804199014368530)


class JEnum:
    __slots__ = ("cd", "name")

    def __init__(self, cd: ClassDesc, name: str):
        self.cd = cd
        self.name = name


def enum_desc(name: str) -> ClassDesc:
    return ClassDesc(name, {}, 0, SC_SERIALIZABLE | SC_ENUM, ENUM_SUPER_CD)


def _arraylist_payload(w: "JavaWriter", o: JObj) -> None:
    items = o.values["__items__"]
    w.blockdata(struct.pack(">i", len(items)))
    for it in items:
        w.write_object(it)


ARRAYLIST_CD = ClassDesc("java.util.ArrayList", {"size": "I"}, 8683452581122892189,
                         SC_SERIALIZABLE | SC_WRITE_METHOD, writer=_arraylist_payload)


class JList:
    """java.util.ArrayList."""

    __slots__ = ("items",)

    def __init__(self, items):
        self.items = list(items)


class JArray:
    """Array; ``code`` is a primitive letter or an object descriptor ('Ljava.lang.Object;')."""

    __slots__ = ("code", "data")

    def __init__(self, code: str, data):
        self.code = code
        self.data = data


_ARRAY_SUID = {  # default serialVersionUIDs, dumped from the JVM
    "B": -5984413125824719648, "I": 5600894804908749477, "J": 8655923659555304851,
    "F": 836686056779680834, "D": 4514449696888150558,
    "Ljava.lang.Object;": -8012369246846506644, "[F": 8622859563961293174,
}
_ARRAY_CD: dict[str, ClassDesc] = {}


def array_desc(code: str) -> ClassDesc:
    cd = _ARRAY_CD.get(code)
    if cd is None:
        cd = _ARRAY_CD[code] = ClassDesc("[" + code, {}, _ARRAY_SUID[code])
    return cd


class JavaWriter:
    def __init__(self):
        self.buf = bytearray()
        self._handles: dict[str, int] = {}          # class name -> descriptor handle
        self._strings: dict[str, int] = {}          # string value -> handle (Java back-references equal strings)
        self._enums: dict[tuple, int] = {}          # enum constant -> handle (constants are singletons)
        self._next = BASE_HANDLE
        self.objects = 0

    # ------------------------------------------------------------- primitives
    def _alloc(self) -> int:
        h = self._next
        self._next += 1
        return h

    def _write_string(self, s: str) -> None:
        h = self._strings.get(s)
        if h is not None:
            self.buf += struct.pack(">BI", TC_REFERENCE, h)
            return
        b = mutf8_encode(s)
        n = len(b)
        self._strings[s] = self._alloc()
        if n <= 0xFFFF:
            self.buf += struct.pack(">BH", TC_STRING, n)
        else:
            self.buf += struct.pack(">BQ", TC_LONGSTRING, n)
        self.buf += b

    def _utf(self, s: str) -> None:
        """Plain writeUTF (length + bytes), no tag and no handle."""
        b = mutf8_encode(s)
        n = len(b)
        self.buf += struct.pack(">H", n) if n <= 0xFFFF else struct.pack(">Q", n)
        self.buf += b

    def blockdata(self, data: bytes) -> None:
        n = len(data)
        if n <= 0xFF:
            self.buf += bytes((TC_BLOCKDATA, n))
        else:
            self.buf += struct.pack(">BI", TC_BLOCKDATALONG, n)
        self.buf += data

    # ---------------------------------------------------------------- header
    def start(self) -> None:
        """Begin the stream (the ObjectOutputStream header)."""
        self.buf += STREAM_HEADER

    def reset(self) -> None:
        """ObjectOutputStream.reset(): forget every handle on both sides."""
        self._handles.clear()
        self._strings.clear()
        self._enums.clear()
        self._next = BASE_HANDLE
        self.buf.append(TC_RESET)

    def getvalue(self) -> bytes:
        return bytes(self.buf)

    def clear(self) -> None:
        self.buf.clear()

    # ----------------------------------------------------------- descriptors
    def _class_desc(self, cd: ClassDesc) -> None:
        h = self._handles.get(cd.name)
        if h is not None:
            self.buf += struct.pack(">BI", TC_REFERENCE, h)
            return
        self._handles[cd.name] = self._alloc()
        b = self.buf
        b.append(TC_CLASSDESC)
        self._utf(cd.name)
        b += struct.pack(">qB", _s64(cd.suid), cd.flags)
        b += struct.pack(">H", len(cd.wire))
        for name, typ in cd.wire:
            b.append(ord(typ[0]))
            self._utf(name)
            if typ not in PRIM_FMT:
                # object/array fields carry their type as a String object: written in full the
                # first time, then back-referenced when another field repeats it
                self._write_string(typ)
        b.append(TC_ENDBLOCKDATA)
        if cd.sup is not None:
            self._class_desc(cd.sup)
        else:
            b.append(TC_NULL)

    # --------------------------------------------------------------- objects
    def write_object(self, o) -> None:
        b = self.buf
        if o is None:
            b.append(TC_NULL)
        elif isinstance(o, str):
            self._write_string(o)
        elif isinstance(o, JUUID) or isinstance(o, uuid.UUID):
            v = (o.u if isinstance(o, JUUID) else o).int
            self.write_object(JObj(UUID_CD, mostSigBits=_s64(v >> 64), leastSigBits=_s64(v)))
        elif isinstance(o, (list, tuple)):
            self.write_object(JList(o))
        elif isinstance(o, float):
            self.write_object(JFloat(o))            # boxed numbers in object contexts
        elif isinstance(o, bool):
            self.write_object(JBool(o))
        elif isinstance(o, int):
            self.write_object(JInt(o))
        elif isinstance(o, Boxed):
            self.write_object(JObj(o.cd, value=o.v))
        elif isinstance(o, JList):
            self.write_object(JObj(ARRAYLIST_CD, size=len(o.items), __items__=o.items))
        elif isinstance(o, JEnumValue):
            if isinstance(o.cls, ClassDesc):
                cd = o.cls
            else:
                # the enum descriptors of the GlobalQuake protocol use suid 0
                cd = ClassDesc(o.cls, {}, 0, SC_SERIALIZABLE | SC_ENUM, ENUM_SUPER_CD)
            b.append(TC_ENUM)
            self._class_desc(cd)
            self._enums.setdefault((cd.name, o.name), self._alloc())
            self.write_object(o.name)
        elif isinstance(o, JEnum):
            key = (o.cd.name, o.name)
            h = self._enums.get(key)
            if h is not None:
                b += struct.pack(">BI", TC_REFERENCE, h)
            else:
                # the tag byte precedes the class descriptor; the descriptor takes the first handle
                b.append(TC_ENUM)
                self._class_desc(o.cd)
                self._enums[key] = self._alloc()
                self.write_object(o.name)
        elif isinstance(o, JArray):
            b.append(TC_ARRAY)
            self._class_desc(array_desc(o.code))
            self._alloc()
            if o.code in PRIM_SIZE:
                if o.code == "B" and isinstance(o.data, (bytes, bytearray, memoryview)):
                    b += struct.pack(">i", len(o.data))
                    b += bytes(o.data)
                else:
                    arr = np.ascontiguousarray(o.data, dtype=ARRAY_DTYPE[o.code]).reshape(-1)
                    b += struct.pack(">i", arr.size)
                    b += arr.tobytes()
            else:
                b += struct.pack(">i", len(o.data))
                for e in o.data:
                    self.write_object(e)
        elif isinstance(o, JObject) and getattr(o, "cd", None) is not None:
            # a decoded object of a class the wire module does not know: re-serialize it through
            # the descriptor it was read with (the upstream relay does this for pass-through)
            self.write_object(JObj(_desc_to_writer(o.cd), **o.fields))
        elif isinstance(o, JObj):
            b.append(TC_OBJECT)
            self._class_desc(o.cd)
            self._alloc()
            d = o.cd
            chain = []
            while d is not None:
                chain.append(d)
                d = d.sup
            for d in reversed(chain):
                self._write_values(d, o.values)
                if d.flags & SC_WRITE_METHOD:
                    d.writer(self, o)
                    b.append(TC_ENDBLOCKDATA)
        else:
            raise SerError(f"cannot serialize {type(o).__name__} {o!r}")
        self.objects += 1

    def _write_values(self, d: ClassDesc, values: dict) -> None:
        for name, typ in d.wire:
            v = values[name]
            if typ == "Z":
                self.buf += b"\x01" if v else b"\x00"
            elif typ in PRIM_FMT:
                self.buf += struct.pack(PRIM_FMT[typ], _s64(int(v)) if typ == "J" else v)
            else:
                self.write_object(v)

    def write_packet(self, o) -> bytes:
        """Serialize one packet, resetting the handle table every 100 objects like the real server.
        A packet that fails to serialize leaves the buffer untouched (the caller can go on)."""
        start = len(self.buf)
        try:
            self.write_object(o)
        except Exception:
            del self.buf[start:]                  # no half-written packet ever reaches the stream
            raise
        if self.objects % 100 == 0:
            self.reset()
        out = self.getvalue()
        self.clear()
        return out


UUID_CD = ClassDesc("java.util.UUID", {"mostSigBits": "J", "leastSigBits": "J"}, -4856846361193249489)


# ================================================================== reader side

class JObject:
    """A deserialized object of a class without a built-in Python conversion.

    ``cd`` is the class descriptor as read from the stream, so a decoded object can be
    written back out unchanged (the upstream relay does exactly that)."""

    __slots__ = ("name", "fields", "annotations", "cd")

    def __init__(self, name: str, fields: dict, annotations: list, cd=None):
        self.name = name
        self.fields = fields
        self.annotations = annotations      # [(owner class, blockdata bytes | object)]
        self.cd = cd                        # the wire ClassDesc, when this was decoded

    @property
    def simple(self) -> str:
        return self.name.rsplit(".", 1)[-1]

    def __getitem__(self, key):
        return self.fields[key]

    def get(self, key, default=None):
        return self.fields.get(key, default)

    def __contains__(self, key):
        return key in self.fields

    def __repr__(self):
        def f(k, v):
            if isinstance(v, (list, np.ndarray, bytes)):
                return f"{k}=<{type(v).__name__}[{len(v)}]>"
            return f"{k}={v!r}"
        return f"JObject({self.name}, {{{', '.join(f(k, v) for k, v in self.fields.items())}}})"


class JEnumValue:
    __slots__ = ("cls", "name")

    def __init__(self, cls: str, name):
        self.cls = cls
        self.name = name

    def __repr__(self):
        return f"{self.cls.rsplit('.', 1)[-1]}.{self.name}"

    def __eq__(self, other):
        if isinstance(other, JEnumValue):
            return self.cls == other.cls and self.name == other.name
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    def __hash__(self):
        return hash((self.cls, self.name))


class _Desc:
    __slots__ = ("name", "suid", "flags", "fields", "sup")

    def __init__(self, name, suid, flags, fields, sup):
        self.name = name
        self.suid = suid
        self.flags = flags
        self.fields = fields
        self.sup = sup

    def chain(self):
        out, d = [], self
        while d is not None:
            out.append(d)
            d = d.sup
        return out[::-1]


_LISTS = {"java.util.ArrayList", "java.util.LinkedList", "java.util.Vector",
          "java.util.concurrent.CopyOnWriteArrayList", "java.util.Stack"}
_MAPS = {"java.util.HashMap", "java.util.Hashtable", "java.util.LinkedHashMap", "java.util.TreeMap",
         "java.util.Properties", "java.util.WeakHashMap", "java.util.EnumMap"}
_WRAPPER_KEYS = ("list", "c", "m", "s", "coll", "set", "map", "sortedSet", "sortedMap", "navgableSet", "navgableMap")


def _desc_to_writer(d):
    """A reader-side descriptor (_Desc) as a writer-side ClassDesc: primitive fields carry their
    code as the type, object fields the type string they were read with."""
    if d is None:
        return None
    fields = {fname: typ if typ is not None else code for code, fname, typ in d.fields}
    return ClassDesc(d.name, fields, d.suid, d.flags, _desc_to_writer(d.sup))


class JavaReader:
    def __init__(self, data, pos: int = 0):
        self.d = data if isinstance(data, (bytes, bytearray, memoryview)) else bytes(data)
        self.p = pos
        self.handles: list = []
        self.version: int | None = None

    # ------------------------------------------------------------- primitives
    def _take(self, n: int) -> bytes:
        p = self.p
        if p + n > len(self.d):
            raise Truncated(f"need {p + n - len(self.d)} more bytes")
        self.p = p + n
        return bytes(self.d[p:p + n])

    def _u8(self) -> int:
        try:
            v = self.d[self.p]
        except IndexError:
            raise Truncated("need 1 more byte") from None
        self.p += 1
        return v

    def _i32(self) -> int:
        return struct.unpack(">i", self._take(4))[0]

    def _i64(self) -> int:
        return struct.unpack(">q", self._take(8))[0]

    def _prim(self, code: str):
        if code == "Z":
            return self._take(1) != b"\x00"
        if code in "BCSIJD":
            return struct.unpack(PRIM_FMT[code], self._take(PRIM_SIZE[code]))[0]
        if code == "F":
            return struct.unpack(">f", self._take(4))[0]
        if code == "D":
            return struct.unpack(">d", self._take(8))[0]
        if code == "C":
            return chr(struct.unpack(">H", self._take(2))[0])
        raise SerError(f"bad primitive code {code!r}")

    def _handle(self) -> int:
        self.handles.append(None)
        return len(self.handles) - 1

    def _set(self, h: int, obj) -> None:
        self.handles[h] = obj

    def _ref(self):
        h = self._i32() - BASE_HANDLE
        if h < 0 or h >= len(self.handles) or self.handles[h] is None:
            raise SerError(f"bad handle reference {h + BASE_HANDLE:#x}")
        return self.handles[h]

    def _utf(self) -> str:
        n = struct.unpack(">H", self._take(2))[0]
        return mutf8_decode(self._take(n))

    def _long_utf(self) -> str:
        n = struct.unpack(">Q", self._take(8))[0]
        if n > 1 << 31:
            raise SerError("string too long")
        return mutf8_decode(self._take(n))

    # ---------------------------------------------------------------- header
    def read_header(self) -> None:
        magic, version = struct.unpack(">HH", self._take(4))
        if magic != STREAM_MAGIC:
            raise SerError(f"not a Java serialization stream (magic {magic:#x})")
        self.version = version

    # ----------------------------------------------------------- descriptors
    def _class_desc(self):
        tag = self._u8()
        if tag == TC_NULL:
            return None
        if tag == TC_REFERENCE:
            d = self._ref()
            if not isinstance(d, _Desc):
                raise SerError("handle does not reference a class descriptor")
            return d
        if tag in (TC_CLASSDESC, TC_PROXYCLASSDESC):
            h = self._handle()
            if tag == TC_PROXYCLASSDESC:
                n = struct.unpack(">I", self._take(4))[0]
                name = "proxy:" + ",".join(self._utf() for _ in range(n))
                suid, flags, fields = 0, 0, []
            else:
                name = self._utf()
                suid = self._i64()
                flags = self._u8()
                fields = []
                for _ in range(struct.unpack(">H", self._take(2))[0]):
                    code = chr(self._u8())
                    fname = self._utf()
                    if code in PRIM_FMT:
                        ftype = None
                    else:
                        # object/array fields carry their type as a String object: in full the first
                        # time (taking a handle), as a back-reference when repeated
                        tag = self._u8()
                        if tag == TC_REFERENCE:
                            ftype = self._ref()
                        elif tag == TC_STRING:
                            th = self._handle()
                            ftype = self._utf()
                            self._set(th, ftype)
                        else:
                            raise SerError("field type string expected")
                    fields.append((code, fname, ftype))
            self._annotations()
            d = _Desc(name, suid, flags, fields, self._class_desc())
            self._set(h, d)
            return d
        raise SerError(f"expected class descriptor, got tag {tag:#x}")

    def _annotations(self):
        """Read class/object annotations up to (and including) TC_ENDBLOCKDATA."""
        out = []
        while True:
            tag = self._u8()
            if tag == TC_ENDBLOCKDATA:
                return out
            out.append(self._content(tag))

    def _content(self, tag: int):
        if tag == TC_BLOCKDATA:
            return self._take(self._u8())
        if tag == TC_BLOCKDATALONG:
            return self._take(self._i32())
        return self._read(tag)

    # --------------------------------------------------------------- objects
    def read_object(self):
        """Read one object. Raises Truncated when the buffer ends inside an object
        (the state is restored so the caller can retry with more input)."""
        if self.version is None:
            self.read_header()
        start = self.p
        n_handles = len(self.handles)
        try:
            return self._read(self._u8())
        except Truncated:
            self.p = start
            del self.handles[n_handles:]
            raise

    def _read(self, tag: int):
        if tag == TC_NULL:
            return None
        if tag == TC_REFERENCE:
            return self._ref()
        if tag == TC_STRING:
            h = self._handle()
            s = self._utf()
            self._set(h, s)
            return s
        if tag == TC_LONGSTRING:
            h = self._handle()
            s = self._long_utf()
            self._set(h, s)
            return s
        if tag in (TC_CLASSDESC, TC_PROXYCLASSDESC):
            self.p -= 1
            return self._class_desc()
        if tag == TC_CLASS:
            return self._class_desc()
        if tag == TC_RESET:
            self.handles.clear()
            return self.read_object()
        if tag == TC_BLOCKDATA:
            return self._take(self._u8())
        if tag == TC_BLOCKDATALONG:
            return self._take(self._i32())
        if tag == TC_ENDBLOCKDATA:
            return _END
        if tag == TC_ENUM:
            d = self._class_desc()
            h = self._handle()
            e = JEnumValue(d.name, self.read_object())
            self._set(h, e)
            return e
        if tag == TC_ARRAY:
            d = self._class_desc()
            h = self._handle()
            n = self._i32()
            if n < 0:
                raise SerError("negative array length")
            code = d.name[1:]
            if len(code) == 1 and code in PRIM_SIZE:
                arr = np.frombuffer(self._take(n * PRIM_SIZE[code]), dtype=ARRAY_DTYPE[code])
                self._set(h, arr)
                return arr
            items: list = [None] * n
            self._set(h, items)
            for i in range(n):
                items[i] = self.read_object()
            return items
        if tag == TC_OBJECT:
            d = self._class_desc()
            h = self._handle()
            fields: dict = {}
            annotations: list = []
            obj = JObject(d.name, fields, annotations)
            obj.cd = d                            # the descriptor as read: re-serializable
            self._set(h, obj)
            for c in d.chain():
                if c.flags & SC_EXTERNALIZABLE:
                    annotations.append((c.name, self._annotations()))
                    continue
                for code, fname, _t in c.fields:
                    fields[fname] = self._prim(code) if code in PRIM_FMT else self.read_object()
                if c.flags & SC_WRITE_METHOD:
                    annotations.append((c.name, self._annotations()))
            result = self._finish(obj)
            if h < len(self.handles):      # later back-references must yield the converted value
                self.handles[h] = result
            return result
        if tag == TC_EXCEPTION:
            exc = self.read_object()
            if self._u8() != TC_ENDBLOCKDATA:
                raise SerError("malformed TC_EXCEPTION")
            raise SerError(f"stream carried exception {exc!r}")
        raise SerError(f"unknown stream tag {tag:#x} at offset {self.p - 1}")

    # ------------------------------------------------- JDK class conversions
    def _finish(self, o: JObject):
        n = o.name
        f = o.fields
        if n == "java.util.UUID":
            return uuid.UUID(int=(((f["mostSigBits"] & 0xFFFFFFFFFFFFFFFF) << 64)
                                  | (f["leastSigBits"] & 0xFFFFFFFFFFFFFFFF)))
        if n.startswith("java.lang.") and "value" in f and len(f) == 1:
            return f["value"]
        ann = [x for _owner, payload in o.annotations for x in (payload if isinstance(payload, list) else [payload])]
        if n in _LISTS:
            return [x for x in ann if not isinstance(x, bytes)]
        if n in _MAPS:
            items = [x for x in ann if not isinstance(x, bytes)]
            return {items[i]: items[i + 1] for i in range(0, len(items) - 1, 2)}
        if n in ("java.util.CollSer", "java.util.Collections$CollSer"):
            # Serialization proxy of the immutable collections (nested class since JDK 21).
            # Its single field is the
            # discriminator: 0 set, 1 list, 2 map, 3 sorted set, 4 sorted map, 10-12 the
            # unmodifiable wrappers (payload = the wrapped collection itself).
            t = next(iter(f.values()), 1) if f else 1
            raw = [x for _owner, payload in o.annotations for x in (payload if isinstance(payload, list) else [payload])]
            count, data = None, []
            for x in raw:
                # JDK <= 20: writeInt(size) then every element; JDK 21+: the Object[] itself
                if count is None and isinstance(x, bytes) and len(x) == 4:
                    count = struct.unpack(">i", x)[0]
                elif not isinstance(x, bytes):
                    data.append(x)
            if count is None and len(data) == 1 and isinstance(data[0], list):
                data = data[0]
            if t in (2, 4, 12):
                if t != 2 and data and data[0] is None:
                    data = data[1:]                      # sorted maps carry their comparator first
                return {data[i]: data[i + 1] for i in range(0, len(data) - 1, 2)}
            if t in (10, 11) and len(data) == 1 and isinstance(data[0], (list, dict)):
                return data[0]
            return data
        if n.startswith("java.util.Collections$Unmodifiable") or n.startswith("java.util.Collections$Synchronized"):
            for k in _WRAPPER_KEYS:
                if isinstance(f.get(k), (list, dict)):
                    return f[k]
        return o


_END = object()


# ------------------------------------------------------------------ conveniences

def dumps(obj) -> bytes:
    w = JavaWriter()
    w.start()
    w.write_object(obj)
    return w.getvalue()


def loads(data):
    """Read every object of a complete stream into a list."""
    r = JavaReader(data)
    r.read_header()
    out = []
    while r.p < len(r.d):
        out.append(r.read_object())
    return out
