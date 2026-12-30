"""Join cached point-array DEFLATE fragments into an ordinary single gzip member.

Each fragment ends at a byte boundary with a full dictionary reset, so the
following fragment can be generated independently. Combine the exact CRC32s
and uncompressed lengths to produce a standard gzip trailer without inflating
points. Older readers which only handle a single gzip member still work.
"""

from functools import lru_cache
import json
import re
import struct
import zlib

LARGE_RULE = 1000
# Internal marker only; no marker is emitted to a successful download.
_MARKER = re.compile(rb'"\\u0000ATLAS_POINT_FRAGMENT_([0-9]+)\\u0000"')
_GZIP_HEADER = bytes.fromhex("1f8b08000000000000ff")
_SEGMENT_HEADER = struct.Struct("<QI")


def _matrix_times(columns, vector):
    value = 0
    i = 0
    while vector:
        if vector & 1:
            value ^= columns[i]
        vector >>= 1
        i += 1
    return value


@lru_cache(maxsize=1)
def _crc_byte_powers():
    # Reflected IEEE CRC-32: linear operator for appending one zero bit.
    def bit(v):
        return (v >> 1) ^ (0xEDB88320 if v & 1 else 0)

    op = tuple(1 << i for i in range(32))
    for _ in range(8):
        op = tuple(bit(v) for v in op)
    powers = [op]
    for _ in range(63):
        op = tuple(_matrix_times(op, v) for v in op)
        powers.append(op)
    return powers


def combine_crc(crc, tail_crc, tail_size):
    """CRC32(a+b), given the individual CRC32s and len(b)."""
    for op in _crc_byte_powers():
        if tail_size & 1:
            crc = _matrix_times(op, crc)
        tail_size >>= 1
        if not tail_size:
            break
    return crc ^ tail_crc


def fragment(raw):
    """A cache entry: exact uncompressed length and CRC followed by DEFLATE."""
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return (
        _SEGMENT_HEADER.pack(len(raw), zlib.crc32(raw))
        + c.compress(raw)
        + c.flush(zlib.Z_FULL_FLUSH)
    )


def gzip_from_fragments(fragments):
    out = bytearray(_GZIP_HEADER)
    crc = 0
    size = 0
    for part in fragments:
        n, tail = _SEGMENT_HEADER.unpack_from(part)
        crc = combine_crc(crc, tail, n)
        size += n
        out.extend(memoryview(part)[_SEGMENT_HEADER.size :])
    # A final, empty DEFLATE block marks end of the stream, not another member.
    out.extend(zlib.compressobj(6, zlib.DEFLATED, -15).flush(zlib.Z_FINISH))
    out.extend(struct.pack("<II", crc, size & 0xFFFFFFFF))
    return bytes(out)


def point_rows(rule):
    return [list(p) + [w] for p, w in zip(rule["nodes"], rule["weights"])]


def dump(value):
    return json.dumps(value, ensure_ascii=False).encode("utf8")


def point_fragment(rule):
    return fragment(dump(point_rows(rule)))


def data_fragments(families, refs, litcounts, by_id, get_point_fragment):
    """Produce gzip fragments without serializing unchanged large point arrays."""
    large = []

    def points(entry):
        rule = by_id[entry["id"]]
        if entry["n"] < LARGE_RULE:
            return point_rows(rule)
        i = len(large)
        large.append(rule)
        return "\0ATLAS_POINT_FRAGMENT_%d\0" % i

    full = [
        f
        | {
            "rules": {
                d: [e | {"pts": points(e)} for e in rs] for d, rs in f["rules"].items()
            }
        }
        for f in families
    ]
    raw = dump({"families": full, "refs": refs, "litcounts": litcounts})
    matches = list(_MARKER.finditer(raw))
    if [int(m[1]) for m in matches] != list(range(len(large))):
        # A text value collided with an internal placeholder. Fall back to the
        # exact old serialization rather than writing ambiguous JSON.
        full = [
            f
            | {
                "rules": {
                    d: [e | {"pts": point_rows(by_id[e["id"]])} for e in rs]
                    for d, rs in f["rules"].items()
                }
            }
            for f in families
        ]
        yield fragment(dump({"families": full, "refs": refs, "litcounts": litcounts}))
        return
    start = 0
    for match, rule in zip(matches, large):
        yield fragment(raw[start : match.start()])
        yield get_point_fragment(rule)
        start = match.end()
    yield fragment(raw[start:])
