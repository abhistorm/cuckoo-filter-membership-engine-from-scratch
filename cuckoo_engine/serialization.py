"""Binary serialisation with CRC32 integrity checking (stdlib only).

Cuckoo format (all integers little-endian)::

    magic        4s   b"CFM1"
    version      B    1
    bucket_size  B
    fp_bits      B
    reserved     B    0
    num_buckets  I
    count        Q
    payload      num_buckets*bucket_size uint16 fingerprints (row-major)
    crc32        I    zlib.crc32 of everything before it

Bloom format::

    magic        4s   b"BLM1"
    version      B    1
    num_hashes   B
    reserved     H    0
    num_bits     Q
    count        Q
    capacity     Q
    payload      ceil(num_bits/8) bytes
    crc32        I

Any single-byte corruption is detected by the CRC (CRC32 detects all
burst errors up to 32 bits); truncated or trailing data is rejected by
exact length checks.  Note CRC32 is an integrity check, not a MAC --
it does not authenticate against deliberate tampering.
"""
from __future__ import annotations

import struct
import zlib

from .bloom_filter import BloomFilter
from .cuckoo_filter import CuckooFilter

_CUCKOO_MAGIC = b"CFM1"
_BLOOM_MAGIC = b"BLM1"
_VERSION = 1


class CorruptDataError(ValueError):
    """Raised when serialised data fails magic/length/CRC validation."""


def _with_crc(body: bytes) -> bytes:
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def _strip_crc(data: bytes) -> bytes:
    if len(data) < 5:
        raise CorruptDataError("data too short")
    body, crc_bytes = data[:-4], data[-4:]
    (expected,) = struct.unpack("<I", crc_bytes)
    actual = zlib.crc32(body) & 0xFFFFFFFF
    if actual != expected:
        raise CorruptDataError(
            f"CRC32 mismatch: stored {expected:#010x}, computed {actual:#010x}")
    return body


# ---------------------------------------------------------------- cuckoo
def cuckoo_to_bytes(filt: CuckooFilter) -> bytes:
    header = struct.pack("<4sBBBBIQ", _CUCKOO_MAGIC, _VERSION,
                         filt.bucket_size, filt.fingerprint_bits, 0,
                         filt.num_buckets, len(filt))
    flat = [fp for bucket in filt._buckets for fp in bucket]
    payload = struct.pack(f"<{len(flat)}H", *flat)
    return _with_crc(header + payload)


def cuckoo_from_bytes(data: bytes) -> CuckooFilter:
    body = _strip_crc(bytes(data))
    header_fmt = "<4sBBBBIQ"
    header_size = struct.calcsize(header_fmt)
    if len(body) < header_size:
        raise CorruptDataError("truncated cuckoo header")
    magic, version, bucket_size, fp_bits, _r1, num_buckets, count = \
        struct.unpack(header_fmt, body[:header_size])
    if magic != _CUCKOO_MAGIC:
        raise CorruptDataError(f"bad magic {magic!r}, expected {_CUCKOO_MAGIC!r}")
    if version != _VERSION:
        raise CorruptDataError(f"unsupported version {version}")
    if num_buckets == 0 or (num_buckets & (num_buckets - 1)) != 0:
        raise CorruptDataError("num_buckets is not a power of two")
    payload = body[header_size:]
    expected = num_buckets * bucket_size * 2
    if len(payload) != expected:
        raise CorruptDataError(
            f"payload length {len(payload)} != expected {expected}")
    flat = struct.unpack(f"<{num_buckets * bucket_size}H", payload)
    filt = CuckooFilter(capacity=num_buckets * bucket_size,
                        bucket_size=bucket_size, fingerprint_bits=fp_bits)
    # capacity rounding guarantees the same bucket count; assert anyway.
    if filt.num_buckets != num_buckets:
        raise CorruptDataError("bucket count mismatch on reconstruction")
    filt._buckets = [list(flat[i * bucket_size:(i + 1) * bucket_size])
                     for i in range(num_buckets)]
    filt._count = sum(1 for v in flat if v != 0)
    if filt._count != count:
        raise CorruptDataError(
            f"header count {count} != payload count {filt._count}")
    return filt


# ----------------------------------------------------------------- bloom
def bloom_to_bytes(filt: BloomFilter) -> bytes:
    header = struct.pack("<4sBBHQQQ", _BLOOM_MAGIC, _VERSION,
                         filt.num_hashes, 0, filt.num_bits,
                         len(filt), filt.capacity)
    return _with_crc(header + bytes(filt._bits))


def bloom_from_bytes(data: bytes) -> BloomFilter:
    body = _strip_crc(bytes(data))
    header_fmt = "<4sBBHQQQ"
    header_size = struct.calcsize(header_fmt)
    if len(body) < header_size:
        raise CorruptDataError("truncated bloom header")
    magic, version, num_hashes, _r, num_bits, count, capacity = \
        struct.unpack(header_fmt, body[:header_size])
    if magic != _BLOOM_MAGIC:
        raise CorruptDataError(f"bad magic {magic!r}, expected {_BLOOM_MAGIC!r}")
    if version != _VERSION:
        raise CorruptDataError(f"unsupported version {version}")
    payload = body[header_size:]
    if len(payload) != (num_bits + 7) // 8:
        raise CorruptDataError("bloom payload length mismatch")
    filt = BloomFilter(capacity=max(1, capacity), num_bits=num_bits,
                       num_hashes=num_hashes)
    filt._bits = bytearray(payload)
    filt._count = count
    return filt
