"""Deterministic 64-bit hashing utilities (stdlib only).

We deliberately avoid Python's built-in ``hash()`` because it is randomised
per process for strings/bytes (PYTHONHASHSEED), which would make a
serialised filter unreadable in another process.  Everything here is a
fixed function of the input bytes.

Pipeline
--------
item -> canonical bytes -> FNV-1a 64-bit -> SplitMix64 finaliser
     -> one well-mixed 64-bit word, from which we carve the bucket index
        (low bits) and the fingerprint (high bits).
"""
from __future__ import annotations

MASK64 = (1 << 64) - 1
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3


def canonical_bytes(item) -> bytes:
    """Stable byte encoding for the supported item types.

    A one-byte type tag prevents collisions between e.g. ``1``, ``"1"``
    and ``b"1"``.
    """
    if isinstance(item, bytes):
        return b"b" + item
    if isinstance(item, str):
        return b"s" + item.encode("utf-8")
    if isinstance(item, bool):  # bool is a subclass of int: check first
        return b"o" + (b"1" if item else b"0")
    if isinstance(item, int):
        return b"i" + str(item).encode("ascii")
    if isinstance(item, float):
        return b"f" + repr(item).encode("ascii")
    if isinstance(item, tuple):
        return b"t" + b"\x00".join(canonical_bytes(x) for x in item)
    raise TypeError(f"unsupported item type: {type(item).__name__}")


def splitmix64(x: int) -> int:
    """SplitMix64 finaliser: excellent avalanche for sequential inputs."""
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def hash64(item) -> int:
    """Hash any supported item to a deterministic 64-bit integer."""
    h = _FNV_OFFSET
    for byte in canonical_bytes(item):
        h ^= byte
        h = (h * _FNV_PRIME) & MASK64
    return splitmix64(h)


def fingerprint_from_hash(h: int, fingerprint_bits: int) -> int:
    """Carve a non-zero fingerprint from the high bits of ``h``.

    Zero is reserved for "empty slot", so a zero fingerprint is remapped
    to 1.  This merges two fingerprint values into one, a negligible
    (2^-f) effect on the false-positive rate, documented in the README.
    """
    fp = (h >> (64 - fingerprint_bits)) & ((1 << fingerprint_bits) - 1)
    return fp if fp != 0 else 1


def fingerprint_hash(fp: int) -> int:
    """Hash of a fingerprint alone -- the heart of partial-key cuckoo hashing.

    The alternate bucket of an item is ``i1 XOR hash(fingerprint)`` (masked
    to the bucket count).  Because the alternate bucket depends only on the
    fingerprint, an evicted fingerprint can be relocated *without knowing
    the original key*.  XOR also makes the operation an involution:
    ``alt(alt(i)) == i``.
    """
    return splitmix64(fp ^ 0xA0761D6478BD642F)
