"""Classic Bloom filter baseline, from scratch (stdlib only).

Included as the honest comparison point: a Bloom filter is simpler and
slightly faster per operation in pure Python, but it cannot delete, and
at low false-positive rates it needs more bits per element than a cuckoo
filter (see README benchmark table).

Hashing uses double hashing (Kirsch & Mitzenmacher): k positions are
derived from two independent 64-bit hashes as ``(h1 + i*h2) mod m``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .hashing import hash64, splitmix64


@dataclass
class BloomStats:
    num_bits: int
    num_hashes: int
    count: int
    bits_per_element: float
    theoretical_fpr: float
    fill_ratio: float


class BloomFilter:
    """Bit-array Bloom filter.  No deletion (by design -- see delete())."""

    def __init__(self, capacity: int = 1024, target_fpr: float = 0.01,
                 num_bits: int | None = None, num_hashes: int | None = None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not (0.0 < target_fpr < 1.0):
            raise ValueError("target_fpr must be in (0, 1)")
        if num_bits is None:
            # Optimal m for n items at false-positive rate p:
            #   m = -n ln p / (ln 2)^2
            num_bits = max(8, math.ceil(-capacity * math.log(target_fpr)
                                        / (math.log(2) ** 2)))
        if num_hashes is None:
            num_hashes = max(1, round((num_bits / capacity) * math.log(2)))
        self.num_bits = num_bits
        self.num_hashes = num_hashes
        self.capacity = capacity
        self.target_fpr = target_fpr
        self._bits = bytearray((num_bits + 7) // 8)
        self._count = 0

    def _positions(self, item):
        h1 = hash64(item)
        h2 = splitmix64(h1 ^ 0xD1B54A32D192ED03) | 1  # odd step
        m = self.num_bits
        for i in range(self.num_hashes):
            yield (h1 + i * h2) % m

    def insert(self, item) -> bool:
        for pos in self._positions(item):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._count += 1
        return True  # Bloom inserts never "fail"; FPR just degrades.

    def contains(self, item) -> bool:
        for pos in self._positions(item):
            if not (self._bits[pos >> 3] >> (pos & 7)) & 1:
                return False
        return True

    __contains__ = contains

    def delete(self, item) -> bool:
        """Deletion is impossible in a plain Bloom filter: clearing bits
        could erase other items sharing them.  Always returns False.
        (Counting Bloom filters fix this at 4+ bits per counter.)"""
        return False

    def __len__(self) -> int:
        return self._count

    def theoretical_fpr(self, n: int | None = None) -> float:
        n = self._count if n is None else n
        if n == 0:
            return 0.0
        return (1.0 - math.exp(-self.num_hashes * n / self.num_bits)) ** self.num_hashes

    def stats(self) -> BloomStats:
        set_bits = sum(bin(b).count("1") for b in self._bits)
        return BloomStats(
            num_bits=self.num_bits,
            num_hashes=self.num_hashes,
            count=self._count,
            bits_per_element=(self.num_bits / self._count
                              if self._count else float("inf")),
            theoretical_fpr=self.theoretical_fpr(),
            fill_ratio=set_bits / self.num_bits,
        )

    def __repr__(self):
        return (f"BloomFilter(bits={self.num_bits}, k={self.num_hashes}, "
                f"count={self._count})")
