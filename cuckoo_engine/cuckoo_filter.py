"""Bucketised cuckoo filter with partial-key cuckoo hashing, from scratch.

Reference: Fan, Andersen, Kaminsky & Mitzenmacher, "Cuckoo Filter:
Practically Better Than Bloom" (CoNEXT 2014).

Design
------
* The table is ``num_buckets`` buckets (a power of two) x ``bucket_size``
  slots (default 4).  Each slot holds one fingerprint or 0 (empty).
* An item maps to bucket ``i1`` (low hash bits) and alternate bucket
  ``i2 = i1 XOR hash(fingerprint)``.  The fingerprint comes from the high
  hash bits, so bucket index and fingerprint are (near-)independent.
* Insert tries ``i1`` then ``i2``; if both are full it evicts a random
  resident fingerprint and relocates it to *its* alternate bucket,
  repeating up to ``max_kicks`` times.  On failure every swap is rolled
  back, so a failed insert leaves the filter byte-for-byte unchanged
  (no silent loss of previously inserted items -- no false negatives).
* Delete removes ONE copy of the fingerprint from ``i1`` or ``i2``.

Counting / duplicate semantics
------------------------------
This is a *multiset* (counting) filter: inserting the same item twice
stores two fingerprints, and one delete removes one copy, so the item
still reports present until deleted as many times as it was inserted.
That differs from ``set`` semantics and is the safe behaviour when
duplicate inserts may come from independent producers.  Callers wanting
set semantics should check ``contains`` before inserting (noting the
false-positive caveat) or track duplicates themselves.

Growth
------
A fingerprint-only table cannot be rehashed into a bigger table: the
original bucket index ``i1`` is not recoverable from a stored fingerprint
(only the pair {i1, i2} is known).  Two honest growth strategies are
provided instead of pretending otherwise:

1. :class:`ScalableCuckooFilter` -- layers of doubling filters; inserts
   go to the newest layer, lookups/deletes scan layers.  No keys needed.
2. :meth:`CuckooFilter.rebuild` -- rebuild a larger filter from the
   original keys when the caller still has them.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .hashing import fingerprint_from_hash, fingerprint_hash, hash64


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@dataclass
class FilterStats:
    capacity_slots: int
    count: int
    load_factor: float
    num_buckets: int
    bucket_size: int
    fingerprint_bits: int
    bits_per_element: float          # at current count (inf if empty)
    bits_per_slot: float
    theoretical_fpr: float           # approx 2*b / 2^f at high load
    total_kicks: int
    failed_inserts: int


class CuckooFilter:
    """A single-layer bucketised cuckoo filter."""

    def __init__(self, capacity: int = 1024, bucket_size: int = 4,
                 fingerprint_bits: int = 12, max_kicks: int = 500,
                 seed: int = 0xC0FFEE):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if bucket_size <= 0:
            raise ValueError("bucket_size must be positive")
        if not (4 <= fingerprint_bits <= 16):
            raise ValueError("fingerprint_bits must be in [4, 16]")
        if max_kicks <= 0:
            raise ValueError("max_kicks must be positive")
        self.bucket_size = bucket_size
        self.fingerprint_bits = fingerprint_bits
        self.max_kicks = max_kicks
        self.num_buckets = _next_pow2(max(1, -(-capacity // bucket_size)))
        self._mask = self.num_buckets - 1
        # Flat list of lists; 0 == empty slot.
        self._buckets: list[list[int]] = [
            [0] * bucket_size for _ in range(self.num_buckets)
        ]
        self._count = 0
        self._rng = random.Random(seed)
        self._total_kicks = 0
        self._failed_inserts = 0

    # -- internal helpers -------------------------------------------------
    def _locate(self, item) -> tuple[int, int, int]:
        """Return (fingerprint, i1, i2) for ``item``."""
        h = hash64(item)
        fp = fingerprint_from_hash(h, self.fingerprint_bits)
        i1 = h & self._mask
        i2 = i1 ^ (fingerprint_hash(fp) & self._mask)
        return fp, i1, i2

    def _alt(self, bucket: int, fp: int) -> int:
        return bucket ^ (fingerprint_hash(fp) & self._mask)

    def _place_in_bucket(self, bucket: int, fp: int) -> bool:
        slots = self._buckets[bucket]
        for s in range(self.bucket_size):
            if slots[s] == 0:
                slots[s] = fp
                return True
        return False

    # -- core API ----------------------------------------------------------
    def insert(self, item) -> bool:
        """Insert one copy of ``item``.  Returns False iff the table is too
        full to place it (filter left completely unchanged in that case)."""
        fp, i1, i2 = self._locate(item)
        if self._place_in_bucket(i1, fp) or self._place_in_bucket(i2, fp):
            self._count += 1
            return True
        # Both candidate buckets full: eviction walk (partial-key cuckoo).
        trail: list[tuple[int, int]] = []   # (bucket, slot) of each swap
        cur_fp, cur_bucket = fp, i1 if self._rng.random() < 0.5 else i2
        for _ in range(self.max_kicks):
            slot = self._rng.randrange(self.bucket_size)
            displaced = self._buckets[cur_bucket][slot]
            self._buckets[cur_bucket][slot] = cur_fp
            trail.append((cur_bucket, slot))
            self._total_kicks += 1
            cur_fp = displaced
            cur_bucket = self._alt(cur_bucket, cur_fp)
            if self._place_in_bucket(cur_bucket, cur_fp):
                self._count += 1
                return True
        # Failure: roll back every swap in reverse.  Each swap is its own
        # inverse, so replaying them backwards restores the exact table
        # and leaves the original fingerprint "in hand" (discarded).
        for bucket, slot in reversed(trail):
            self._buckets[bucket][slot], cur_fp = cur_fp, self._buckets[bucket][slot]
        assert cur_fp == fp, "rollback invariant violated"
        self._failed_inserts += 1
        return False

    def contains(self, item) -> bool:
        """True if ``item`` may be present (false positives possible,
        false negatives impossible for successfully inserted items)."""
        fp, i1, i2 = self._locate(item)
        return fp in self._buckets[i1] or fp in self._buckets[i2]

    __contains__ = contains

    def delete(self, item) -> bool:
        """Remove ONE copy of ``item``'s fingerprint.

        Returns True if a copy was removed.  Deleting an item that was
        never inserted is dangerous in any fingerprint filter: if a
        *different* item with the same fingerprint sits in one of the two
        buckets, that copy is removed instead (creating a false negative
        for it).  Only delete items known to have been inserted.
        """
        fp, i1, i2 = self._locate(item)
        for bucket in (i1, i2):
            slots = self._buckets[bucket]
            for s in range(self.bucket_size):
                if slots[s] == fp:
                    slots[s] = 0
                    self._count -= 1
                    return True
        return False

    def count_copies(self, item) -> int:
        """Number of copies of ``item``'s fingerprint in its two buckets.

        Note this counts fingerprint collisions from other items too, so
        it is an upper bound on true copies inserted.
        """
        fp, i1, i2 = self._locate(item)
        return self._buckets[i1].count(fp) + (
            self._buckets[i2].count(fp) if i2 != i1 else 0)

    # -- introspection ------------------------------------------------------
    def __len__(self) -> int:
        return self._count

    @property
    def capacity_slots(self) -> int:
        return self.num_buckets * self.bucket_size

    @property
    def load_factor(self) -> float:
        return self._count / self.capacity_slots

    def theoretical_fpr(self) -> float:
        """Standard approximation: a lookup inspects 2*b fingerprints,
        each matching with probability ~2^-f (at high load)."""
        return min(1.0, 2 * self.bucket_size / (1 << self.fingerprint_bits))

    def stats(self) -> FilterStats:
        total_bits = self.capacity_slots * self.fingerprint_bits
        return FilterStats(
            capacity_slots=self.capacity_slots,
            count=self._count,
            load_factor=self.load_factor,
            num_buckets=self.num_buckets,
            bucket_size=self.bucket_size,
            fingerprint_bits=self.fingerprint_bits,
            bits_per_element=(total_bits / self._count
                              if self._count else float("inf")),
            bits_per_slot=float(self.fingerprint_bits),
            theoretical_fpr=self.theoretical_fpr(),
            total_kicks=self._total_kicks,
            failed_inserts=self._failed_inserts,
        )

    def bucket_occupancy_histogram(self) -> list[int]:
        """hist[k] = number of buckets holding exactly k fingerprints."""
        hist = [0] * (self.bucket_size + 1)
        for slots in self._buckets:
            hist[sum(1 for v in slots if v != 0)] += 1
        return hist

    # -- growth -------------------------------------------------------------
    @classmethod
    def rebuild(cls, items, capacity: int | None = None, **kwargs):
        """Build a (typically larger) filter from the original keys.

        Returns (filter, failed_items).  This is the only way to rehash a
        single layer, because fingerprints alone do not encode ``i1``.
        """
        items = list(items)
        cap = capacity if capacity is not None else max(16, int(len(items) / 0.85) + 1)
        filt = cls(capacity=cap, **kwargs)
        failed = [x for x in items if not filt.insert(x)]
        return filt, failed

    # -- equality / debug ---------------------------------------------------
    def _snapshot(self):
        return (self.num_buckets, self.bucket_size, self.fingerprint_bits,
                tuple(tuple(b) for b in self._buckets), self._count)

    def __eq__(self, other):
        return isinstance(other, CuckooFilter) and self._snapshot() == other._snapshot()

    def __repr__(self):
        return (f"CuckooFilter(buckets={self.num_buckets}, "
                f"bucket_size={self.bucket_size}, "
                f"fingerprint_bits={self.fingerprint_bits}, "
                f"count={self._count}, load={self.load_factor:.3f})")


class ScalableCuckooFilter:
    """Growth without keys: a stack of doubling cuckoo layers.

    Inserts go to the newest layer; when it refuses (full), a layer twice
    the size is appended.  Lookups and deletes scan layers newest-first.
    False-positive rate is roughly the sum over layers, so later layers
    use one extra fingerprint bit each (capped at 16) to keep the total
    bounded -- the standard scalable-filter trick.
    """

    def __init__(self, initial_capacity: int = 1024, bucket_size: int = 4,
                 fingerprint_bits: int = 12, max_kicks: int = 500,
                 seed: int = 0xC0FFEE):
        self.bucket_size = bucket_size
        self.base_fingerprint_bits = fingerprint_bits
        self.max_kicks = max_kicks
        self._seed = seed
        self._layers: list[CuckooFilter] = [self._new_layer(initial_capacity, 0)]

    def _new_layer(self, capacity: int, index: int) -> CuckooFilter:
        return CuckooFilter(
            capacity=capacity, bucket_size=self.bucket_size,
            fingerprint_bits=min(16, self.base_fingerprint_bits + index),
            max_kicks=self.max_kicks, seed=self._seed + index)

    @property
    def layers(self) -> list[CuckooFilter]:
        return list(self._layers)

    def insert(self, item) -> bool:
        if self._layers[-1].insert(item):
            return True
        nxt = self._new_layer(self._layers[-1].capacity_slots * 2,
                              len(self._layers))
        self._layers.append(nxt)
        return nxt.insert(item)

    def contains(self, item) -> bool:
        return any(layer.contains(item) for layer in self._layers)

    __contains__ = contains

    def delete(self, item) -> bool:
        for layer in reversed(self._layers):
            if layer.delete(item):
                return True
        return False

    def __len__(self) -> int:
        return sum(len(layer) for layer in self._layers)

    def theoretical_fpr(self) -> float:
        return min(1.0, sum(layer.theoretical_fpr() for layer in self._layers))

    def stats(self) -> dict:
        total_bits = sum(l.capacity_slots * l.fingerprint_bits
                         for l in self._layers)
        n = len(self)
        return {
            "layers": len(self._layers),
            "count": n,
            "capacity_slots": sum(l.capacity_slots for l in self._layers),
            "bits_per_element": total_bits / n if n else float("inf"),
            "theoretical_fpr": self.theoretical_fpr(),
            "layer_loads": [round(l.load_factor, 4) for l in self._layers],
        }

    def __repr__(self):
        return f"ScalableCuckooFilter(layers={len(self._layers)}, count={len(self)})"
