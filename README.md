# Cuckoo Filter Membership Engine (from scratch)

A bucketised **cuckoo filter** with **partial-key cuckoo hashing**,
implemented from scratch in pure Python (stdlib-only core), with a
from-scratch **Bloom filter** baseline and an exact **Python `set`**
baseline benchmarked head-to-head on memory, false-positive rate (FPR),
throughput and deletion support.

Reference: Fan, Andersen, Kaminsky & Mitzenmacher, *"Cuckoo Filter:
Practically Better Than Bloom"*, ACM CoNEXT 2014.

## Why a cuckoo filter?

A Bloom filter answers "have I seen this?" in ~10 bits per element but
**cannot delete**. A cuckoo filter stores short *fingerprints* in a
hash table with two candidate buckets per item, so it supports
**insert, lookup and delete**, and at low false-positive rates it uses
fewer bits per element than Bloom. The price: inserts can fail when the
table is nearly full (handled here with rollback, never silent loss),
and the implementation is more intricate.

## How it works

```
item ──hash64──► high bits ──► fingerprint f (non-zero, configurable 4–16 bits)
            └──► low bits ───► bucket i1
                               bucket i2 = i1 XOR hash(f)     ◄─ partial-key trick
```

* Table = power-of-two buckets × 4 slots. Each slot holds one fingerprint.
* **Insert**: try `i1`, then `i2`. If both are full, evict a random
  resident fingerprint and relocate it to *its* alternate bucket —
  computable from the fingerprint alone, no original key needed —
  repeating up to `max_kicks` (default 500) times.
* **Rollback**: if eviction fails, every swap is replayed in reverse, so
  a failed insert leaves the table byte-for-byte unchanged. Previously
  inserted items are never lost (zero false negatives, property-tested).
* **Lookup**: check the 8 fingerprints in `i1` and `i2`. Theoretical FPR
  ≈ `2b / 2^f` (b = bucket size, f = fingerprint bits) at high load.
* **Delete**: remove one copy of the fingerprint from `i1`/`i2`.
* **Counting semantics**: inserting the same item twice stores two
  fingerprints; one delete removes one copy. (Multiset semantics —
  documented in code; differs from `set`.)
* **Growth**: a fingerprint table cannot be rehashed without the keys
  (`i1` is not recoverable from a fingerprint), so growth is provided as
  `ScalableCuckooFilter` (doubling layers, +1 fingerprint bit per layer)
  and `CuckooFilter.rebuild(items)` when keys are available.
* **Serialisation**: compact binary format with a CRC32 trailer;
  corruption, truncation and trailing garbage are all detected.
* Hashing is deterministic across processes (FNV-1a + SplitMix64
  finaliser) — unlike `hash()`, so serialised filters stay valid.

## Benchmark results (measured, `results.json`)

60,000 members inserted, 50,000 non-member queries per configuration,
cuckoo load factor 0.916. Keys are synthetic random strings; every
number below is from an actual run (`python scripts/run_benchmark.py`),
on a shared machine, so throughput has run-to-run variance.

| Structure | Bits/elem | FPR measured | FPR theory | Insert ops/s | Lookup-hit ops/s | Delete ops/s | Delete? |
|---|---:|---:|---:|---:|---:|---:|:--:|
| cuckoo f=8 | 8.738 | 2.932% | 3.125% | 139,914 | 161,765 | 72,615 | ✅ |
| Bloom (matched f=8) | **7.213** | 3.132% | 3.125% | 103,326 | 105,547 | — | ❌ |
| cuckoo f=12 | 13.107 | **0.192%** | 0.195% | 53,353 | 74,623 | 103,495 | ✅ |
| Bloom (matched f=12) | **12.984** | 0.210% | 0.195% | 79,110 | 96,683 | — | ❌ |
| cuckoo f=16 | **17.476** | 0.016% | 0.012% | 96,535 | 70,261 | 52,729 | ✅ |
| Bloom (matched f=16) | 18.755 | **0.008%** | 0.012% | 49,758 | 37,847 | — | ❌ |
| Python `set` (exact) | 791.6 | 0% | 0% | 4,546,868 | 10,313,104 | 3,769,684 | ✅ |

Honest reading of the table:

* **Memory**: Bloom wins at high FPR targets (7.21 vs 8.74 bits/elem at
  ~3%), the two are near-tied at ~0.2% (12.98 vs 13.11), and cuckoo
  wins at low FPR (17.48 vs 18.76 bits/elem at ~0.01%) — exactly the
  crossover the paper predicts. Both are ~45–110× smaller than an exact
  Python set of the same strings (791.6 bits/elem, 5.94 MB estimated).
* **FPR**: measured tracks theory closely in every configuration
  (e.g. f=12: 0.192% measured vs 0.195% theory).
* **Throughput**: pure-Python loops lose badly to the C-implemented
  `set` (roughly 30–85× slower). Between the two filters it is mixed
  and noise-sensitive; Bloom's k hash probes cost more as k grows
  (k=13 at the f=16 target), while cuckoo always checks exactly
  2 buckets. This is a correctness/clarity implementation, not a
  speed record — a C/NumPy version would change the picture.
* **Deletion** is the decisive functional difference: cuckoo and set
  support it, Bloom cannot.
* Zero false negatives in every configuration (60,000/60,000 members
  found), and 100% insert success at 91.6% load.

### Load-factor sweep (f=12, 65,536 slots)

| Load | Measured FPR | Batch insert success | Cumulative eviction kicks |
|---:|---:|---:|---:|
| 0.30 | 0.055% | 100% | 5 |
| 0.50 | 0.100% | 100% | 138 |
| 0.70 | 0.130% | 100% | 1,786 |
| 0.85 | 0.165% | 100% | 10,039 |
| 0.90 | 0.165% | 100% | 20,152 |
| 0.95 | 0.170% | 100% | 55,826 |
| 0.97 | 0.175% | 99.32% | 138,449 |

FPR rises with load toward the 0.195% full-bucket theory bound (a
lookup only false-positives on fingerprints actually present), inserts
stay at 100% success through 95% load, and eviction work grows sharply
past ~90% — the practical operating ceiling.

### Scalable growth

Inserting 100,000 items into a `ScalableCuckooFilter` starting at
1,024 capacity: 7 layers, 0 false negatives, measured FPR 0.36%
(theory 0.40%), 20.54 bits/elem. The layered design trades extra memory
(old layers stay ~97% full but the newest is partly empty, and later
layers carry wider fingerprints) for key-free growth.

![Bits per element](docs/images/bits_per_element.png)
![Throughput](docs/images/throughput.png)
![FPR vs load factor](docs/images/fpr_vs_load_factor.png)
![FPR theory vs measured](docs/images/fpr_theory_vs_measured.png)

## Usage

```python
from cuckoo_engine import CuckooFilter, ScalableCuckooFilter
from cuckoo_engine import cuckoo_to_bytes, cuckoo_from_bytes

filt = CuckooFilter(capacity=100_000, fingerprint_bits=12)
filt.insert("user-42")          # True
"user-42" in filt               # True
"user-99" in filt               # False (with ~0.2% false-positive chance)
filt.delete("user-42")          # True -- Bloom filters can't do this
blob = cuckoo_to_bytes(filt)    # CRC32-protected bytes
filt2 = cuckoo_from_bytes(blob) # identical filter

grow = ScalableCuckooFilter(initial_capacity=1024)  # grows in layers
```

CLI:

```bash
python -m cuckoo_engine.cli demo
python -m cuckoo_engine.cli check --capacity 100000 --fp-bits 12 \
    --items apple,banana,cherry --query banana,grape
python -m cuckoo_engine.cli bench --n 60000
```

## Project structure

```
cuckoo_engine/
  hashing.py        FNV-1a + SplitMix64, fingerprints, partial-key hash
  cuckoo_filter.py  bucketised cuckoo filter + scalable layered variant
  bloom_filter.py   Bloom baseline (optimal sizing, double hashing)
  serialization.py  binary formats with CRC32 integrity
  benchmark.py      cuckoo vs Bloom vs set harness, load sweep, growth
  cli.py            demo / check / bench commands
scripts/run_benchmark.py   writes results.json + docs/images/*.png
tests/                     70 unittest tests
results.json               exact measured benchmark output
```

## Tests

```bash
python -m unittest discover -s tests -v   # 70 tests, all passing
```

Coverage includes: insert/lookup/delete, duplicate (counting) semantics,
eviction-failure rollback byte-equality, a 20,000-operation random
oracle property test against a Python set (no false negatives, exact
length tracking), FPR sanity bounds vs theory, serialisation round-trips
and CRC corruption/truncation detection, scalable growth, Bloom
optimal-sizing checks, and CLI commands.

## Limitations

* Pure Python: ~50k–160k ops/s vs ~10M for a C `set`. Use for learning,
  prototyping, or memory-constrained membership where Python overhead is
  acceptable — not as a drop-in for a native filter.
* Deleting an item that was never inserted can remove a colliding
  fingerprint and create a false negative for another item (inherent to
  fingerprint filters). Only delete known-inserted items.
* Single-layer tables cannot be resized without the original keys;
  use the scalable layered filter or rebuild.
* Fingerprint 0 is remapped to 1 (0 marks empty slots), merging two
  fingerprint values — a negligible 2^-f FPR effect.
* CRC32 detects corruption, not tampering (it is not a MAC).
* Benchmark keys are synthetic random strings; throughput was measured
  on a shared machine and varies between runs.

## License

MIT — see [LICENSE](LICENSE).
