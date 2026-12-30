"""Command-line demo for the cuckoo filter engine.

Examples
--------
    python -m cuckoo_engine.cli demo
    python -m cuckoo_engine.cli check --capacity 100000 --fp-bits 12 \
        --items apple,banana,cherry --query banana,grape
    python -m cuckoo_engine.cli bench --n 20000
"""
from __future__ import annotations

import argparse
import json
import sys

from .benchmark import benchmark_config, make_keys, measure_fpr
from .bloom_filter import BloomFilter
from .cuckoo_filter import CuckooFilter, ScalableCuckooFilter
from .serialization import cuckoo_from_bytes, cuckoo_to_bytes


def cmd_demo(_args) -> int:
    print("=== Cuckoo filter demo (partial-key cuckoo hashing) ===")
    filt = CuckooFilter(capacity=10_000, fingerprint_bits=12)
    members = make_keys(9_000, seed=1, prefix="user")
    inserted = sum(1 for k in members if filt.insert(k))
    print(f"inserted {inserted}/9000  load={filt.load_factor:.3f}  "
          f"bits/elem={filt.stats().bits_per_element:.2f}")
    print(f"member lookup present : {members[0] in filt}")
    print(f"absent lookup present : {'user-does-not-exist' in filt} "
          f"(theory FPR {filt.theoretical_fpr():.4%})")
    print(f"delete member         : {filt.delete(members[0])} -> "
          f"present now: {members[0] in filt}")
    blob = cuckoo_to_bytes(filt)
    restored = cuckoo_from_bytes(blob)
    print(f"serialised {len(blob)} bytes, CRC32 round-trip equal: "
          f"{restored == filt}")
    grow = ScalableCuckooFilter(initial_capacity=128)
    for k in make_keys(20_000, seed=2, prefix="grow"):
        grow.insert(k)
    print(f"scalable filter: 20000 items in {len(grow.layers)} layers, "
          f"theory FPR {grow.theoretical_fpr():.4%}")
    return 0


def cmd_check(args) -> int:
    filt = CuckooFilter(capacity=args.capacity, fingerprint_bits=args.fp_bits)
    items = [x for x in args.items.split(",") if x]
    for item in items:
        print(f"insert {item!r}: {filt.insert(item)}")
    for q in [x for x in args.query.split(",") if x]:
        print(f"contains {q!r}: {q in filt}")
    s = filt.stats()
    print(f"count={s.count} load={s.load_factor:.3f} "
          f"bits/elem={s.bits_per_element:.2f} "
          f"theory_fpr={s.theoretical_fpr:.4%}")
    return 0


def cmd_bench(args) -> int:
    results = benchmark_config(n=args.n, n_queries=args.n)
    print(f"{'structure':<22} {'bits/elem':>9} {'FPR meas':>10} "
          f"{'FPR theory':>11} {'ins/s':>10} {'hit/s':>10} {'del/s':>10}")
    for c in results["configs"]:
        dele = f"{c['delete_ops_per_sec']:,}" if c["delete_ops_per_sec"] else "n/a"
        print(f"{c['structure']:<22} {c['bits_per_element']:>9} "
              f"{c['measured_fpr']:>10.5f} {c['theoretical_fpr']:>11.5f} "
              f"{c['insert_ops_per_sec']:>10,} "
              f"{c['lookup_hit_ops_per_sec']:>10,} {dele:>10}")
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="cuckoo-engine",
                                     description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="guided demo").set_defaults(fn=cmd_demo)
    p = sub.add_parser("check", help="insert/query explicit items")
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--fp-bits", type=int, default=12)
    p.add_argument("--items", default="")
    p.add_argument("--query", default="")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("bench", help="cuckoo vs Bloom vs set benchmark")
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_bench)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
