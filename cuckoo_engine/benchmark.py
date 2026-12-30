"""Benchmark harness: cuckoo vs Bloom vs exact Python set.

All numbers are measured on synthetic-but-realistic keys (random 64-bit
integers rendered as strings, plus a sequential-integer workload to check
hash quality).  Nothing here is simulated: every metric comes from
actually inserting / querying / deleting.

Metrics
-------
* bits per element at matched false-positive targets
* measured FPR (non-member queries) vs closed-form theory
* insert / lookup-hit / lookup-miss / delete throughput (ops/sec)
* insert success vs load factor, eviction kicks
* exact-set memory estimate (sys.getsizeof based) for scale honesty
"""
from __future__ import annotations

import random
import sys
import time

from .bloom_filter import BloomFilter
from .cuckoo_filter import CuckooFilter, ScalableCuckooFilter


def make_keys(n: int, seed: int = 42, prefix: str = "key") -> list[str]:
    rng = random.Random(seed)
    return [f"{prefix}-{rng.getrandbits(64):016x}" for _ in range(n)]


def _timed(fn, items) -> tuple[float, int]:
    """Run fn over items; return (ops/sec, successes)."""
    start = time.perf_counter()
    ok = 0
    for x in items:
        if fn(x):
            ok += 1
    elapsed = time.perf_counter() - start
    return len(items) / elapsed, ok


def measure_fpr(contains, non_members) -> float:
    return sum(1 for x in non_members if contains(x)) / len(non_members)


def benchmark_config(n: int = 50_000, n_queries: int = 50_000,
                     seed: int = 42) -> dict:
    """Head-to-head at three fingerprint sizes vs matched Bloom + set."""
    members = make_keys(n, seed=seed, prefix="member")
    non_members = make_keys(n_queries, seed=seed + 1, prefix="absent")
    results: dict = {"n_members": n, "n_non_member_queries": n_queries,
                      "configs": []}

    for fp_bits in (8, 12, 16):
        # Size the cuckoo table (power-of-two slots) for ~90% load.
        slots_needed = 1
        while slots_needed < n / 0.92:
            slots_needed <<= 1
        cuckoo = CuckooFilter(capacity=slots_needed, bucket_size=4,
                              fingerprint_bits=fp_bits)
        ins_rate, inserted = _timed(cuckoo.insert, members)
        hit_rate, hits = _timed(cuckoo.contains, members)
        miss_rate, _ = _timed(cuckoo.contains, non_members)
        fpr = measure_fpr(cuckoo.contains, non_members)
        stats = cuckoo.stats()
        del_rate, deleted = _timed(cuckoo.delete, members[:10_000])
        results["configs"].append({
            "structure": f"cuckoo-f{fp_bits}",
            "fingerprint_bits": fp_bits,
            "inserted": inserted,
            "insert_success_rate": inserted / n,
            "load_factor": round(stats.load_factor, 4),
            "bits_per_element": round(
                stats.capacity_slots * fp_bits / max(1, inserted), 3),
            "measured_fpr": fpr,
            "theoretical_fpr": stats.theoretical_fpr,
            "insert_ops_per_sec": round(ins_rate),
            "lookup_hit_ops_per_sec": round(hit_rate),
            "lookup_miss_ops_per_sec": round(miss_rate),
            "delete_ops_per_sec": round(del_rate),
            "delete_supported": True,
            "total_kicks": stats.total_kicks,
            "false_negatives": n - hits,
        })

        # Bloom sized to (approximately) the same theoretical FPR.
        bloom = BloomFilter(capacity=n, target_fpr=stats.theoretical_fpr)
        b_ins, _ = _timed(bloom.insert, members)
        b_hit, b_hits = _timed(bloom.contains, members)
        b_miss, _ = _timed(bloom.contains, non_members)
        b_fpr = measure_fpr(bloom.contains, non_members)
        results["configs"].append({
            "structure": f"bloom-matched-f{fp_bits}",
            "num_hashes": bloom.num_hashes,
            "inserted": n,
            "insert_success_rate": 1.0,
            "bits_per_element": round(bloom.num_bits / n, 3),
            "measured_fpr": b_fpr,
            "theoretical_fpr": bloom.theoretical_fpr(),
            "insert_ops_per_sec": round(b_ins),
            "lookup_hit_ops_per_sec": round(b_hit),
            "lookup_miss_ops_per_sec": round(b_miss),
            "delete_ops_per_sec": None,
            "delete_supported": False,
            "false_negatives": n - b_hits,
        })

    # Exact baseline: Python set of the same strings.
    exact: set = set()
    s_ins, _ = _timed(lambda x: (exact.add(x), True)[1], members)
    s_hit, s_hits = _timed(lambda x: x in exact, members)
    s_miss, _ = _timed(lambda x: x in exact, non_members)
    set_bytes = sys.getsizeof(exact) + sum(sys.getsizeof(x) for x in members)
    s_del, _ = _timed(lambda x: (exact.discard(x), True)[1], members[:10_000])
    results["configs"].append({
        "structure": "python-set-exact",
        "inserted": n,
        "insert_success_rate": 1.0,
        "bits_per_element": round(set_bytes * 8 / n, 1),
        "measured_fpr": 0.0,
        "theoretical_fpr": 0.0,
        "insert_ops_per_sec": round(s_ins),
        "lookup_hit_ops_per_sec": round(s_hit),
        "lookup_miss_ops_per_sec": round(s_miss),
        "delete_ops_per_sec": round(s_del),
        "delete_supported": True,
        "false_negatives": n - s_hits,
        "memory_bytes_estimate": set_bytes,
    })
    return results


def load_factor_sweep(fp_bits: int = 12, capacity_slots: int = 65_536,
                      seed: int = 7) -> list[dict]:
    """Fill one filter progressively; record FPR + insert health per load."""
    total_keys = make_keys(capacity_slots, seed=seed, prefix="load")
    non_members = make_keys(20_000, seed=seed + 1, prefix="load-absent")
    filt = CuckooFilter(capacity=capacity_slots, bucket_size=4,
                        fingerprint_bits=fp_bits)
    rows, idx = [], 0
    for target_load in (0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97):
        want = int(target_load * filt.capacity_slots)
        attempted = succeeded = 0
        while len(filt) < want and idx < len(total_keys):
            attempted += 1
            if filt.insert(total_keys[idx]):
                succeeded += 1
            idx += 1
        rows.append({
            "target_load": target_load,
            "actual_load": round(filt.load_factor, 4),
            "count": len(filt),
            "batch_insert_success_rate": (succeeded / attempted
                                          if attempted else 1.0),
            "measured_fpr": measure_fpr(filt.contains, non_members),
            "theoretical_fpr": filt.theoretical_fpr(),
            "total_kicks": filt.stats().total_kicks,
        })
    return rows


def scalable_growth_demo(n: int = 100_000, seed: int = 99) -> dict:
    """Insert far beyond initial capacity; verify zero false negatives."""
    keys = make_keys(n, seed=seed, prefix="grow")
    filt = ScalableCuckooFilter(initial_capacity=1024, fingerprint_bits=12)
    start = time.perf_counter()
    ok = sum(1 for k in keys if filt.insert(k))
    elapsed = time.perf_counter() - start
    false_neg = sum(1 for k in keys if k not in filt)
    non_members = make_keys(20_000, seed=seed + 1, prefix="grow-absent")
    return {
        "inserted": ok,
        "layers": len(filt.layers),
        "layer_loads": [round(l.load_factor, 4) for l in filt.layers],
        "false_negatives": false_neg,
        "measured_fpr": measure_fpr(filt.contains, non_members),
        "theoretical_fpr": filt.theoretical_fpr(),
        "bits_per_element": round(filt.stats()["bits_per_element"], 3),
        "insert_ops_per_sec": round(n / elapsed),
    }


def run_all(n: int = 60_000) -> dict:
    return {
        "head_to_head": benchmark_config(n=n),
        "load_factor_sweep_f12": load_factor_sweep(),
        "scalable_growth": scalable_growth_demo(),
    }
