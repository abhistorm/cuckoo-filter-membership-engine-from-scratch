import random
import unittest

from cuckoo_engine import CuckooFilter, ScalableCuckooFilter
from cuckoo_engine.hashing import fingerprint_hash, hash64


class TestHashing(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(hash64("hello"), hash64("hello"))

    def test_type_tags_distinguish(self):
        self.assertNotEqual(hash64(1), hash64("1"))
        self.assertNotEqual(hash64(1), hash64(True))
        self.assertNotEqual(hash64(b"1"), hash64("1"))

    def test_unsupported_type(self):
        with self.assertRaises(TypeError):
            hash64({"a": 1})

    def test_alt_bucket_involution(self):
        f = CuckooFilter(capacity=4096)
        for item in range(500):
            fp, i1, i2 = f._locate(f"item-{item}")
            self.assertEqual(f._alt(i2, fp), i1)
            self.assertEqual(f._alt(i1, fp), i2)

    def test_fingerprint_nonzero(self):
        f = CuckooFilter(capacity=1024, fingerprint_bits=4)
        for i in range(2000):
            fp, _, _ = f._locate(i)
            self.assertGreaterEqual(fp, 1)
            self.assertLess(fp, 16)


class TestConstruction(unittest.TestCase):
    def test_bad_capacity(self):
        with self.assertRaises(ValueError):
            CuckooFilter(capacity=0)

    def test_bad_fingerprint_bits_low(self):
        with self.assertRaises(ValueError):
            CuckooFilter(fingerprint_bits=3)

    def test_bad_fingerprint_bits_high(self):
        with self.assertRaises(ValueError):
            CuckooFilter(fingerprint_bits=17)

    def test_bad_bucket_size(self):
        with self.assertRaises(ValueError):
            CuckooFilter(bucket_size=0)

    def test_bad_max_kicks(self):
        with self.assertRaises(ValueError):
            CuckooFilter(max_kicks=0)

    def test_buckets_power_of_two(self):
        f = CuckooFilter(capacity=1000, bucket_size=4)
        self.assertEqual(f.num_buckets & (f.num_buckets - 1), 0)
        self.assertGreaterEqual(f.capacity_slots, 1000)

    def test_empty_filter(self):
        f = CuckooFilter(capacity=128)
        self.assertEqual(len(f), 0)
        self.assertEqual(f.load_factor, 0.0)
        self.assertFalse(f.contains("nope"))


class TestInsertLookupDelete(unittest.TestCase):
    def setUp(self):
        self.f = CuckooFilter(capacity=4096, fingerprint_bits=12)
        self.keys = [f"key-{i}" for i in range(3000)]
        for k in self.keys:
            assert self.f.insert(k)

    def test_no_false_negatives(self):
        for k in self.keys:
            self.assertIn(k, self.f)

    def test_len_and_load(self):
        self.assertEqual(len(self.f), 3000)
        self.assertAlmostEqual(self.f.load_factor, 3000 / 4096, places=6)

    def test_delete_removes(self):
        self.assertTrue(self.f.delete(self.keys[0]))
        self.assertNotIn(self.keys[0], self.f)
        self.assertEqual(len(self.f), 2999)

    def test_delete_absent_returns_false(self):
        # A definitely-absent item with (almost surely) no fingerprint
        # collision in its buckets.
        for probe in (f"absent-{i}" for i in range(1000)):
            if probe not in self.f:
                self.assertFalse(self.f.delete(probe))
                break
        else:
            self.fail("no absent probe found")

    def test_delete_all_then_empty(self):
        for k in self.keys:
            self.assertTrue(self.f.delete(k))
        self.assertEqual(len(self.f), 0)
        for k in self.keys[:200]:
            self.assertNotIn(k, self.f)

    def test_mixed_types(self):
        f = CuckooFilter(capacity=1024)
        items = [1, "one", b"one", 1.5, (1, "a"), True]
        for x in items:
            self.assertTrue(f.insert(x))
        for x in items:
            self.assertIn(x, f)

    def test_sequential_int_keys(self):
        f = CuckooFilter(capacity=8192)
        for i in range(7000):
            self.assertTrue(f.insert(i))
        for i in range(7000):
            self.assertIn(i, f)

    def test_high_load_insert(self):
        f = CuckooFilter(capacity=16384, fingerprint_bits=12)
        ok = sum(1 for i in range(15000) if f.insert(f"hl-{i}"))
        self.assertGreaterEqual(ok / 15000, 0.99)
        self.assertGreater(f.load_factor, 0.88)


class TestDuplicatesCountingSemantics(unittest.TestCase):
    def test_duplicate_insert_delete_once_still_present(self):
        f = CuckooFilter(capacity=256)
        self.assertTrue(f.insert("dup"))
        self.assertTrue(f.insert("dup"))
        self.assertEqual(len(f), 2)
        self.assertTrue(f.delete("dup"))
        self.assertIn("dup", f)          # one copy remains (counting)
        self.assertTrue(f.delete("dup"))
        self.assertNotIn("dup", f)

    def test_count_copies(self):
        f = CuckooFilter(capacity=256)
        for _ in range(3):
            f.insert("triple")
        self.assertEqual(f.count_copies("triple"), 3)


class TestEvictionAndRollback(unittest.TestCase):
    def test_failed_insert_rolls_back_exactly(self):
        # Tiny table, fill it, then keep inserting until a failure occurs;
        # the table must be byte-identical before/after the failed insert
        # and every previously inserted item must still be found.
        f = CuckooFilter(capacity=64, bucket_size=4, fingerprint_bits=12,
                         max_kicks=50)
        inserted = []
        failure_seen = False
        for i in range(500):
            before = f._snapshot()
            if f.insert(f"fill-{i}"):
                inserted.append(f"fill-{i}")
            else:
                failure_seen = True
                self.assertEqual(f._snapshot(), before,
                                 "failed insert mutated the table")
                break
        self.assertTrue(failure_seen, "expected an insert failure in tiny table")
        for k in inserted:
            self.assertIn(k, f)
        self.assertEqual(len(f), len(inserted))

    def test_kicks_happen_at_high_load(self):
        f = CuckooFilter(capacity=4096)
        for i in range(3700):
            f.insert(f"kick-{i}")
        self.assertGreater(f.stats().total_kicks, 0)

    def test_failed_inserts_counted(self):
        f = CuckooFilter(capacity=32, bucket_size=2, max_kicks=20)
        for i in range(200):
            f.insert(f"x-{i}")
        self.assertGreater(f.stats().failed_inserts, 0)
        self.assertLessEqual(len(f), f.capacity_slots)


class TestFalsePositiveRate(unittest.TestCase):
    def _measure(self, fp_bits, n=20000, queries=20000):
        f = CuckooFilter(capacity=32768, fingerprint_bits=fp_bits)
        for i in range(n):
            f.insert(f"member-{i}")
        fp = sum(1 for i in range(queries) if f"absent-{i}" in f)
        return fp / queries, f.theoretical_fpr()

    def test_fpr_f12_within_sanity_bounds(self):
        measured, theory = self._measure(12)
        self.assertLess(measured, theory * 2.5)
        self.assertGreater(measured, theory * 0.2)

    def test_fpr_f8_higher_than_f16(self):
        m8, _ = self._measure(8)
        m16, _ = self._measure(16)
        self.assertGreater(m8, m16 * 10)

    def test_theoretical_fpr_formula(self):
        f = CuckooFilter(capacity=1024, bucket_size=4, fingerprint_bits=12)
        self.assertAlmostEqual(f.theoretical_fpr(), 8 / 4096)


class TestStatsAndRebuild(unittest.TestCase):
    def test_stats_fields(self):
        f = CuckooFilter(capacity=4096, fingerprint_bits=12)
        for i in range(1000):
            f.insert(i)
        s = f.stats()
        self.assertEqual(s.count, 1000)
        self.assertEqual(s.capacity_slots, 4096)
        self.assertAlmostEqual(s.bits_per_element, 4096 * 12 / 1000)

    def test_occupancy_histogram_sums(self):
        f = CuckooFilter(capacity=2048)
        for i in range(1500):
            f.insert(f"h-{i}")
        hist = f.bucket_occupancy_histogram()
        self.assertEqual(sum(hist), f.num_buckets)
        self.assertEqual(sum(k * v for k, v in enumerate(hist)), 1500)

    def test_rebuild_larger(self):
        keys = [f"r-{i}" for i in range(5000)]
        f, failed = CuckooFilter.rebuild(keys, capacity=8192)
        self.assertEqual(failed, [])
        for k in keys:
            self.assertIn(k, f)

    def test_repr(self):
        self.assertIn("CuckooFilter", repr(CuckooFilter(capacity=128)))

    def test_equality(self):
        a, b = CuckooFilter(capacity=512), CuckooFilter(capacity=512)
        for i in range(100):
            a.insert(i); b.insert(i)
        self.assertEqual(a, b)
        b.insert("extra")
        self.assertNotEqual(a, b)


class TestOracleAgainstSet(unittest.TestCase):
    def test_random_ops_no_false_negatives(self):
        """Property test: after any insert/delete sequence (deleting only
        known-present items, once each), every live item must be found."""
        rng = random.Random(1234)
        f = CuckooFilter(capacity=8192, fingerprint_bits=14)
        live: set = set()
        universe = [f"oracle-{i}" for i in range(4000)]
        for _ in range(20000):
            if rng.random() < 0.6 or not live:
                x = rng.choice(universe)
                if x not in live and f.insert(x):
                    live.add(x)
            else:
                x = rng.choice(sorted(live))
                self.assertTrue(f.delete(x))
                live.discard(x)
            if rng.random() < 0.02:
                for x in live:
                    self.assertIn(x, f)
        for x in live:
            self.assertIn(x, f)
        self.assertEqual(len(f), len(live))

    def test_delete_then_reinsert(self):
        f = CuckooFilter(capacity=1024)
        for cycle in range(50):
            self.assertTrue(f.insert("cycle"))
            self.assertIn("cycle", f)
            self.assertTrue(f.delete("cycle"))
            self.assertNotIn("cycle", f)


class TestScalable(unittest.TestCase):
    def test_grows_beyond_initial_capacity(self):
        f = ScalableCuckooFilter(initial_capacity=128, fingerprint_bits=12)
        keys = [f"grow-{i}" for i in range(20000)]
        for k in keys:
            self.assertTrue(f.insert(k))
        self.assertGreater(len(f.layers), 1)
        for k in keys:
            self.assertIn(k, f)
        self.assertEqual(len(f), 20000)

    def test_scalable_delete(self):
        f = ScalableCuckooFilter(initial_capacity=128)
        keys = [f"sd-{i}" for i in range(5000)]
        for k in keys:
            f.insert(k)
        for k in keys[:2500]:
            self.assertTrue(f.delete(k))
        for k in keys[2500:]:
            self.assertIn(k, f)

    def test_scalable_stats(self):
        f = ScalableCuckooFilter(initial_capacity=256)
        for i in range(3000):
            f.insert(i)
        s = f.stats()
        self.assertEqual(s["count"], 3000)
        self.assertGreater(s["bits_per_element"], 0)
        self.assertLess(s["theoretical_fpr"], 0.01)

    def test_layer_fingerprint_bits_increase(self):
        f = ScalableCuckooFilter(initial_capacity=64, fingerprint_bits=10)
        for i in range(5000):
            f.insert(f"lb-{i}")
        bits = [layer.fingerprint_bits for layer in f.layers]
        self.assertEqual(bits, sorted(bits))
        self.assertGreater(bits[-1], bits[0])


if __name__ == "__main__":
    unittest.main()
