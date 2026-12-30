import unittest

from cuckoo_engine import (BloomFilter, CorruptDataError, CuckooFilter,
                           bloom_from_bytes, bloom_to_bytes,
                           cuckoo_from_bytes, cuckoo_to_bytes)


class TestBloom(unittest.TestCase):
    def test_no_false_negatives(self):
        b = BloomFilter(capacity=10000, target_fpr=0.01)
        for i in range(10000):
            b.insert(f"b-{i}")
        for i in range(10000):
            self.assertIn(f"b-{i}", b)

    def test_delete_unsupported(self):
        b = BloomFilter(capacity=100)
        b.insert("x")
        self.assertFalse(b.delete("x"))
        self.assertIn("x", b)

    def test_optimal_sizing_bits_per_element(self):
        # ~9.585 bits/elem for 1% FPR is the textbook optimum.
        b = BloomFilter(capacity=100000, target_fpr=0.01)
        self.assertAlmostEqual(b.num_bits / 100000, 9.585, delta=0.05)
        self.assertEqual(b.num_hashes, 7)

    def test_measured_fpr_near_target(self):
        b = BloomFilter(capacity=20000, target_fpr=0.01)
        for i in range(20000):
            b.insert(f"m-{i}")
        fp = sum(1 for i in range(20000) if f"a-{i}" in b) / 20000
        self.assertGreater(fp, 0.004)
        self.assertLess(fp, 0.02)

    def test_bad_capacity(self):
        with self.assertRaises(ValueError):
            BloomFilter(capacity=0)

    def test_bad_target_fpr(self):
        with self.assertRaises(ValueError):
            BloomFilter(target_fpr=1.5)

    def test_stats(self):
        b = BloomFilter(capacity=1000, target_fpr=0.01)
        for i in range(500):
            b.insert(i)
        s = b.stats()
        self.assertEqual(s.count, 500)
        self.assertGreater(s.fill_ratio, 0)
        self.assertLess(s.fill_ratio, 1)

    def test_theoretical_fpr_empty(self):
        self.assertEqual(BloomFilter(capacity=100).theoretical_fpr(), 0.0)

    def test_overfill_degrades_fpr_but_never_fails(self):
        b = BloomFilter(capacity=100, target_fpr=0.01)
        for i in range(5000):
            self.assertTrue(b.insert(f"over-{i}"))
        self.assertGreater(b.theoretical_fpr(), 0.5)


class TestCuckooSerialization(unittest.TestCase):
    def setUp(self):
        self.f = CuckooFilter(capacity=4096, fingerprint_bits=12)
        self.keys = [f"s-{i}" for i in range(3000)]
        for k in self.keys:
            self.f.insert(k)
        self.blob = cuckoo_to_bytes(self.f)

    def test_round_trip_equal(self):
        self.assertEqual(cuckoo_from_bytes(self.blob), self.f)

    def test_round_trip_membership(self):
        restored = cuckoo_from_bytes(self.blob)
        for k in self.keys:
            self.assertIn(k, restored)

    def test_round_trip_delete_after_restore(self):
        restored = cuckoo_from_bytes(self.blob)
        self.assertTrue(restored.delete(self.keys[0]))
        self.assertNotIn(self.keys[0], restored)

    def test_empty_round_trip(self):
        f = CuckooFilter(capacity=256, fingerprint_bits=8)
        self.assertEqual(cuckoo_from_bytes(cuckoo_to_bytes(f)), f)

    def test_various_fp_bits_round_trip(self):
        for bits in (4, 8, 12, 16):
            f = CuckooFilter(capacity=1024, fingerprint_bits=bits)
            for i in range(500):
                f.insert(f"v-{i}")
            self.assertEqual(cuckoo_from_bytes(cuckoo_to_bytes(f)), f)

    def test_single_byte_corruption_detected(self):
        for pos in (0, 10, len(self.blob) // 2, len(self.blob) - 5):
            bad = bytearray(self.blob)
            bad[pos] ^= 0xFF
            with self.assertRaises(CorruptDataError):
                cuckoo_from_bytes(bytes(bad))

    def test_crc_field_corruption_detected(self):
        bad = bytearray(self.blob)
        bad[-1] ^= 0x01
        with self.assertRaises(CorruptDataError):
            cuckoo_from_bytes(bytes(bad))

    def test_truncated_detected(self):
        with self.assertRaises(CorruptDataError):
            cuckoo_from_bytes(self.blob[:len(self.blob) // 2])

    def test_trailing_garbage_detected(self):
        with self.assertRaises(CorruptDataError):
            cuckoo_from_bytes(self.blob + b"junk")

    def test_empty_input_detected(self):
        with self.assertRaises(CorruptDataError):
            cuckoo_from_bytes(b"")

    def test_bloom_bytes_rejected_as_cuckoo(self):
        b = BloomFilter(capacity=1000)
        b.insert("x")
        with self.assertRaises(CorruptDataError):
            cuckoo_from_bytes(bloom_to_bytes(b))

    def test_serialised_size(self):
        # header 4+4+4+8=20 bytes + 4096 uint16 + 4 CRC
        self.assertEqual(len(self.blob), 20 + 4096 * 2 + 4)


class TestBloomSerialization(unittest.TestCase):
    def test_round_trip(self):
        b = BloomFilter(capacity=5000, target_fpr=0.005)
        for i in range(4000):
            b.insert(f"bb-{i}")
        restored = bloom_from_bytes(bloom_to_bytes(b))
        self.assertEqual(restored.num_bits, b.num_bits)
        self.assertEqual(restored.num_hashes, b.num_hashes)
        self.assertEqual(len(restored), 4000)
        for i in range(4000):
            self.assertIn(f"bb-{i}", restored)

    def test_corruption_detected(self):
        b = BloomFilter(capacity=1000)
        b.insert("x")
        blob = bytearray(bloom_to_bytes(b))
        blob[len(blob) // 2] ^= 0x10
        with self.assertRaises(CorruptDataError):
            bloom_from_bytes(bytes(blob))


if __name__ == "__main__":
    unittest.main()
