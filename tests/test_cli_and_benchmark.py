import io
import unittest
from contextlib import redirect_stdout

from cuckoo_engine import cli
from cuckoo_engine.benchmark import (benchmark_config, load_factor_sweep,
                                     make_keys, scalable_growth_demo)


class TestCLI(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(argv)
        return rc, buf.getvalue()

    def test_demo(self):
        rc, out = self._run(["demo"])
        self.assertEqual(rc, 0)
        self.assertIn("Cuckoo filter demo", out)
        self.assertIn("CRC32 round-trip equal: True", out)

    def test_check(self):
        rc, out = self._run(["check", "--capacity", "1024",
                             "--items", "apple,banana",
                             "--query", "banana,grape"])
        self.assertEqual(rc, 0)
        self.assertIn("contains 'banana': True", out)
        self.assertIn("contains 'grape': False", out)

    def test_bench_small(self):
        rc, out = self._run(["bench", "--n", "2000"])
        self.assertEqual(rc, 0)
        self.assertIn("cuckoo-f12", out)
        self.assertIn("python-set-exact", out)


class TestBenchmarkHarness(unittest.TestCase):
    def test_make_keys_deterministic_and_unique(self):
        a, b = make_keys(1000, seed=5), make_keys(1000, seed=5)
        self.assertEqual(a, b)
        self.assertGreater(len(set(a)), 990)

    def test_benchmark_config_structure(self):
        r = benchmark_config(n=4000, n_queries=4000)
        names = [c["structure"] for c in r["configs"]]
        self.assertIn("cuckoo-f12", names)
        self.assertIn("bloom-matched-f12", names)
        self.assertIn("python-set-exact", names)
        for c in r["configs"]:
            self.assertEqual(c["false_negatives"], 0)
            self.assertGreater(c["bits_per_element"], 0)
            self.assertGreater(c["insert_ops_per_sec"], 0)

    def test_bloom_delete_unsupported_in_benchmark(self):
        r = benchmark_config(n=2000, n_queries=2000)
        bloom = [c for c in r["configs"] if c["structure"].startswith("bloom")]
        self.assertTrue(all(not c["delete_supported"] for c in bloom))

    def test_load_factor_sweep_monotonic_load(self):
        rows = load_factor_sweep(capacity_slots=8192)
        loads = [r["actual_load"] for r in rows]
        self.assertEqual(loads, sorted(loads))
        self.assertGreater(loads[-1], 0.9)
        for r in rows:
            self.assertLess(r["measured_fpr"], 0.01)

    def test_scalable_growth_demo(self):
        r = scalable_growth_demo(n=20000)
        self.assertEqual(r["inserted"], 20000)
        self.assertEqual(r["false_negatives"], 0)
        self.assertGreater(r["layers"], 1)


if __name__ == "__main__":
    unittest.main()
