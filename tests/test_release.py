"""Exercise the release without reading a dataset or loading a training checkpoint."""
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from reproduce import compute, scores, verify_sources  # noqa: E402


class PaperChecks(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(verify_sources(), 30)

    def test_four_tables(self):
        tables = compute()
        self.assertEqual(set(tables), {"Beauty", "Sports", "Toys", "ML-1M"})
        for name, scores_by_stage in tables.items():
            with self.subTest(domain=name):
                self.assertEqual(scores_by_stage.shape, (4, 4))
                self.assertTrue(np.isfinite(scores_by_stage).all())
                self.assertTrue(np.all((0 <= scores_by_stage) & (scores_by_stage <= 1)))
                self.assertTrue(np.all(scores_by_stage[:, :2] <= scores_by_stage[:, 2:]))

    def test_rank_cutoffs(self):
        hist = np.zeros(21, dtype=int)
        hist[[0, 4, 5, 19, 20]] = 1
        got = scores(hist)
        self.assertAlmostEqual(got[0], 0.4)
        self.assertAlmostEqual(got[1], (1 + 1/np.log2(6))/5)
        self.assertAlmostEqual(got[2], 0.8)
        self.assertAlmostEqual(got[3], (1 + 1/np.log2(6) + 1/np.log2(7) + 1/np.log2(21))/5)
        with self.assertRaises(ValueError):
            scores(np.zeros(21, dtype=int))

    def test_operators(self):
        # Separate processes prevent the original top-level imports from crossing domains.
        for name in ("beauty", "sports", "toys", "ml1m"):
            with self.subTest(domain=name):
                p = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "examples/inspect_variant.py"), name],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn("After KIC", p.stdout)


if __name__ == "__main__":
    unittest.main()
