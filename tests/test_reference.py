"""Independent CPU checks for inputs, training, ranking and inference."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kicrec.data import Prefixes, load, sports_assets, synthetic
from kicrec.model import RECIPES
from kicrec.train import rank_metrics


class ReferenceTests(unittest.TestCase):
    def test_chronological_splits(self):
        rows = [[1, 2, 3, 4, 5, 6]]
        prefixes = Prefixes(rows, "train", 2)
        self.assertEqual(len(prefixes), 3)
        self.assertEqual(prefixes[0][1].tolist(), [0, 1])
        for split, expected, y in (("train", [2, 3], 4), ("valid", [3, 4], 5), ("test", [4, 5], 6)):
            _, ids, target = Prefixes(rows, split, 2)[-1]
            self.assertEqual((ids.tolist(), target), (expected, y))

    def test_reject_reserved_ids(self):
        with TemporaryDirectory() as temp:
            seq, cat = Path(temp) / "seq.txt", Path(temp) / "catalog.json"
            cat.write_text(json.dumps({"item_count": 4}))
            for row in ("u 1 0 2 3", "u 2 3 5 4", "u 1 2 3 4\nu 1 2 3 4"):
                seq.write_text(row)
                with self.assertRaises(ValueError):
                    load(seq, cat)

    def test_transition_folds(self):
        class Graph:
            item_size = 6
            p_indices = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 1]])
        rows = [[1, 2, 3, 2, 1] for _ in range(12)]
        original = sports_assets(Graph(), rows)
        other = sports_assets(Graph(), [r[:-2] + [3, 4] for r in rows])
        for key in original:
            np.testing.assert_array_equal(original[key], other[key])
        # Change one user's training data. Their own fold is entirely excluded.
        rows[0][0:3] = [4, 4, 4]
        revised = sports_assets(Graph(), rows)
        f = original["folds"][0]
        np.testing.assert_array_equal(original["forecast"][f], revised["forecast"][f])
        self.assertFalse(np.array_equal(original["forecast"], revised["forecast"]))

    def test_ranking(self):
        result = rank_metrics([1, 5, 6, 20, 21])
        self.assertEqual(result["HR@5"], .4)
        self.assertEqual(result["HR@20"], .8)
        self.assertAlmostEqual(result["NDCG@20"], sum(1 / np.log2(i+1) for i in [1, 5, 6, 20]) / 5)

    def call_script(self, *args):
        p = subprocess.run([sys.executable, "-B", "-m", *map(str, args)], cwd=ROOT,
                           capture_output=True, text=True, timeout=180)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return [json.loads(row) for row in p.stdout.splitlines()]

    def test_train_restore_and_predict(self):
        for domain in RECIPES:
            with self.subTest(domain=domain), TemporaryDirectory() as temp:
                path = Path(temp) / "model.pt"
                records = self.call_script("kicrec.train", domain, "--demo", "--epochs", 2, "--output", path)
                self.assertTrue(records[-1]["demo"])
                self.assertEqual(set(records[-1]["test"]), {"HR@5", "NDCG@5", "HR@20", "NDCG@20"})
                val = [row["validation"]["NDCG@20"] for row in records[1:-1]]
                self.assertEqual(records[-1]["validation_selected_epoch"], 1 + int(np.argmax(val)))
                self.assertEqual("test_before_correction" in records[-1], domain == "sports")
                for row in records[1:-1]:
                    self.assertTrue(np.isfinite(list(row["loss"].values())).all())
                out = self.call_script("kicrec.predict", path, "--user-row", 0, "--items", 1, 2, 3)
                ids = out[0]["items"]
                self.assertEqual(len(set(ids)), 5)
                self.assertTrue(all(4 <= item <= 36 for item in ids))


if __name__ == "__main__":
    unittest.main()
