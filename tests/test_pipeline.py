import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image

from mri_seg.data import discover_pairs, patient_id, patient_split, load_pair
from mri_seg.metrics import mask_counts, scores, Evaluation
from mri_seg.demo import phantom, overlay


def make_fixture(root, patients=8, slices=2):
    """Invented images with TCGA-style identifiers solely to test code paths."""
    root = Path(root)
    rgb, mask = phantom(32)
    for i in range(patients):
        for j in range(slices):
            # Same participant, distinct acquisitions. Both must stay in one partition.
            name = f"TCGA_ZZ_{i:04d}_2000010{j+1}_1"
            folder = root / name
            folder.mkdir(parents=True)
            Image.fromarray((rgb * 255).astype(np.uint8)).save(folder / f"{name}.tif")
            Image.fromarray((mask * 255).astype(np.uint8)).save(folder / f"{name}_mask.tif")


class DataTest(unittest.TestCase):
    def test_patient_identity_across_acquisition(self):
        self.assertEqual(patient_id("TCGA_ZZ_0001_20000101_14.tif"), "TCGA-ZZ-0001")
        self.assertEqual(patient_id("tcga-zz-0001_20000202_1.tif"), "TCGA-ZZ-0001")
        with self.assertRaises(ValueError):
            patient_id("unknown_123.tif")

    def test_disjoint_and_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fixture(tmp)
            pairs = discover_pairs(Path(tmp))
            self.assertEqual(len(pairs), 16)
            splits = patient_split(pairs, seed=3)
            self.assertEqual(splits, patient_split(pairs, seed=3))
            ids = [set(p.patient for p in rows) for rows in splits.values()]
            self.assertTrue(all(ids[i].isdisjoint(ids[j]) for i in range(3) for j in range(i+1, 3)))
            self.assertEqual(sum(map(len, splits.values())), 16)
            self.assertTrue(all(rows for rows in splits.values()))
            x, y = load_pair(pairs[0], 64)
            self.assertEqual(x.shape, (64, 64, 3))
            self.assertEqual(y.shape, (64, 64, 1))
            self.assertGreater(x.max(), 0)
            self.assertLessEqual(x.max(), 1)
            self.assertEqual(set(np.unique(y)), {0.0, 1.0})

    def test_duplicate_dataset_tree_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fixture(Path(tmp) / "a")
            make_fixture(Path(tmp) / "b")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                discover_pairs(Path(tmp))


class MetricsTest(unittest.TestCase):
    def test_known_overlap(self):
        c = mask_counts([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(scores(c), {"dice": .5, "iou": 1/3})
        self.assertEqual(scores((0, 0, 0)), {"dice": 1., "iou": 1.})
        self.assertEqual(scores((0, 3, 0)), {"dice": 0., "iou": 0.})

    def test_patient_macro_and_positive_slices(self):
        ev = Evaluation()
        ev.add("p1", [1, 1], [1, 1])
        ev.add("p1", [0, 0], [1, 0])
        ev.add("p2", [1, 0], [0, 0])
        r = ev.result()
        self.assertAlmostEqual(r["patient_macro"]["dice"], .4)
        self.assertEqual(r["slice_macro_positive_ground_truth_only"]["dice"], .5)
        self.assertEqual(r["negative_slice_false_positive_rate"], 1)
        self.assertEqual(r["participants"], 2)
        self.assertEqual(r["slices"], 3)


class DemoTest(unittest.TestCase):
    def test_generated_phantom(self):
        x, y = phantom()
        self.assertEqual(x.shape, (128, 128, 3))
        self.assertEqual(y.shape, (128, 128))
        mixed = overlay(x, y)
        np.testing.assert_array_equal(mixed[~y], x[~y])
        self.assertTrue(np.any(mixed[y] != x[y]))
        self.assertTrue(np.isfinite(mixed).all())


if __name__ == "__main__":
    unittest.main()
