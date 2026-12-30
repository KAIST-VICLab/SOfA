import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocess"))

from audit_ntu_xview import audit


class CheckSplit(unittest.TestCase):
    def setUp(self):
        names = np.array(["S002C001P001R001A001", "S001C001P001R001A001",
                          "S001C001P002R001A001", "S002C001P003R001A001"])
        self.a = dict(names=names.copy(), valid=np.ones(4, bool), train_xview=np.zeros(4, bool),
                      pretraining=np.array([True, False, False, False]),
                      train_xsub=np.array([True, True, True, False]))
        self.b = {k: v.copy() for k, v in self.a.items() if k != "train_xview"}
        self.b["train_xset"] = np.array([True, False, False, True])

    def test_groups(self):
        r, rows = audit(self.a, self.b)
        self.assertEqual(len(rows), 3)
        self.assertEqual(r["shared_setup_action_cells"], 1)
        self.assertEqual(r["clips_in_shared_cells"], 2)
        self.assertEqual(r["xsub_train_but_performer_absent"], 1)
        self.assertEqual(r["exact_id_overlap"], 0)

    def test_equal_count_swap(self):
        self.a["pretraining"][:2] = [False, True]
        with self.assertRaisesRegex(ValueError, "differs for 2 IDs"):
            audit(self.a, self.b)

    def test_duplicate(self):
        self.b["names"][0] = self.b["names"][1]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(self.a, self.b)

    def test_wrong_id(self):
        self.b["names"][3] = "S002C001P008R001A001"
        with self.assertRaisesRegex(ValueError, "missing"):
            audit(self.a, self.b)

    def test_bad_camera_mask(self):
        self.a["train_xview"][1] = True
        with self.assertRaisesRegex(ValueError, "camera"):
            audit(self.a, self.b)

    def test_bad_intersection(self):
        self.b["pretraining"][1] = True
        with self.assertRaisesRegex(ValueError, "X-Sub"):
            audit(self.a, self.b)

    def test_bad_setup_mask(self):
        self.b["train_xset"][1] = True
        with self.assertRaisesRegex(ValueError, "X-Set"):
            audit(self.a, self.b)

    def test_bad_subject_mask(self):
        self.a["train_xsub"][2] = False
        with self.assertRaisesRegex(ValueError, "X-Sub"):
            audit(self.a, self.b)

    def test_missing_field(self):
        del self.a["valid"]
        with self.assertRaisesRegex(ValueError, "Missing field"):
            audit(self.a, self.b)

    def test_malformed_id(self):
        self.a["names"][0] = "S002C001P000R001A001"
        with self.assertRaisesRegex(ValueError, "Malformed"):
            audit(self.a, self.b)

    def test_validity(self):
        self.b["valid"][0] = False
        r, _ = audit(self.a, self.b)
        self.assertEqual(r["excluded_but_not_valid_pretraining"], 1)
        self.assertEqual(r["groups"]["performer_0_setup_0"], 3)

    def test_order_independent(self):
        self.assertEqual(audit(self.a, self.b), audit(self.a, {k:v[::-1] for k,v in self.b.items()}))

    def test_bad_mask_type(self):
        self.a["train_xsub"] = np.ones(4, int)
        with self.assertRaisesRegex(ValueError, "Invalid mask"):
            audit(self.a, self.b)


if __name__ == "__main__":
    unittest.main()
