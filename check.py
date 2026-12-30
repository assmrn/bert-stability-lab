"""Regression checks, including explanation and symmetry accounting."""

import csv
import json
import unittest
from pathlib import Path
import numpy as np
from explain import align, compare, exact_shap, fuzzy
from review import recommendations


class Checks(unittest.TestCase):
    def test_move(self):
        a, b, order = align("Delhi to Mumbai", [1, 2], {}, [2, 0, 1])
        self.assertEqual([b[i] for i in np.argsort(order)], a)
        values = np.array([0.5, 0.25, -0.05])
        shuffled = values[order]
        self.assertEqual(compare(values, shuffled[np.argsort(order)])["overlap"], 1.0)
        self.assertLess(compare(values, shuffled)["overlap"], 0.9)
        self.assertAlmostEqual(compare(values, -values)["overlap"], 0.0)
        self.assertIsNone(compare(values, np.zeros(3))["overlap"])

    def test_shapley(self):
        np.testing.assert_allclose(exact_shap([0.0, 0.1, 0.3, 0.6], 2), [0.2, 0.4])

    def test_evidence(self):
        self.assertEqual(recommendations(4, 4, "changed"), "reject")
        self.assertEqual(recommendations(4, 4, "same"), "accept")
        self.assertEqual(recommendations(4, 2, "same"), "review")
        self.assertEqual(fuzzy(0.97, 0.91)["decision"], "stable")
        self.assertEqual(fuzzy(0.97, 0.2)["decision"], "uncertain")

    def test_records(self):
        root = Path("results/pilot_final")
        with (root / "edits.csv").open() as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), 16)
        for row in cases:
            self.assertLess(float(row["ig_error"]), 0.01)
            if row["dataset"] == "paws":
                self.assertEqual(row["tree_overlap"], "")
        with (root / "symmetry.csv").open() as f:
            predictions = list(csv.DictReader(f))
        with (root / "swap_ig.csv").open() as f:
            ig = list(csv.DictReader(f))
        self.assertEqual(len(predictions), 1000)
        self.assertEqual(len(ig), 1000)
        summary = json.loads((root / "symmetry.json").read_text())
        for p, r in zip(predictions, ig):
            self.assertEqual((p["dataset"], p["row"]), (r["dataset"], r["row"]))
            self.assertEqual(
                int(r["same_label"]),
                int((float(p["p_ab"]) >= 0.5) == (float(p["p_ba"]) >= 0.5)),
            )
        for ds in ["qqp", "paws"]:
            rows = [r for r in ig if r["dataset"] == ds]
            self.assertEqual(
                sum(r["same_label"] == "0" for r in rows), summary[ds]["flips"]
            )


if __name__ == "__main__":
    unittest.main()
