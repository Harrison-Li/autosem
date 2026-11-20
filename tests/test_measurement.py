"""Known-mask measurement checks, not a segmentation model benchmark."""
import csv
import io
import math
import unittest

import numpy as np

from autosem.engine.measurement import describe_instances, filtered_labels, measurements_csv, summarize


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.zeros((8, 10), dtype=np.uint32)
        self.labels[1:3, 2:5] = 7
        self.labels[1:3, 5:8] = 70000  # Touches ID 7 but is a different instance.
        self.rows = describe_instances(self.labels, 8)

    def test_touching_noncontinuous_ids_are_separate(self):
        self.assertEqual([row["instance_id"] for row in self.rows], [7, 70000])
        self.assertEqual([row["area_px2"] for row in self.rows], [6, 6])
        self.assertEqual([row["centroid_x_px"] for row in self.rows], [3, 6])
        self.assertEqual([row["centroid_y_px"] for row in self.rows], [1.5, 1.5])
        self.assertAlmostEqual(self.rows[0]["equivalent_diameter_px"], math.sqrt(24 / math.pi))

    def test_no_calibration_uses_pixels(self):
        result = summarize(self.rows, set(), None, 10, 8)
        self.assertEqual((result["count"], result["unit"]), (2, "px"))
        self.assertAlmostEqual(result["coverage"], 12 / 80)
        self.assertNotIn("area_nm2", result["instances"][0])
        self.assertNotIn("equivalent_diameter_nm", result["instances"][0])

    def test_calibration_scales_length_linearly_area_quadratically(self):
        result = summarize(self.rows, set(), {"pixel_size_nm": 2.5}, 10, 8)
        for row in result["instances"]:
            self.assertAlmostEqual(row["area_nm2"], 37.5)
            self.assertAlmostEqual(row["equivalent_diameter_nm"], math.sqrt(24 / math.pi) * 2.5)
        self.assertEqual(result["unit"], "nm")
        self.assertNotIn("area_nm2", self.rows[0])

    def test_exclude_restore_updates_statistics_without_editing_native_mask(self):
        excluded = summarize(self.rows, {70000}, None, 10, 8)
        self.assertEqual((excluded["raw_count"], excluded["count"], excluded["excluded_count"]), (2, 1, 1))
        self.assertEqual(sum(excluded["histogram"]["counts"]), 1)
        self.assertAlmostEqual(excluded["coverage"], 6 / 80)
        filtered = filtered_labels(self.labels, {70000})
        self.assertEqual(set(np.unique(filtered)), {0, 7})
        self.assertEqual(set(np.unique(self.labels)), {0, 7, 70000})
        np.testing.assert_array_equal(filtered_labels(self.labels, set()), self.labels)
        self.assertEqual(summarize(self.rows, set(), None, 10, 8)["count"], 2)

    def test_crop_border_and_disconnected_parts_keep_original_ids(self):
        labels = np.zeros((10, 10), dtype=np.uint32)
        labels[5:8, 3:5] = 11
        labels[1, 1] = 11
        rows = describe_instances(labels, content_height=8)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["area_px2"], 7)
        self.assertTrue(rows[0]["touches_border"])
        self.assertEqual(len(rows[0]["polygons"]), 2)

    def test_empty_and_fully_excluded_scenes(self):
        self.assertEqual(describe_instances(np.zeros((8, 10), dtype=np.uint32), 8), [])
        for rows, excluded in (([], set()), (self.rows, {7, 70000})):
            result = summarize(rows, excluded, None, 10, 8)
            self.assertEqual(result["count"], 0)
            self.assertEqual(result["coverage"], 0)
            self.assertIsNone(result["median_diameter"])
            self.assertEqual(result["histogram"], {"counts": [], "edges": []})

    def test_csv_preserves_ids_units_and_explicit_exclusion_flags(self):
        result = summarize(self.rows, {70000}, {"pixel_size_nm": 2.5}, 10, 8)
        rows = list(csv.DictReader(io.StringIO(measurements_csv(result["instances"]).decode("utf-8-sig"))))
        self.assertEqual([row["instance_id"] for row in rows], ["7", "70000"])
        self.assertEqual([row["excluded"] for row in rows], ["False", "True"])
        self.assertEqual(float(rows[0]["area_nm2"]), 37.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
