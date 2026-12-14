"""基础回归用例，仅依赖标准库 unittest 和两个运行库。"""

import unittest

import cv2
import numpy as np

from baseline import detect_skew_angle, rotate_image
from candidate import correction, fold_angle, weighted_median
from evaluate import measure
from samples import cases, synthesize


class TestDeskew(unittest.TestCase):
    def test_blank(self):
        self.assertEqual(correction(np.full((350, 300), 255, np.uint8)), 0)

    def test_tiny(self):
        self.assertEqual(correction(np.zeros((8, 8), np.uint8)), 0)

    def test_wrong_type(self):
        with self.assertRaises(ValueError):
            correction(np.ones((35, 35), np.float32))

    def test_wrong_channels(self):
        with self.assertRaises(ValueError):
            correction(np.zeros((70, 70, 3), np.uint8))

    def test_fold(self):
        self.assertTrue(
            np.allclose(fold_angle(np.array([89, 91, -88, 180, -3])), [-1, 1, 2, 0, -3])
        )

    def test_weighted_angle(self):
        self.assertEqual(
            weighted_median(np.array([-5.0, 15.0, 16.0]), np.array([9.0, 1.0, 2.0])), -5.0
        )

    def test_generated_input_repeats(self):
        self.assertTrue(np.array_equal(synthesize("faded", 370, 2), synthesize("faded", 370, 2)))

    def test_independent_seeds(self):
        seeds = lambda split: {s for k, s, a in cases(split)}
        self.assertTrue(seeds("test").isdisjoint(seeds("dev")))

    def test_counterclockwise(self):
        self.assertAlmostEqual(correction(synthesize("form", 70, 7)), -7, delta=1.0)

    def test_clockwise(self):
        self.assertAlmostEqual(correction(synthesize("form", 70, -7)), 7, delta=1.0)

    def test_small_receipt(self):
        page = synthesize("receipt", 170, 7)
        self.assertTrue(measure(page, 7)["revised_pass"])

    def test_low_contrast(self):
        page = synthesize("faded", 370, 4)
        self.assertTrue(measure(page, 4)["revised_pass"])

    def test_canvas(self):
        page = synthesize("form", 70, 11)
        fixed = rotate_image(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), correction(page))
        self.assertTrue(fixed.shape[1] >= page.shape[1] and fixed.shape[0] >= page.shape[0])
        self.assertLessEqual(abs(detect_skew_angle(cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY))), 1.01)


if __name__ == "__main__":
    unittest.main()
