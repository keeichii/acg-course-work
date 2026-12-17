"""Проверки геометрии, выбора прибора и двух алгоритмов на искусственных изображениях."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from src.detector import Detection, clip_box, load_model, tachometer
from src.needle import hough_tip, measure, pca_axis
from src.preprocessing import hub, sharpness


class DetectionTests(unittest.TestCase):
    def test_borders_are_exclusive(self):
        self.assertEqual(clip_box((-1, -2, 100, 120), 100, 110), (0, 0, 100, 110))
        self.assertIsNone(clip_box((4, 1, 4, 8), 20, 20))
        self.assertIsNone(clip_box((30, 1, 39, 8), 20, 20))
        self.assertIsNone(clip_box((1, 1, float("nan"), 8), 20, 20))

    def test_select_tachometer_only(self):
        box = (0, 0, 120, 110)
        items = [
            Detection("speedometer", 0.99, box),
            Detection("tachometer", 0.7, box),
            Detection("tachometer", 0.81, box),
        ]
        self.assertIsNone(tachometer(items[:1]))
        self.assertEqual(tachometer(items).score, 0.81)

    def test_unverified_weights_rejected_before_loading(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "best.pt"
            path.write_bytes(b"not a checkpoint")
            with self.assertRaises(ValueError):
                load_model(path)


class NeedleTests(unittest.TestCase):
    def test_both_methods_return_direction_of_long_end(self):
        img = np.zeros((256, 256, 3), np.uint8)
        cv.line(img, (128, 128), (38, 38), (255, 255, 255), 6, cv.LINE_AA)
        for method in ("HL", "PCA"):
            needle = measure(img, (0, 0, 256, 256), (128, 128), method)
            self.assertIsNotNone(needle, method)
            self.assertLess(abs(needle.angle - 225), 4, method)
            self.assertEqual(needle.contour is not None, method == "PCA")
            self.assertEqual(needle.base is not None, method == "PCA")

    def test_blank_or_burned_out(self):
        for intensity in (0, 255):
            img = np.full((256, 256), intensity, np.uint8)
            self.assertEqual(sharpness(img), -1)
            self.assertIsNone(hub(img))
            for fn in (hough_tip, pca_axis):
                self.assertIsNone(fn(img, (128, 128)))

    def test_hub_offset(self):
        img = np.full((256, 256), 30, np.uint8)
        cv.circle(img, (122, 134), 20, 180, -1, cv.LINE_AA)
        np.testing.assert_allclose(hub(img), [122, 134], atol=2)
