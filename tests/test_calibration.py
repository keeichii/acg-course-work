"""Проверка двухточечной шкалы и преобразований углов."""

import math
import unittest

from src.calibration import Scale, direction, image_angle


class CalibrationTests(unittest.TestCase):
    def test_clockwise_wrap_and_endpoints(self):
        scale = Scale(135, 45, 0, 8000)
        self.assertEqual(scale.arc, 270)
        self.assertEqual(scale.value(135), 0)
        self.assertEqual(scale.value(45), 8000)
        self.assertEqual(scale.value(270), 4000)
        self.assertAlmostEqual(scale.value(0), 8000 * 225 / 270)
        self.assertIsNone(scale.value(60))
        self.assertIsNone(scale.value(134.99))

    def test_counterclockwise_with_nonzero_lower_bound(self):
        scale = Scale(20, 320, -10, 50, clockwise=False)
        self.assertAlmostEqual(scale.value(350), 20)
        self.assertEqual(scale.value(-40), 50)
        self.assertIsNone(scale.value(21))

    def test_direction_and_two_marks(self):
        center = (100, 100)
        self.assertEqual(direction(center, (100, 110)), 90)
        self.assertEqual(direction(center, (100, 90)), 270)
        scale = Scale.from_points(center, (0, 100), (100, 0), 0, 300)
        self.assertEqual(scale.value(225), 150)
        with self.assertRaises(ValueError):
            direction(center, center)

    def test_rectangular_crop(self):
        self.assertAlmostEqual(image_angle(45, 2, 1), 26.56505118)
        self.assertAlmostEqual(image_angle(225, 2, 1), 206.56505118)
        with self.assertRaises(ValueError):
            image_angle(10, 0, 10)

    def test_linear_scale_every_degree(self):
        for clockwise in (True, False):
            sign = 1 if clockwise else -1
            for origin in (0, 30, 135, 210, 359):
                scale = Scale(origin, origin + sign * 270, 200, 8300, clockwise)
                for delta in range(360):
                    value = scale.value((origin + sign * delta) % 360)
                    if delta <= 270:
                        self.assertAlmostEqual(value, 200 + delta * 30)
                    else:
                        self.assertIsNone(value)

    def test_explicit_tolerance_applies_only_at_ends(self):
        scale = Scale(150, 30, 0, 6000, tolerance=2)
        self.assertEqual(scale.value(148), 0)
        self.assertEqual(scale.value(32), 6000)
        self.assertAlmostEqual(scale.value(151), 25)
        self.assertIsNone(scale.value(32.01))

    def test_reject_invalid_calibration(self):
        for args in (
            (15, 375, 0, 1),
            (12, 15, 2, 1),
            (10, 100, 0, math.nan),
            (math.inf, 15, 0, 1),
            (10, 100, 0, 1, True, 46),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Scale(*args)
        self.assertIsNone(Scale(0, 90, 0, 1).value(math.nan))
