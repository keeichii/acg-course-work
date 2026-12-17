"""Проверки интерактивной калибровки и сохранности исходных пикселей."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import cv2 as cv
import numpy as np

from src.app import menu, parse
from src.config import Settings
from src.initialization import Frame
from src.tracking import Pose
from src.video import Reader
from src.visualization import Viewer, annotate, gauge_view, info_panel, select_scale
from tests.test_tracking import BOX, dial, fake_detector


class ViewTests(unittest.TestCase):
    def test_interactive_questions_and_default_algorithm(self):
        with patch("builtins.input", side_effect=["", "", "6000"]) as ask:
            args = parse(menu())
        self.assertEqual(ask.call_count, 3)
        self.assertEqual((args.method, args.calibrate), ("HL", [0, 6000]))
        self.assertTrue(args.show)
        self.assertFalse(args.annotate)
        with patch("builtins.input", side_effect=["video", str(args.input), "p", ""]):
            video = parse(menu())
        self.assertEqual(video.input, args.input)
        self.assertEqual(video.method, "PCA")
        self.assertIsNone(video.calibrate)

    def test_drawing_and_pause_no_extra_frames(self):
        cfg = Settings()
        image = dial()
        saved = image.copy()
        reading = Reader(cfg, fake_detector).read(Frame(0, image), still=True)
        self.assertEqual(annotate(reading).shape, saved.shape)
        with (
            patch.multiple(
                cv,
                getWindowProperty=lambda *a: 1,
                destroyWindow=lambda *a: None,
            ),
            patch.object(cv, "waitKey", side_effect=[32, -1, 32, 27]),
            patch.object(cv, "imshow") as displayed,
        ):
            viewer = Viewer(cfg.method, False)
            self.assertTrue(viewer.show(reading))
            self.assertFalse(viewer.paused)
            self.assertFalse(viewer.show(reading))
            self.assertEqual(displayed.call_count, 2)
            for call in displayed.call_args_list:
                title, screen = call.args
                self.assertEqual(title, "Tachometer UI (video) | needle=HL")
                self.assertEqual(screen.shape, (256, 776, 3))
            viewer.close()
        np.testing.assert_array_equal(image, saved)

    def test_photo_uses_original_window(self):
        reading = Reader(Settings(), fake_detector).read(Frame(0, dial()), still=True)
        with (
            patch.object(cv, "waitKey", return_value=13),
            patch.object(cv, "getWindowProperty", return_value=1),
            patch.object(cv, "imshow") as displayed,
        ):
            self.assertFalse(Viewer("HL", True).show(reading))
        title, screen = displayed.call_args.args
        self.assertEqual(title, "Tachometer UI (image)")
        self.assertEqual(screen.shape, (256, 776, 3))

    def test_panel_distinguishes_tracking_no_detections_and_no_needle(self):
        reader = Reader(Settings(), fake_detector)
        reader.initialize(iter(Frame(i, dial()) for i in range(15)))
        first, held = (reader.read(f) for f in reader.start.frames[:2])
        blank = reader.read(Frame(15, np.zeros_like(dial())))
        self.assertFalse(gauge_view(blank).any())
        with patch.object(cv, "putText") as draw:

            def lines(row):
                draw.reset_mock()
                panel = info_panel(row, "HL", False)
                self.assertEqual(panel.shape, (256, 520, 3))
                return [call.args[1] for call in draw.call_args_list]

            self.assertIn("- tachometer: 0.95", lines(first))
            self.assertIn("YOLO: not run", lines(held))
            self.assertNotIn("- tachometer: 0.95", lines(held))
            self.assertIn("- none", lines(blank))
            self.assertIn("no_gauge", lines(blank))
            self.assertNotIn("0.00", lines(blank))

    def test_mouse_marks_apply_camera_rotation(self):
        pose = Pose.from_box(BOX)
        pose.rotation = 15

        def mark(window, callback):
            self.assertEqual(window, "Calibration")
            for x, y in ((28, 128), (128, 28)):
                callback(cv.EVENT_LBUTTONDOWN, x, y, 0, None)

        with (
            redirect_stdout(StringIO()),
            patch.multiple(
                cv,
                namedWindow=lambda *a: None,
                setMouseCallback=mark,
                getWindowProperty=lambda *a: 1,
                destroyWindow=lambda *a: None,
                waitKey=lambda *a: 13,
                imshow=lambda *a: None,
            ),
        ):
            scale = select_scale(dial(), pose, 0, 6000, 0)
        self.assertAlmostEqual(scale.start, 165)
        self.assertAlmostEqual(scale.end, 255)
        self.assertEqual(scale.value(210), 3000)

    def test_square_window_preserves_angles_on_rectangular_crop(self):
        pose = Pose.from_box((20, 10, 340, 170))

        def mark(window, callback):
            for x, y in ((255, 255), (128, 238)):
                callback(cv.EVENT_LBUTTONDOWN, x, y, 0, None)

        with (
            redirect_stdout(StringIO()),
            patch.multiple(
                cv,
                namedWindow=lambda *a: None,
                setMouseCallback=mark,
                getWindowProperty=lambda *a: 1,
                destroyWindow=lambda *a: None,
                waitKey=lambda *a: 13,
            ),
            patch.object(cv, "imshow") as show,
        ):
            scale = select_scale(dial(), pose, 0, 6000, 0)
        self.assertEqual(show.call_args.args[1].shape, (256, 256, 3))
        self.assertAlmostEqual(scale.start, 26.56505118)
        self.assertAlmostEqual(scale.end, 90)
