"""Регрессии на неоднозначной опоре, перекрытии оси, отмене и ошибках записи."""

import csv
import math
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from src.app import parse
from src.calibration import Scale
from src.config import Settings
from src.initialization import Candidate, Frame, consensus, prepare
from src.processing import process, verify_video
from src.tracking import alignment
from src.video import Reader
from src.visualization import visible
from tests.test_tracking import dial, fake_detector


def start_with_dials(seeds):
    # каждый набор ориентиров показывается пять раз с одной и той же осью
    stream = (Frame(i, dial(seed)) for i, seed in enumerate(n for n in seeds for _ in range(5)))
    return prepare(stream, fake_detector, Settings())


class ReferenceTests(unittest.TestCase):
    def test_equal_centers_on_different_dials_are_not_enough(self):
        boot = start_with_dials([7, 8, 9])
        self.assertIsNone(boot.ref)
        self.assertEqual(boot.reason, "no_consensus")
        self.assertEqual(boot.accepted, [])

    def test_wait_for_one_coherent_group(self):
        boot = start_with_dials([7, 8, 9, 9, 9])
        self.assertEqual(boot.accepted, [10, 15, 20])
        self.assertEqual(len(boot.frames), 25)
        self.assertEqual(boot.reason, "confirmed")

    def test_distance_to_median_is_not_pairwise_distance(self):
        samples = []
        for i, dx in enumerate((-3, 0, 3)):
            ref = start_with_dials([7]).ref
            ref.index = i
            ref.pivot[0] += dx
            samples.append(Candidate(ref, 0.9, 20 - i))
        chosen, indices = consensus(samples, 3)
        self.assertEqual(indices, [0, 1, 2])
        self.assertEqual(chosen.index, 0)
        samples[0].ref.pivot[0] -= 2
        self.assertIsNone(consensus(samples, 3)[0])

    def test_unrelated_frames_cannot_replace_the_scale(self):
        reader = Reader(Settings(), fake_detector, Scale(150, 30, 0, 6000))
        reader.initialize(iter(Frame(i, dial()) for i in range(15)))
        for i, seed in enumerate([8, 9, 10], 15):
            self.assertIsNone(reader.read(Frame(i, dial(seed))).pose)
        self.assertEqual(reader.segment, 0)
        self.assertIsNotNone(reader.scale)
        for i in range(18, 20):
            result = reader.read(Frame(i, dial(10)))
        self.assertEqual(result.event, "new_reference")
        self.assertEqual(reader.segment, 1)
        self.assertIsNone(reader.scale)

    def test_hub_cover_blocks_both_methods_and_clicks(self):
        for method in ("PCA", "HL"):
            reader = Reader(Settings(method=method), fake_detector)
            reader.initialize(iter(Frame(i, dial()) for i in range(15)))
            blocked = dial()
            blocked[120:202, 158:190] = 0
            calibrate = Mock()
            with patch("src.video.measure") as measure:
                result = reader.read(Frame(15, blocked), calibrate)
            self.assertIsNotNone(result.pose)
            self.assertEqual(result.status, "obscured")
            self.assertIsNone(result.value)
            self.assertIsNone(result.needle)
            calibrate.assert_not_called()
            measure.assert_not_called()
            self.assertFalse(reader.read(Frame(16, dial())).pose.obscured)

    def test_global_brightness_keeps_reference(self):
        reader = Reader(Settings(), fake_detector)
        reader.initialize(iter(Frame(i, dial()) for i in range(15)))
        brighter = cv.add(dial(), (15, 15, 15, 0))
        row = reader.read(Frame(16, brighter))
        self.assertIsNotNone(row.pose)
        self.assertFalse(row.pose.obscured)

    def test_invalid_fitted_transform_rejected(self):
        ref = start_with_dials([7, 7, 7]).ref
        for mat, mask in (
            (np.eye(2, 3), None),
            (np.array([[-1, 0, 256], [0, -1, 256]]), np.ones((len(ref.points), 1))),
        ):
            with patch.object(cv, "estimateAffinePartial2D", return_value=(mat, mask)):
                self.assertIsNone(alignment(ref, ref.gray))


class ProcessingTests(unittest.TestCase):
    def test_video_ending_before_declared_length(self):
        for count in (0, 3):
            with self.subTest(count=count), TemporaryDirectory() as tmp:
                src = Path(tmp) / "short.mp4"
                src.touch()
                capture = Mock()
                capture.isOpened.return_value = True
                capture.read.side_effect = [(True, dial()) for _ in range(count)] + [(False, None)]
                capture.get.side_effect = lambda prop: 25 if prop == cv.CAP_PROP_FPS else 6
                options = parse([str(src), "--output", tmp])
                with (
                    patch("src.processing.Detector", return_value=fake_detector),
                    patch.object(cv, "VideoCapture", return_value=capture),
                    self.assertRaises(ValueError),
                ):
                    process(options, perf_counter())
                capture.release.assert_called_once()
                self.assertEqual((options.output / "readings.csv").exists(), count > 0)

    def test_invalid_fps_rejected_before_output(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "bad.mp4"
            src.touch()
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.return_value = math.nan
            with (
                patch("src.processing.Detector", return_value=fake_detector),
                patch.object(cv, "VideoCapture", return_value=capture),
                self.assertRaises(ValueError),
            ):
                process(parse([str(src), "--output", tmp]), perf_counter())
            capture.release.assert_called_once()
            self.assertFalse((Path(tmp) / "readings.csv").exists())

    def test_early_exit_writes_only_displayed_rows(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "input.mp4"
            src.touch()
            capture = Mock()
            capture.isOpened.return_value = True
            capture.read.side_effect = [(True, dial()) for _ in range(6)] + [(False, None)]
            capture.get.side_effect = lambda prop: 25 if prop == cv.CAP_PROP_FPS else 6
            options = parse([str(src), "--show", "--output", tmp])
            with (
                patch("src.processing.Detector", return_value=fake_detector),
                patch.object(cv, "VideoCapture", return_value=capture),
                patch("src.visualization.Viewer") as viewer,
            ):
                viewer.return_value.show.side_effect = [True, False]
                out = process(options, perf_counter())
            self.assertEqual(out["frames"], 2)
            self.assertTrue(out["stopped"])
            capture.release.assert_called_once()
            viewer.return_value.close.assert_called_once()
            with (options.output / "readings.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual([r["frame"] for r in csv.DictReader(stream)], ["0", "1"])

    def test_bad_output_metadata_not_accepted(self):
        cap = Mock()
        cap.get.side_effect = [3, 320, 200, math.nan]
        with patch.object(cv, "VideoCapture", return_value=cap), self.assertRaises(OSError):
            verify_video("sample.mp4", 3, (200, 320, 3), 50)
        cap.release.assert_called_once()

    def test_invalid_options(self):
        for args in (
            ["--scale", "0", "360", "0", "6000"],
            ["--tolerance", "3"],
            ["--calibrate", "0", "1", "--tolerance", "nan"],
            ["--calibrate", "-1.0e308", "1.0e308"],
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse(args)

    def test_closed_native_window(self):
        with patch.object(cv, "getWindowProperty", side_effect=cv.error("closed")):
            self.assertFalse(visible("gone"))

    def test_finite_large_range(self):
        self.assertEqual(Scale(0, 200, 0, 1e308).value(100), 5e307)
