"""Покадровый контракт, потеря прибора, потоковое чтение и запись результатов."""

import csv
import unittest
from contextlib import ExitStack, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import cv2 as cv
import numpy as np

from src.app import parse
from src.calibration import Scale
from src.config import Settings
from src.initialization import Frame
from src.needle import Needle
from src.processing import VideoOutput, csv_row, process
from src.tracking import Pose
from src.video import Reader, decode, photo
from tests.test_tracking import BOX, dial, fake_detector


class Capture:
    """Источник без объявления длины видео."""

    def __init__(self, images):
        self.items = iter(images)
        self.calls = 0

    def read(self):
        image = next(self.items, None)
        self.calls += 1
        return image is not None, image


class ReaderTests(unittest.TestCase):
    def test_decode_streams_without_reading_ahead(self):
        stream = Capture([dial()] * 10)
        frames = decode(stream)
        self.assertEqual([next(frames).index for _ in range(3)], [0, 1, 2])
        self.assertEqual(stream.calls, 3)
        self.assertEqual([f.index for f in frames], list(range(3, 10)))

    def test_different_sizes_detected(self):
        with self.assertRaises(ValueError):
            list(decode(Capture([dial(), dial()[:-2]])))

    def test_detection_is_cached_even_when_empty(self):
        for image in (dial(), np.zeros_like(dial())):
            frame = Frame(0, image)
            with patch("src.processing.Detector", side_effect=fake_detector) as detector:
                self.assertEqual(frame.detect(detector), frame.detect(detector))
                detector.assert_called_once()

    def test_zero_refusal_and_rotation(self):
        reader = Reader(Settings(), fake_detector, Scale(350, 60, 0, 700))
        pose = Pose.from_box(BOX)
        pose.rotation = 15
        with patch.object(reader, "localize", return_value=(pose, "tracked")):
            for angle, value, status in (
                (5, 0, "ok"),
                (15, 100, "ok"),
                (120, None, "outside_scale"),
                (None, None, "no_needle"),
            ):
                needle = Needle(angle, angle, (10, 10)) if angle is not None else None
                with patch("src.video.measure", return_value=needle):
                    row = reader.read(Frame(0, dial()))
                self.assertEqual(row.status, status)
                self.assertEqual(csv_row(row, 50)[3:], (value, status))
                self.assertEqual(row.value, value)

    def test_invalid_args(self):
        for kw in (
            {"group": 0},
            {"memory_mb": 0},
            {"max_frames": 4},
            {"method": "M"},
            {"anchor_threshold": 0.1},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Settings(**kw)
        for option in (
            ["--method", "unknown"],
            ["--calibrate", "100", "0"],
            ["--scale", "0", "180", "0", "5", "--calibrate", "0", "5"],
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse(option)


class WriterTests(unittest.TestCase):
    def test_one_writer_and_last_frame_flushed(self):
        class Writer:
            def __init__(self):
                self.events = []

            def write(self, image):
                self.events.append(image)

            def release(self):
                self.events.append("closed")

        writer = Writer()
        with ExitStack() as stack:
            out = VideoOutput(stack, writer)
            for i in range(25):
                out.write(i)
        self.assertEqual(writer.events, [*range(25), "closed"])

    def test_encoder_failure_is_not_silently_discarded(self):
        class BadWriter:
            def write(self, image):
                raise OSError("Ошибка записи")

            def release(self):
                self.closed = True

        writer = BadWriter()
        with self.assertRaises(OSError), ExitStack() as stack:
            VideoOutput(stack, writer).write(1)
        self.assertTrue(writer.closed)


class FileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_unicode_photo_and_no_overwrite(self):
        path = self.root / "прибор на фото.png"
        cv.imencode(".png", dial())[1].tofile(path)
        self.assertEqual(photo(path).image.shape, dial().shape)
        args = parse([str(path), "--annotate", "--output", str(self.root / "замер")])
        with patch("src.processing.Detector", return_value=fake_detector):
            info = process(args, perf_counter())
            self.assertEqual(info["frames"], 1)
            self.assertEqual(info["calls"], 1)
            self.assertEqual(photo(args.output / "readings.png").image.shape, dial().shape)
            with self.assertRaises(FileExistsError):
                process(args, perf_counter())

    def test_video_export_matches_input(self):
        path = self.root / "тест.mp4"
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 25, (380, 330))
        self.assertTrue(writer.isOpened())
        for _ in range(27):
            writer.write(dial())
        writer.release()
        args = parse([str(path), "--annotate", "--output", str(self.root / "out")])
        with patch("src.processing.Detector", return_value=fake_detector):
            summary = process(args, perf_counter())
        self.assertEqual(summary["frames"], 27)
        self.assertEqual(summary["calls"], 3)
        with (args.output / "readings.csv").open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([int(r["frame"]) for r in rows], list(range(27)))
        self.assertTrue(all(not r["value"] for r in rows))
        self.assertEqual(list(rows[0]), ["frame", "time_s", "angle_deg", "value", "status"])
        self.assertAlmostEqual(float(rows[26]["time_s"]), 26 / 25)
        output = cv.VideoCapture(str(args.output / "readings.mp4"))
        try:
            self.assertAlmostEqual(output.get(cv.CAP_PROP_FPS), 25)
            sizes = [f.image.shape for f in decode(output)]
            self.assertEqual(sizes, [dial().shape] * 27)
        finally:
            output.release()

    def test_csv_by_default_without_export(self):
        path = self.root / "example.png"
        image = np.zeros_like(dial())
        cv.imencode(".png", image)[1].tofile(path)
        args = parse([str(path), "--output", str(self.root / "out")])
        with patch("src.processing.Detector", return_value=fake_detector):
            info = process(args, perf_counter())
        self.assertEqual(info["missing_values"], 1)
        self.assertEqual(info["failed_angle"], 1)
        self.assertEqual([p.name for p in args.output.iterdir()], ["readings.csv"])
        with (args.output / "readings.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(list(csv.reader(stream))[1], ["0", "0", "", "", "no_gauge"])

    def test_media_overwrite_is_blocked(self):
        path = self.root / "example.png"
        cv.imencode(".png", dial())[1].tofile(path)
        media = self.root / "readings.png"
        media.write_bytes(b"keep")
        args = parse([str(path), "--annotate", "--output", str(self.root)])
        with self.assertRaises(FileExistsError):
            process(args, perf_counter())
        self.assertEqual(media.read_bytes(), b"keep")

    def test_bad_photo(self):
        path = self.root / "bad.png"
        path.write_bytes(b"")
        with self.assertRaises(ValueError):
            photo(path)
