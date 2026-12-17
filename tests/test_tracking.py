"""Устойчивость опоры, проверка регистраций и сценарии потери шкалы."""

import unittest

import cv2 as cv
import numpy as np

from src.calibration import Scale
from src.config import Settings
from src.detector import Detection
from src.initialization import Frame, prepare
from src.tracking import locate, reference
from src.video import Reader

BOX = (46, 34, 302, 290)
OBJECT = Detection("tachometer", 0.95, BOX)


# единственная движущаяся деталь в искусственном приборе — белая стрелка
def dial(seed=7):
    img = np.full((330, 380, 3), 38, np.uint8)
    rng = np.random.default_rng(seed)
    for a in range(0, 360, 4):
        radius = rng.uniform(76, 110)
        x, y = np.round(
            [174 + radius * np.cos(np.radians(a)), 162 + radius * np.sin(np.radians(a))]
        ).astype(int)
        cv.circle(img, (x, y), int(rng.integers(2, 6)), (210, 200, 190), -1, cv.LINE_AA)
    cv.circle(img, (174, 162), 20, (185, 185, 185), -1, cv.LINE_AA)
    return img


def fake_detector(img):
    return [OBJECT] if img.any() else []


class TrackingTests(unittest.TestCase):
    def test_real_optical_flow_recovers_transform(self):
        img = dial()
        gray = cv.cvtColor(img[34:290, 46:302], cv.COLOR_BGR2GRAY)
        ref = reference(0, BOX, gray, np.array([128, 128]))
        transform = cv.getRotationMatrix2D((174, 162), -3, 1.03)
        transform[:, 2] += [6, -4]
        moved = cv.warpAffine(img, transform, (380, 330))
        found = locate(ref, moved, BOX)
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found.rotation, 3, delta=0.4)
        np.testing.assert_allclose(found.pivot, [180, 158], atol=1)
        self.assertGreater(found.inliers, 20)
        self.assertIsNone(locate(ref, np.zeros_like(img), BOX))
        self.assertIsNone(locate(ref, dial(8), BOX))

    def test_bad_prefix_extends_buffer_without_losing_initial_frames(self):
        img = dial()
        frames = (Frame(i, np.zeros_like(img) if i < 10 else img) for i in range(40))
        reader = Reader(Settings(), fake_detector)
        reader.initialize(frames)
        self.assertEqual(len(reader.start.frames), 25)
        self.assertEqual(reader.calls, 5)
        self.assertEqual(reader.start.reason, "confirmed")
        rows = [reader.read(f) for f in reader.replay(frames)]
        self.assertEqual([r.frame.index for r in rows], list(range(40)))
        self.assertTrue(all(r.pose is None for r in rows[:10]))
        self.assertTrue(all(r.event == "tracked" for r in rows[10:]))
        self.assertEqual(reader.segment, 0)

    def test_stable_video_needs_only_startup_detections(self):
        img = dial()
        frames = (Frame(i, img) for i in range(35))
        reader = Reader(Settings(), fake_detector)
        reader.initialize(frames)
        self.assertEqual(len(reader.start.frames), 15)
        self.assertEqual(reader.calls, 3)
        rows = [reader.read(f) for f in reader.replay(frames)]
        self.assertEqual(reader.calls, 3)
        self.assertEqual(len(rows), 35)
        self.assertTrue(all(r.event == "tracked" for r in rows))
        self.assertEqual(sum(r.frame.objects is not None for r in rows), 3)
        self.assertIsNone(reader.read(Frame(35, np.zeros_like(img))).value)
        self.assertEqual(reader.calls, 4)

    def test_empty_short_and_bad_video(self):
        cfg = Settings()
        self.assertIsNone(prepare(iter([]), fake_detector, cfg).ref)
        one = prepare(iter([Frame(0, dial())]), fake_detector, cfg)
        self.assertEqual(one.reason, "short_window")
        poor = prepare(
            (Frame(i, np.zeros((40, 40, 3), np.uint8)) for i in range(80)), fake_detector, cfg
        )
        self.assertIsNone(poor.ref)
        self.assertEqual(len(poor.frames), 50)

    def test_changing_dial_requires_a_new_scale(self):
        img = dial()
        reader = Reader(Settings(), fake_detector, Scale(150, 30, 0, 6000))
        reader.initialize(iter(Frame(i, img) for i in range(15)))
        before = reader.ref
        for i in range(15, 18):
            row = reader.read(Frame(i, dial(9)))
        self.assertIsNot(reader.ref, before)
        self.assertEqual(row.event, "new_reference")
        self.assertEqual(reader.segment, 1)
        self.assertIsNone(reader.scale)
        self.assertIsNone(row.value)

    def test_relocalization_preserves_confirmed_scale(self):
        img = dial()
        reader = Reader(Settings(), fake_detector, Scale(150, 30, 0, 6000))
        reader.initialize(iter(Frame(i, img) for i in range(15)))
        reader.guess = (0, 0, 256, 256)
        row = reader.read(Frame(15, img))
        self.assertEqual(row.event, "recovered")
        self.assertIsNotNone(reader.scale)
        self.assertEqual(reader.segment, 0)

    def test_memory_cap(self):
        img = dial()
        initial = prepare(
            iter(Frame(i, img) for i in range(40)), fake_detector, Settings(memory_mb=1)
        )
        self.assertEqual(len(initial.frames), 1024**2 // img.nbytes)
