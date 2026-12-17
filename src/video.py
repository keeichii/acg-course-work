"""Последовательное чтение видео, сопровождение тахометра и вычисление показаний."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from .calibration import Scale
from .config import Settings
from .initialization import Frame, Start, candidate, consensus, prepare, rank
from .needle import Needle, measure
from .tracking import Pose, Reference, locate


@dataclass
class Reading:
    """Результат кадра с явной причиной отсутствия значения."""

    frame: Frame
    event: str
    segment: int
    pose: Pose | None
    needle: Needle | None
    relative: float | None
    value: float | None
    status: str
    needle_ms: float


# OpenCV под Windows надёжнее читает фотографии с кириллицей через массив байтов
def photo(path: Path) -> Frame:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Фотография не читается: {path.name}")
    return Frame(0, image)


# не используем число кадров из заголовка как условие окончания видеопотока
def decode(cap) -> Iterator[Frame]:
    i = 0
    shape = None
    while True:
        before = perf_counter()
        ok, image = cap.read()
        if not ok:
            break
        if shape is not None and image.shape != shape:
            raise ValueError(f"Размер изображения изменился на кадре {i}")
        shape = image.shape
        yield Frame(i, image, 1000 * (perf_counter() - before))
        i += 1


class Reader:
    """Для каждой записи создаётся отдельный экземпляр с собственной калибровкой."""

    def __init__(self, cfg: Settings, detector, scale: Scale | None = None):
        self.cfg = cfg
        self.detector = detector
        self.scale = scale
        self.start = Start()
        self.ref: Reference | None = None
        self.guess = None
        self.segment = 0
        self.pending = []
        self.losses = 0
        self.calls = 0

    # счётчик отражает только фактические вызовы модели, включая начальное окно
    def _infer(self, image):
        self.calls += 1
        return self.detector(image)

    # калибровка привязана к выбранному опорному кадру
    def initialize(self, source: Iterator[Frame]):
        self.start = prepare(source, self._infer, self.cfg)
        self.ref = self.start.ref
        self.guess = self.ref.box if self.ref else None

    # кадры до опоры тоже получают результат, буфер освобождается по мере чтения
    def replay(self, source: Iterator[Frame]) -> Iterator[Frame]:
        buffered = self.start.frames
        self.start.frames = []
        buffered.reverse()
        while buffered:
            yield buffered.pop()
        yield from source

    # при замене шкалы старая числовая привязка становится недействительной
    def _replace(self, ref: Reference):
        if self.ref is not None:
            self.segment += 1
            self.scale = None
        self.ref = ref
        self.guess = ref.box
        self.pending.clear()

    # пробуем заново совместить старую опору с рамкой YOLO после сдвига камеры
    def _recover(self, frame: Frame) -> tuple[Pose | None, str]:
        self.losses += 1
        if self.losses > 2 and self.losses % self.cfg.retry_interval and rank(frame) < 0:
            self.pending.clear()
            return None, "obscured"
        obj = frame.detect(self._infer)
        if obj is None or obj.score < self.cfg.anchor_threshold:
            self.pending.clear()
            return None, "no_gauge"
        if self.ref is not None:
            pose = locate(self.ref, frame.image, obj.box)
            if pose:
                self.guess = pose.window
                self.losses = 0
                self.pending.clear()
                return pose, "recovered"
            # тёмный префикс перед опорой не должен стирать успешную инициализацию
            if frame.index <= self.ref.index:
                return None, "unconfirmed"
        sample, status = candidate(frame, obj, self.cfg)
        if not sample:
            self.pending.clear()
            return None, status
        self.pending.append(sample)
        self.pending = self.pending[-self.cfg.group :]
        ref, _ = consensus(self.pending, self.cfg.min_votes)
        if ref is None:
            return None, "unconfirmed"
        pose = locate(ref, frame.image, obj.box)
        if pose is None:
            return None, "unconfirmed"
        self._replace(ref)
        self.guess = pose.window
        self.losses = 0
        return pose, "new_reference"

    # после старта сеть нужна только при потере положения прибора
    def localize(self, frame: Frame) -> tuple[Pose | None, str]:
        if self.ref is not None and self.guess is not None:
            pose = locate(self.ref, frame.image, self.guess)
            if pose:
                self.guess = pose.window
                self.losses = 0
                self.pending.clear()
                return pose, "tracked"
        return self._recover(frame)

    # в кадре измеряем текущее направление, для шкалы вычитаем поворот прибора
    def read(self, frame: Frame, calibrate=None, *, still=False) -> Reading:
        if still:
            pose, event = self._photo_pose(frame)
        else:
            pose, event = self.localize(frame)
        if pose and not pose.obscured and calibrate and self.scale is None:
            self.scale = calibrate(frame.image, pose)
        t = perf_counter()
        needle = relative = value = None
        status = event
        if pose and pose.obscured:
            status = "obscured"
        elif pose:
            needle = measure(frame.image, pose.box, pose.pivot, self.cfg.method)
            status = "no_needle"
        if needle:
            relative = (needle.angle - pose.rotation) % 360.0
            status = "uncalibrated"
            if self.scale:
                value = self.scale.value(relative)
                status = "ok" if value is not None else "outside_scale"
        return Reading(
            frame,
            event,
            self.segment,
            pose,
            needle,
            relative,
            value,
            status,
            1000 * (perf_counter() - t),
        )

    # фото обрабатываем независимо от временного окна и поддерживаем прибор без ступицы
    def _photo_pose(self, frame: Frame) -> tuple[Pose | None, str]:
        obj = frame.detect(self._infer)
        pose = None
        event = "no_gauge"
        if obj:
            pose = Pose.from_box(obj.box)
            event = "detected"
            sample, _ = candidate(frame, obj, self.cfg)
            if sample:
                pose.pivot = sample.ref.origin
                event = "hub"
        return pose, event
