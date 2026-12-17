"""Отбор резких кадров и согласование оси тахометра по нескольким наблюдениям."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from time import perf_counter

import cv2 as cv
import numpy as np

from .config import Settings
from .detector import Detection, tachometer
from .preprocessing import gray_patch, hub, sharpness
from .tracking import Reference, alignment, reference


@dataclass
class Frame:
    """Декодированный кадр с кэшем детекций, используемым также при повторном проходе."""

    index: int
    image: np.ndarray
    read_ms: float = 0.0
    objects: list[Detection] | None = None
    detection_ms: float | None = None

    # не запускаем модель второй раз на том же кадре
    def detect(self, detector) -> Detection | None:
        if self.objects is None:
            started = perf_counter()
            self.objects = detector(self.image)
            self.detection_ms = (perf_counter() - started) * 1000
        return tachometer(self.objects)


@dataclass
class Candidate:
    """Оценка относится к выбору опоры и не является вероятностью правильного угла."""

    ref: Reference
    confidence: float
    quality: float


@dataclass
class Start:
    """Начальный буфер и протокол выбора опоры."""

    frames: list[Frame] = field(default_factory=list)
    ref: Reference | None = None
    reason: str = "no_consensus"
    accepted: list[int] = field(default_factory=list)


# дешёвая первая проверка внутри каждой временной группы
def rank(frame: Frame) -> float:
    thumbnail = cv.resize(frame.image, (320, 180), interpolation=cv.INTER_AREA)
    return sharpness(cv.cvtColor(thumbnail, cv.COLOR_BGR2GRAY))


# применяем те же проверки как при старте, так и при поиске новой опоры
def candidate(frame: Frame, item: Detection | None, cfg: Settings) -> tuple[Candidate | None, str]:
    if item is None or item.score < cfg.anchor_threshold:
        return None, "no_confident_box"
    gray = gray_patch(frame.image, item.box)
    quality = sharpness(gray)
    if quality < 8:
        return None, "poor_image"
    pivot = hub(gray)
    if pivot is None:
        return None, "no_hub"
    ref = reference(frame.index, item.box, gray, pivot)
    if ref is None:
        return None, "few_points"
    return Candidate(ref, item.score, quality), "candidate"


PIVOT_RADIUS = 4.0


# между двумя допустимыми оценками оси может быть до двух радиусов разброса
def matches(ref: Reference, other: Reference) -> bool:
    if ref is other:
        return True
    result = alignment(ref, other.gray)
    if result is None:
        return False
    matrix, _ = result
    projected = matrix @ np.array([*ref.pivot, 1.0])
    return np.linalg.norm(projected - other.pivot) < 2 * PIVOT_RADIUS


# выбираем самую резкую из опор с достаточным количеством подтверждений
def consensus(pool: list[Candidate], votes: int) -> tuple[Reference | None, list[int]]:
    if len(pool) < votes:
        return None, []
    for chosen in sorted(pool, key=lambda item: item.quality * item.confidence, reverse=True):
        # медиана считается только среди визуально согласованных шкал в окнах 256 × 256
        group = [item.ref for item in pool if matches(chosen.ref, item.ref)]
        if len(group) < votes:
            continue
        center = np.median([item.pivot for item in group], axis=0)
        indices = [
            item.index for item in group if np.linalg.norm(item.pivot - center) < PIVOT_RADIUS
        ]
        if chosen.ref.index in indices and len(indices) >= votes:
            return chosen.ref, indices
    return None, []


# читаем только очередную группу, предел памяти учитывает фактический размер BGR
def prepare(source: Iterator[Frame], detector, cfg: Settings) -> Start:
    result = Start()
    pool = []
    limit = cfg.max_frames
    attempts = 0
    while len(result.frames) < limit:
        group = []
        for _ in range(min(cfg.group, limit - len(result.frames))):
            frame = next(source, None)
            if frame is None:
                break
            if not result.frames:
                capacity = cfg.memory_mb * 1024**2 // frame.image.nbytes
                limit = min(limit, max(1, capacity))
            result.frames.append(frame)
            group.append(frame)
            if len(result.frames) == limit:
                break
        if not group:
            break
        pick = max(group, key=rank)
        item = pick.detect(detector)
        attempts += 1
        sample, _ = candidate(pick, item, cfg)
        if sample is None:
            continue
        pool.append(sample)
        result.ref, result.accepted = consensus(pool, cfg.min_votes)
        if result.ref is not None:
            break
    if result.ref is not None:
        result.reason = "confirmed"
    elif pool and attempts < cfg.min_votes:
        # короткая запись или ограничение памяти не дали собрать три группы
        result.ref, result.accepted = consensus(pool, 1)
        if result.ref is not None:
            result.reason = "short_window"
    return result
