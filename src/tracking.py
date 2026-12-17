"""Перенос оси прибора между опорным и текущим кадрами по точкам циферблата."""

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .config import SIZE, Box, Point
from .preprocessing import gray_patch


@dataclass
class Reference:
    """Ось и неподвижные точки хранятся в координатах опорного выреза."""

    index: int
    box: Box
    gray: np.ndarray
    pivot: np.ndarray
    points: np.ndarray

    # для выбора рисок мышью возвращаемся к исходным пикселям
    @property
    def origin(self) -> Point:
        x, y, r, b = self.box
        return (
            x + float(self.pivot[0]) * (r - x) / SIZE,
            y + float(self.pivot[1]) * (b - y) / SIZE,
        )


@dataclass
class Pose:
    """Положение окна поиска и отдельного выреза для измерения стрелки."""

    window: Box
    box: Box
    pivot: Point
    rotation: float = 0.0
    inliers: int = 0
    obscured: bool = False

    # для отдельной фотографии без видимой ступицы берём середину рамки
    @classmethod
    def from_box(cls, box: Box):
        x, y, r, b = box
        return cls(box, box, ((x + r) / 2, (y + b) / 2))


# центральная часть и нижнее цифровое табло не должны вести трек за стрелкой
def reference(index: int, box: Box, gray: np.ndarray, pivot: np.ndarray) -> Reference | None:
    y, x = np.ogrid[:SIZE, :SIZE]
    radius2 = (x - 128) ** 2 + (y - 128) ** 2
    ring = (radius2 > 66**2) & (radius2 < 118**2) & ((y < 180) | (abs(x - 128) > 48))
    pts = cv.goodFeaturesToTrack(gray, 72, 0.006, 7, mask=ring.astype(np.uint8) * 255)
    if pts is None or len(pts) < 18:
        return None
    return Reference(index, box, gray, pivot, pts)


# при частичном выходе за кадр требуется заново определить границы прибора
def rectangle(shape, center, width: float, height: float) -> Box | None:
    x, y = np.rint(center - np.array([width / 2, height / 2])).astype(int).tolist()
    r, b = x + round(width), y + round(height)
    if min(x, y) < 0 or r > shape[1] or b > shape[0] or min(width, height) < 64:
        return None
    return x, y, r, b


# одна и та же проверка геометрии при выборе опоры и при сопровождении
def alignment(ref: Reference, now: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if (
        cv.meanStdDev(now)[1][0, 0] < 7
        or cv.countNonZero(cv.inRange(now, 5, 250)) < 0.55 * now.size
    ):
        return None
    cfg = {
        "winSize": (17, 17),
        "maxLevel": 2,
        "criteria": (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 15, 0.03),
    }
    pts = ref.points
    q, status, error = cv.calcOpticalFlowPyrLK(ref.gray, now, pts, None, **cfg)
    if q is None:
        return None
    back, reverse, _ = cv.calcOpticalFlowPyrLK(now, ref.gray, q, None, **cfg)
    if back is None:
        return None
    # ошибка возврата в исходную точку измеряется в пикселях нормированного окна
    ok = ((status > 0) & (reverse > 0) & (error < 24)).ravel()
    ok &= np.linalg.norm(pts - back, axis=2).ravel() < 1.25
    if ok.sum() < 12:
        return None
    matrix, mask = cv.estimateAffinePartial2D(
        pts[ok], q[ok], method=cv.RANSAC, ransacReprojThreshold=2, maxIters=200
    )
    if (
        matrix is None
        or mask is None
        or not np.isfinite(matrix).all()
        or mask.sum() < max(12, 0.4 * len(pts))
    ):
        return None
    # локальное совпадение одной цифры недостаточно для всего циферблата
    keep = mask.ravel() > 0
    if min(np.ptp(pts[ok][keep].reshape(-1, 2), axis=0)) < 85:
        return None
    scale = math.hypot(*matrix[0, :2])
    mid = matrix @ np.array([128.0, 128.0, 1.0])
    if (
        not 0.88 < scale < 1.12
        or matrix[0, 0] <= 0
        or abs(matrix[1, 0]) > 0.30
        or np.linalg.norm(mid - 128) > 30
    ):
        return None
    return matrix, q[ok][keep].reshape(-1, 2)


# общая смена освещения допустима, а резкая локальная смена яркости оси подозрительна
def hub_obscured(ref: Reference, now: np.ndarray, pivot: np.ndarray) -> bool:
    def contrast(gray, point):
        x, y = map(round, point)
        patch = gray[y - 7 : y + 8, x - 7 : x + 8]
        return cv.mean(patch)[0] - cv.mean(gray)[0]

    return abs(contrast(now, pivot) - contrast(ref.gray, ref.pivot)) > 55


# сопоставляем всегда с опорой, предыдущая рамка только ограничивает поиск
def locate(ref: Reference, frame: np.ndarray, guess: Box) -> Pose | None:
    now = gray_patch(frame, guess)
    match = alignment(ref, now)
    if match is None:
        return None
    matrix, matched = match
    scale = math.hypot(*matrix[0, :2])
    mid = matrix @ np.array([128.0, 128.0, 1.0])
    x, y, r, b = guess
    w, h = r - x, b - y
    pivot = matrix @ np.array([*ref.pivot, 1.0])
    center = [x, y] + pivot * [w, h] / SIZE
    window = rectangle(frame.shape, [x, y] + mid * [w, h] / SIZE, w * scale, h * scale)
    side = (w + h) * scale / 2
    box = rectangle(frame.shape, center, side, side)
    if window is None or box is None:
        return None
    # угол поворота горизонтального направления в исходных пикселях
    turn = math.degrees(math.atan2(matrix[1, 0] * h, matrix[0, 0] * w))
    return Pose(
        window,
        box,
        tuple(center.tolist()),
        turn,
        len(matched),
        hub_obscured(ref, now, pivot),
    )
