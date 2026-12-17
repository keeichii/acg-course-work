"""Определение направления стрелки по линиям Хафа или главной оси контура."""

import math
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from .calibration import direction, image_angle
from .config import SIZE, Box, Point
from .preprocessing import crop, edges


@dataclass(frozen=True)
class Needle:
    """Углы в нормированном вырезе и исходном изображении, кончик в пикселях кадра."""

    normalized: float
    angle: float
    tip: Point
    # контур и основание уже вычислены методом PCA в вырезе 256 × 256
    contour: np.ndarray | None = field(default=None, repr=False, compare=False)
    base: Point | None = None


# предпочитаем длинные радиальные отрезки с малым расстоянием до оси
def hough_tip(mask: np.ndarray, center: Point) -> Point | None:
    lines = cv.HoughLinesP(
        mask,
        1,
        np.pi / 180,
        threshold=40,
        minLineLength=int(SIZE * 0.25),
        maxLineGap=int(SIZE * 0.05),
    )
    if lines is None:
        return None
    cx, cy = center
    best, tip = -1.0, None
    for x1, y1, x2, y2 in lines[:, 0].tolist():
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < SIZE * 0.2:
            continue
        distance = abs(dx * (cy - y1) - (cx - x1) * dy) / (length + 1e-6)
        if distance > SIZE * 0.2:
            continue
        rx, ry = (x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy
        radius = math.hypot(rx, ry)
        if radius < 1e-6:
            continue
        radial = abs((dx * rx + dy * ry) / ((length + 1e-9) * (radius + 1e-9)))
        if radial < 0.9:
            continue
        score = length * radial / (1 + distance)
        if score > best:
            best = score
            first_farther = math.hypot(x1 - cx, y1 - cy) > math.hypot(x2 - cx, y2 - cy)
            tip = (x1, y1) if first_farther else (x2, y2)
    return tip


# для каждого контура вычисляем ось один раз и сохраняем дальний конец лучшего
def pca_axis(mask: np.ndarray, center: Point) -> tuple[Point, Point, np.ndarray] | None:
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    origin = np.array(center, np.float64)
    diagonal = math.hypot(SIZE, SIZE)
    best, axis_points = -1.0, None
    for contour in contours:
        points = contour.reshape(-1, 2).astype(np.float64)
        if len(points) < 2 or np.linalg.norm(points - origin, axis=1).min() > SIZE / 4:
            continue
        mean = points.mean(axis=0)
        centered = points - mean
        values, vectors = np.linalg.eigh((centered.T @ centered) / len(points))
        elongation = (values[-1] + 1e-9) / (values[0] + 1e-9)
        if elongation < 10:
            continue
        axis = vectors[:, -1]
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        projection = centered @ axis
        length = np.ptp(projection) / (diagonal + 1e-9)
        if length < 0.15:
            continue
        p, q = points[projection.argmin()], points[projection.argmax()]
        dp, dq = np.linalg.norm(p - origin), np.linalg.norm(q - origin)
        offset = origin - mean
        distance = np.linalg.norm(offset - np.dot(offset, axis) * axis)
        score = (
            2 * np.log(elongation)
            + 3 * length
            + 4 * (0.2 - min(dp, dq) / (diagonal + 1e-9))
            + 2 * (0.1 - distance / (diagonal + 1e-9))
        )
        if score > best:
            best = score
            tip, base = (q, p) if dp < dq else (p, q)
            axis_points = tuple(tip), tuple(base), contour
    return axis_points


# центр передаётся в пикселях полного кадра, включая уточнение после сопровождения
def measure(frame: np.ndarray, box: Box, pivot: Point, method: str) -> Needle | None:
    x, y, r, b = box
    w, h = r - x, b - y
    center = ((pivot[0] - x) * SIZE / w, (pivot[1] - y) * SIZE / h)
    mask = edges(crop(frame, box), method)
    contour = base = None
    if method == "HL":
        tip = hough_tip(mask, center)
    else:
        result = pca_axis(mask, center)
        if result is None:
            return None
        tip, base, contour = result
    if tip is None or math.dist(center, tip) < 1.0:
        return None
    angle = direction(center, tip)
    pos = (x + tip[0] * w / SIZE, y + tip[1] * h / SIZE)
    return Needle(angle, image_angle(angle, w, h), pos, contour, base)
