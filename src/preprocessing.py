"""Нормализация выреза, оценка его пригодности и подготовка границ стрелки."""

import cv2 as cv
import numpy as np

from .config import SIZE, Box

_SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


# квадрат для вычислений, рамка в координатах полного кадра
def crop(frame: np.ndarray, box: Box) -> np.ndarray:
    x, y, r, b = box
    return cv.resize(frame[y:b, x:r], (SIZE, SIZE), interpolation=cv.INTER_LINEAR)


# для сопровождения достаточно яркости
def gray_patch(frame: np.ndarray, box: Box) -> np.ndarray:
    return cv.cvtColor(crop(frame, box), cv.COLOR_BGR2GRAY)


# предварительно исключаем большие провалы в тенях и пересветы
def sharpness(gray: np.ndarray) -> float:
    if np.mean((gray <= 5) | (gray >= 250)) > 0.25:
        return -1.0
    return float(cv.Laplacian(gray, cv.CV_32F).var())


# ищем круглую ступицу вблизи середины нормированного прибора
def hub(gray: np.ndarray) -> np.ndarray | None:
    blurred = cv.GaussianBlur(gray, (5, 5), 1)
    circles = cv.HoughCircles(
        blurred[72:184, 72:184],
        cv.HOUGH_GRADIENT,
        1,
        16,
        param1=55,
        param2=20,
        minRadius=15,
        maxRadius=26,
    )
    if circles is None:
        return None
    p = circles[0, 0, :2] + 72
    return p if np.linalg.norm(p - SIZE / 2) < 18 else None


# в режиме PCA не вычисляем неиспользуемые контрастированные границы Хафа
def edges(image: np.ndarray, method: str) -> np.ndarray:
    gray = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (5, 5), 0)
    if method == "HL":
        gray = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gray = cv.filter2D(cv.medianBlur(gray, 3), -1, _SHARPEN)
    return cv.Canny(gray, 250, 400, apertureSize=3)
