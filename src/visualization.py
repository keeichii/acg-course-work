"""Просмотр, разметка двух рисок мышью и отрисовка показаний на копии кадра."""

import math

import cv2 as cv
import numpy as np

from .calibration import Scale
from .config import SIZE
from .preprocessing import crop
from .tracking import Pose
from .video import Reading

MARKS = "Calibration"
YELLOW = (0, 255, 255)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)


def pixel(point):
    return tuple(round(v) for v in point)


# нулевое показание и отказ различаются в окне и на записи
def reading_text(row: Reading) -> str:
    if row.value is not None:
        return f"{row.value:.2f}"
    if row.status == "uncalibrated" and row.relative is not None:
        return f"{row.relative:.1f} deg"
    return row.status


# экспорт сохраняет исходный размер. Рисуем только стрелку и показание
def annotate(row: Reading) -> np.ndarray:
    image = row.frame.image.copy()
    if row.pose and row.needle:
        origin, tip = pixel(row.pose.pivot), pixel(row.needle.tip)
        cv.circle(image, origin, 4, GREEN, -1)
        cv.circle(image, tip, 4, RED, -1)
        cv.line(image, origin, tip, YELLOW, 2)
    text = reading_text(row)
    cv.putText(image, text, (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(image, text, (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 1, cv.LINE_AA)
    return image


# координаты рамки переводим в тот же квадрат, где вычисляется направление стрелки
def local_point(point, box):
    x, y, r, b = box
    return (point[0] - x) * SIZE / (r - x), (point[1] - y) * SIZE / (b - y)


# используем измеренный контур PCA, повторно поиск стрелки для окна не запускаем
def gauge_view(row: Reading) -> np.ndarray:
    pose, needle = row.pose, row.needle
    if pose is None:
        return np.zeros((SIZE, SIZE, 3), np.uint8)

    view = crop(row.frame.image, pose.box)
    origin = pixel(local_point(pose.pivot, pose.box))
    if needle and needle.contour is not None:
        cv.drawContours(view, [needle.contour], -1, GREEN, 2)
    cv.circle(view, origin, 4, GREEN, -1)
    if needle:
        tip = pixel(local_point(needle.tip, pose.box))
        if needle.base is not None:
            cv.circle(view, pixel(needle.base), 4, (255, 0, 0), -1)
        cv.circle(view, tip, 4, RED, -1)
        cv.line(view, origin, tip, YELLOW, 2)
        cv.putText(
            view,
            f"{needle.normalized:.1f} deg",
            (tip[0] + 5, tip[1] - 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            YELLOW,
            1,
            cv.LINE_AA,
        )
    return view


# панель из исходного приложения. При сопровождении чужие детекции не повторяем
def info_panel(row: Reading, method: str, still: bool) -> np.ndarray:
    panel = np.zeros((SIZE, 520, 3), np.uint8)
    x, y = 10, 25

    def line(text, color=YELLOW, bold=False):
        nonlocal x, y
        if y > SIZE - 12:
            x += 250
            y = 25
        if x <= 270:
            cv.putText(
                panel,
                text,
                (x, y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2 if bold else 1,
                cv.LINE_AA,
            )
            y += 18

    line("Tachometer value:", bold=True)
    line(reading_text(row), GREEN if row.status in ("ok", "uncalibrated") else YELLOW, True)
    y += 9
    frame = row.frame
    line("Timing:", bold=True)
    elapsed = f"{frame.detection_ms:.1f} ms" if frame.detection_ms is not None else "not run"
    line(f"YOLO: {elapsed}", WHITE)
    line(f"Needle ({method}): {row.needle_ms:.1f} ms", WHITE)
    if not still:
        line(f"Frame extract: {frame.read_ms:.1f} ms", WHITE)
    y += 9
    line("Detections (frame):", bold=True)
    if frame.objects:
        for obj in frame.objects[:8]:
            line(f"- {obj.name}: {obj.score:.2f}")
    else:
        line("- none" if frame.objects is not None else "- YOLO not run")
    return panel


# после закрытия окна крестиком некоторые сборки OpenCV выбрасывают исключение
def visible(name):
    try:
        return cv.getWindowProperty(name, cv.WND_PROP_VISIBLE) >= 1
    except cv.error:
        return False


class Viewer:
    """Окно 776 × 256 с исходной компоновкой и последовательной выдачей кадров."""

    def __init__(self, method: str, still: bool):
        self.method = method
        self.still = still
        self.paused = False
        self.title = (
            "Tachometer UI (image)" if still else f"Tachometer UI (video) | needle={method}"
        )
        self.opened = False

    # первое окно с результатом создаём только после завершения калибровки
    def show(self, row) -> bool:
        panel = info_panel(row, self.method, self.still)
        cv.imshow(self.title, np.hstack((gauge_view(row), panel)))
        self.opened = True
        while True:
            key = cv.waitKey(35 if self.still or self.paused else 1) & 255
            if key in (27, ord("q"), ord("Q")) or not visible(self.title):
                return False
            if self.still:
                if key != 255:
                    return False
            else:
                if key == 32:
                    self.paused = not self.paused
                if not self.paused:
                    return True

    def close(self):
        if self.opened and visible(self.title):
            cv.destroyWindow(self.title)


# две риски в прежнем окне Calibration. Углы считаем в пропорциях исходного кадра
def select_scale(image, pose: Pose, low, high, tolerance) -> Scale:
    x, y, r, b = pose.box
    view = crop(image, pose.box)
    center = local_point(pose.pivot, pose.box)
    origin = pixel(center)
    clicks = []

    def on_click(event, u, v, flags, param):
        if event == cv.EVENT_RBUTTONDOWN:
            clicks.clear()
        if (
            event == cv.EVENT_LBUTTONDOWN
            and len(clicks) < 2
            and 0 <= u < SIZE
            and 0 <= v < SIZE
            and math.dist((u, v), center) >= 6
        ):
            clicks.append((u, v))

    cv.namedWindow(MARKS, cv.WINDOW_AUTOSIZE)
    try:
        cv.setMouseCallback(MARKS, on_click)
        previous = None
        print("ПКМ — заново. ESC или 'q' — отмена.")
        while True:
            if previous != clicks:
                previous = clicks.copy()
                canvas = view.copy()
                cv.circle(canvas, origin, 4, GREEN, -1)
                for target in clicks:
                    cv.circle(canvas, target, 4, RED, -1)
                    cv.line(canvas, origin, target, YELLOW, 2)
                cv.imshow(MARKS, canvas)
                if not clicks:
                    print(f"КАЛИБРОВКА MIN:\nКликните по риске минимального значения ({low:g}).")
                elif len(clicks) == 1:
                    print(f"КАЛИБРОВКА MAX:\nКликните по риске максимального значения ({high:g}).")
                else:
                    print("Нажмите Enter для подтверждения.")
            key = cv.waitKey(25) & 255
            if key in (27, ord("q"), ord("Q")) or not visible(MARKS):
                raise KeyboardInterrupt
            if key in (10, 13) and len(clicks) == 2:
                marks = [(x + u * (r - x) / SIZE, y + v * (b - y) / SIZE) for u, v in clicks]
                try:
                    scale = Scale.from_points(pose.pivot, *marks, low, high, tolerance=tolerance)
                    return Scale(
                        (scale.start - pose.rotation) % 360,
                        (scale.end - pose.rotation) % 360,
                        low,
                        high,
                        tolerance=tolerance,
                    )
                except ValueError as exc:
                    print(exc)
                    clicks.clear()
    finally:
        if visible(MARKS):
            cv.destroyWindow(MARKS)
