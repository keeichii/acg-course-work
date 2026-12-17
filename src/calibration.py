"""Калибровка линейной шкалы по двум рискам и перевод экранных углов в показания."""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, isfinite, radians, sin

from .config import Point


# экранная ось Y направлена вниз, положительные углы идут по часовой стрелке
def direction(origin: Point, tip: Point) -> float:
    x, y = tip[0] - origin[0], tip[1] - origin[1]
    if not isfinite(x) or not isfinite(y) or hypot(x, y) < 1e-8:
        raise ValueError("Точка направления совпала с осью или недопустима")
    return degrees(atan2(y, x)) % 360.0


# возвращаем направление из растянутого квадрата к исходному соотношению сторон
def image_angle(angle: float, width: int, height: int) -> float:
    if min(width, height) <= 0:
        raise ValueError("Пустая область прибора")
    t = radians(angle)
    return degrees(atan2(height * sin(t), width * cos(t))) % 360.0


@dataclass(frozen=True)
class Scale:
    """Риски заданы в градусах в плоскости опорного кадра."""

    start: float
    end: float
    low: float
    high: float
    clockwise: bool = True
    tolerance: float = 0.0

    # ненулевая зона допуска задаётся отдельно и ограничена с обеих сторон шкалы
    def __post_init__(self):
        if not all(map(isfinite, (self.start, self.end, self.low, self.high, self.tolerance))):
            raise ValueError("Калибровка требует конечных чисел")
        if self.high <= self.low or not isfinite(self.high - self.low):
            raise ValueError("Максимум должен быть больше минимума")
        if not 1e-6 < self.arc < 360.0 - 1e-6:
            raise ValueError("Начало и конец шкалы совпадают")
        if not 0 <= self.tolerance < min(self.arc, 360.0 - self.arc) / 2:
            raise ValueError("Недопустимый угловой допуск")

    # направленная длина рабочей дуги
    @property
    def arc(self) -> float:
        return ((self.end - self.start) * (1 if self.clockwise else -1)) % 360.0

    # вне рабочей дуги число не выдаём, чтобы отказ отличался от нуля
    def value(self, angle: float) -> float | None:
        if not isfinite(angle):
            return None
        delta = ((angle - self.start) * (1 if self.clockwise else -1)) % 360.0
        if 360.0 - delta <= self.tolerance + 1e-9:
            return self.low
        if delta > self.arc + self.tolerance + 1e-9:
            return None
        if delta >= self.arc - 1e-9:
            return self.high
        # сначала доля дуги, иначе при большой шкале промежуточное произведение переполняется
        return self.low + (self.high - self.low) * (delta / self.arc)

    # при ручном выборе рисок используем общий центр в координатах исходного кадра
    @classmethod
    def from_points(
        cls,
        center: Point,
        start: Point,
        end: Point,
        low: float,
        high: float,
        clockwise: bool = True,
        tolerance: float = 0.0,
    ):
        return cls(
            direction(center, start), direction(center, end), low, high, clockwise, tolerance
        )
