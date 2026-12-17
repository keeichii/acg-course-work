"""Пути к ресурсам проекта и настройки обработки одной записи."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"
MODEL_SHA256 = "67821b648099f547ea5f8a85663057754d06ee0c927946f5163d34790d3ec354"
EXAMPLE = ROOT / "videos" / "input.MP4"
SIZE = 256
Box = tuple[int, int, int, int]
Point = tuple[float, float]


@dataclass(frozen=True)
class Settings:
    """Частоты заданы в кадрах, координаты ориентиров в окне 256 × 256."""

    method: str = "HL"
    group: int = 5
    max_frames: int = 50
    min_votes: int = 3
    memory_mb: int = 320
    detection_threshold: float = 0.30
    anchor_threshold: float = 0.60
    retry_interval: int = 5

    # отсекаем невозможные сочетания до открытия файла
    def __post_init__(self):
        if self.method not in ("HL", "PCA"):
            raise ValueError("Неизвестный метод поиска стрелки")
        if min(self.retry_interval, self.memory_mb, self.group, self.min_votes) < 1:
            raise ValueError("Интервалы и объём памяти должны быть положительными")
        if not 0 < self.detection_threshold <= self.anchor_threshold <= 1:
            raise ValueError("Некорректные пороги обнаружения")
        if self.max_frames < self.group * self.min_votes:
            raise ValueError("В окне недостаточно групп для подтверждения центра")
