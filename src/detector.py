"""Локальная загрузка проверенных весов YOLO и выбор области тахометра."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import MODEL, MODEL_SHA256, Box


@dataclass(frozen=True)
class Detection:
    """Правая и нижняя границы рамки исключаются из среза."""

    name: str
    score: float
    box: Box


# отбрасываем пустые рамки и сохраняем последний пиксель у правой и нижней границ
def clip_box(xyxy, width: int, height: int) -> Box | None:
    if not all(np.isfinite(xyxy)):
        return None
    x, y, r, b = map(int, xyxy)
    x, y = max(x, 0), max(y, 0)
    r, b = min(r, width), min(b, height)
    return (x, y, r, b) if x < r and y < b else None


# среди всех тахометров выбираем самый уверенно распознанный
def tachometer(items: list[Detection]) -> Detection | None:
    return max((d for d in items if d.name == "tachometer"), key=lambda d: d.score, default=None)


# разрешён только проверенный файл из проекта и известные классы его архитектуры
def load_model(path: Path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Контрольная сумма best.pt отличается от версии проекта")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

    import torch
    from torch import nn
    from ultralytics import YOLO
    from ultralytics.nn.modules import (
        C2PSA,
        DFL,
        SPPF,
        Bottleneck,
        C3k2,
        Concat,
        Conv,
        Detect,
        DWConv,
    )
    from ultralytics.nn.modules.block import Attention, C3k, PSABlock
    from ultralytics.nn.tasks import DetectionModel

    allowed = [
        nn.Upsample,
        nn.Sequential,
        nn.ModuleList,
        nn.Conv2d,
        nn.Identity,
        nn.BatchNorm2d,
        nn.MaxPool2d,
        nn.SiLU,
        DetectionModel,
        Conv,
        DWConv,
        Bottleneck,
        SPPF,
        C3k,
        C3k2,
        C2PSA,
        DFL,
        Detect,
        Concat,
        PSABlock,
        Attention,
        set,
    ]
    with torch.serialization.safe_globals(allowed):
        model = YOLO(str(path))
    if "tachometer" not in model.names.values():
        raise ValueError("В модели нет класса tachometer")
    return model


class Detector:
    """Один экземпляр модели на обработку всего файла."""

    # фиксируем порог и устройство для воспроизводимого сравнения
    def __init__(self, threshold: float = 0.30, path: Path = MODEL):
        self.model = load_model(path)
        self.threshold = threshold

    # один проход по всему кадру возвращает все обнаруженные категории
    def __call__(self, frame: np.ndarray) -> list[Detection]:
        result = self.model(frame, device="cpu", conf=self.threshold, verbose=False)[0]
        h, w = frame.shape[:2]
        items = []
        for x, y, r, b, conf, cls in result.boxes.data.tolist():
            box = clip_box((x, y, r, b), w, h)
            if box:
                items.append(Detection(self.model.names[int(cls)], conf, box))
        return items
