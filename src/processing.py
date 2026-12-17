"""Выполнение одного запуска и запись результатов с исходной частотой и размером кадра."""

import csv
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from time import perf_counter

import cv2 as cv

from .config import Settings
from .detector import Detector
from .video import Reader, decode, photo


# если метаданные повреждены, время задаётся явно, без придуманной частоты
def open_video(stack, path):
    cap = cv.VideoCapture(str(path))
    stack.callback(cap.release)
    if not cap.isOpened():
        raise ValueError(f"Видеозапись не читается: {path.name}")
    fps = cap.get(cv.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Не удалось определить частоту кадров видео")
    reported = cap.get(cv.CAP_PROP_FRAME_COUNT)
    return cap, fps, round(reported) if math.isfinite(reported) and reported > 0 else None


class VideoOutput:
    """Кодек получает кадры строго по порядку, в работе не более одного задания."""

    def __init__(self, stack, writer):
        self.writer = writer
        self.pending = None
        stack.callback(writer.release)
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        stack.callback(self.wait)

    # результат проверяем до передачи следующего кадра и до закрытия видео
    def wait(self):
        if self.pending is not None:
            task, self.pending = self.pending, None
            task.result()

    # разметка всегда создаёт отдельную копию, её больше не меняет основной поток
    def write(self, image):
        self.wait()
        self.pending = self.pool.submit(self.writer.write, image)


# видеокодек mp4v может усечь нечётные размеры, поэтому заранее проверяем их
def open_writer(stack, path, fps, shape):
    h, w = shape[:2]
    if w % 2 or h % 2:
        raise ValueError("Для mp4v обе стороны кадра должны быть чётными")
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        writer.release()
        raise OSError("Не удалось открыть видеокодек mp4v")
    return VideoOutput(stack, writer)


# проверяем заголовок после закрытия кодека, включая последний отложенный кадр
def verify_video(path, count, shape, fps):
    cap = cv.VideoCapture(str(path))
    try:
        expected = (count, shape[1], shape[0])
        raw = tuple(
            cap.get(prop)
            for prop in (cv.CAP_PROP_FRAME_COUNT, cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)
        )
        actual_fps = cap.get(cv.CAP_PROP_FPS)
        if (
            not cap.isOpened()
            or not all(map(math.isfinite, (*raw, actual_fps)))
            or expected != tuple(map(round, raw))
            or abs(actual_fps - fps) > 0.01
        ):
            raise OSError("Запись MP4 неполна или параметры выходного файла изменились")
    finally:
        cap.release()


# пустое поле означает отказ от измерения. Ноль всегда остаётся числом
def csv_row(row, fps):
    return (
        row.frame.index,
        round(row.frame.index / fps, 6) if fps else 0,
        round(row.relative, 6) if row.relative is not None else None,
        round(row.value, 6) if row.value is not None else None,
        row.status,
    )


# читаем все кадры по порядку, без накопления истории результатов в памяти
def process(args, started):
    csv_path = args.output / "readings.csv"
    media_path = csv_path.with_suffix(".png" if args.photo else ".mp4")
    if csv_path.exists() or (args.annotate and media_path.exists()):
        raise FileExistsError("Результат уже существует. Укажите новую папку вывода")
    if args.show or args.annotate or args.calibrate:
        from .visualization import Viewer, annotate, select_scale

    calibrate = None
    if args.calibrate:
        low, high = args.calibrate
        calibrate = partial(select_scale, low=low, high=high, tolerance=args.tolerance)

    cfg = Settings(method=args.method)
    cv.setNumThreads(1)
    reader = Reader(cfg, Detector(cfg.detection_threshold), args.scale)
    count = failed = missing = 0
    stopped = False
    writer = viewer = None
    with ExitStack() as stack:
        if args.photo:
            frames = iter([photo(args.input)])
            expected, fps = 1, 0.0
        else:
            cap, fps, expected = open_video(stack, args.input)
            source = decode(cap)
            reader.initialize(source)
            if not reader.start.frames:
                raise ValueError("Не удалось декодировать ни одного кадра")
            frames = reader.replay(source)

        args.output.mkdir(parents=True, exist_ok=True)
        stream = stack.enter_context(csv_path.open("x", encoding="utf-8-sig", newline=""))
        table = csv.writer(stream)
        table.writerow(("frame", "time_s", "angle_deg", "value", "status"))
        if args.show:
            viewer = Viewer(cfg.method, args.photo)
            stack.callback(viewer.close)
        for frame in frames:
            row = reader.read(frame, calibrate, still=args.photo)
            table.writerow(csv_row(row, fps))
            count += 1
            failed += row.needle is None
            missing += row.value is None
            if args.annotate:
                image = annotate(row)
                if args.photo:
                    ok, data = cv.imencode(".png", image)
                    if not ok:
                        raise OSError("Не удалось записать изображение")
                    with media_path.open("xb") as file:
                        file.write(data)
                else:
                    if writer is None:
                        writer = open_writer(stack, media_path, fps, image.shape)
                    writer.write(image)
            if viewer and not viewer.show(row):
                stopped = not args.photo
                break

    if writer is not None:
        verify_video(media_path, count, frame.image.shape, fps)
    if expected and count != expected and not stopped:
        raise ValueError(f"Видео прочитано не полностью. Получено {count} из {expected} кадров")
    elapsed = perf_counter() - started
    return {
        "frames": count,
        "failed_angle": failed,
        "missing_values": missing,
        "calls": reader.calls,
        "seconds": elapsed,
        "fps": count / elapsed,
        "stopped": stopped,
    }
