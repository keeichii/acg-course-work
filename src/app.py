"""Чтение стрелочного тахометра по фотографии или последовательности кадров видео."""

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

# поддерживаем и запуск файла из src, и python -m src.app из корня проекта
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration import Scale
from src.config import EXAMPLE, ROOT

PHOTOS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# исходный порядок вопросов, рабочий алгоритм выбирается автоматически
def menu():
    choice = input("На чем будем тестировать? (Enter для стандартного видео): ").strip()
    name = str(EXAMPLE)
    if choice.lower() == "video":
        name = input("Введите путь к видео: ").strip().strip('"')
    elif choice:
        path = choice.strip('"')
        name = path if Path(path).is_file() else input("Введите путь к фото: ").strip().strip('"')
    method = input("Метод детекции стрелки (HL или PCA) [HL]: ").strip().upper()
    if method in ("P", "PCA"):
        method = "PCA"
    else:
        if method not in ("", "H", "HOUGH", "HL"):
            print("Не понял ввод, использую HL.")
        method = "HL"
    maximum = input("Введите максимальное значение тахометра (например, 60 или 8000): ")
    options = [name, "--method", method, "--show"]
    if maximum.strip():
        options += ["--calibrate", "0", maximum.strip().replace(",", ".")]
    return options


# проверяем шкалу и пути до загрузки модели
def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("input", nargs="?", type=Path, default=EXAMPLE, help="видео или фотография")
    p.add_argument("--method", type=str.upper, choices=("HL", "PCA"), default="HL")
    p.add_argument("--show", action="store_true", help="показать окно тахометра")
    p.add_argument("--annotate", action="store_true", help="сохранить разметку в MP4 или PNG")
    p.add_argument("--output", type=Path, help="папка результатов")
    marks = p.add_mutually_exclusive_group()
    marks.add_argument(
        "--scale",
        nargs=4,
        type=float,
        metavar=("START", "END", "MIN", "MAX"),
        help="углы двух рисок в градусах и их значения",
    )
    marks.add_argument(
        "--calibrate", nargs=2, type=float, metavar=("MIN", "MAX"), help="выбрать две риски мышью"
    )
    p.add_argument("--tolerance", type=float, default=0.0, help="допуск у концов шкалы в градусах")
    args = p.parse_args(argv)
    args.input = args.input.expanduser().resolve()
    if not args.input.is_file():
        p.error(f"Нет файла {args.input}")
    args.photo = args.input.suffix.lower() in PHOTOS
    if args.output is None:
        args.output = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args.output = args.output.expanduser().resolve()
    if not 0 <= args.tolerance < 90:
        p.error("Допуск должен быть от 0 до 90 градусов, не включая 90")
    if args.scale:
        try:
            args.scale = Scale(*args.scale, tolerance=args.tolerance)
        except ValueError as exc:
            p.error(str(exc))
    elif args.calibrate:
        low, high = args.calibrate
        if not math.isfinite(high - low) or high <= low:
            p.error("Введите начальное значение и больший максимум")
    elif args.tolerance:
        p.error("Допуск требует калибровки шкалы")
    return args


# замер включает запуск обработки и закрытие файлов. Ввод в терминале исключён
def main(argv=None):
    started = perf_counter()
    import cv2 as cv

    from src.processing import process

    argv = sys.argv[1:] if argv is None else argv
    try:
        if not argv and sys.stdin.isatty():
            before_input = perf_counter()
            argv = menu()
            started += perf_counter() - before_input
        args = parse(argv)
        result = process(args, started)
        if result["stopped"]:
            print("Просмотр прерван. Сохранена обработанная часть записи.")
        missing = (
            f"без показания {result['missing_values']}   " if args.scale or args.calibrate else ""
        )
        print(
            f"Кадров {result['frames']}   без угла {result['failed_angle']}   {missing}"
            f"YOLO {result['calls']}   {result['seconds']:.3f} с   {result['fps']:.2f} кадр/с"
        )
        print(args.output)
        return 0
    except (ValueError, OSError, RuntimeError, cv.error) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("Обработка прервана", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
