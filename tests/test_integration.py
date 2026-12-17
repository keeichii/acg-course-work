"""Запуск приложения на комплектном видео с настоящей моделью и полной проверкой CSV."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.config import ROOT


class ApplicationTests(unittest.TestCase):
    def test_video_from_an_unrelated_directory(self):
        # тест одновременно проверяет поиск весов, старт, движение стрелки и последний кадр
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            out = folder / "опыт с пробелами"
            cmd = [
                sys.executable,
                "-B",
                str(ROOT / "src/app.py"),
                "--scale",
                "148",
                "28",
                "0",
                "6000",
                "--tolerance",
                "3",
                "--output",
                str(out),
            ]
            result = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=300, check=False)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
            self.assertEqual([p.name for p in out.iterdir()], ["readings.csv"])
            with (out / "readings.csv").open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["frame"]) for r in rows], list(range(1512)))
            self.assertAlmostEqual(float(rows[-1]["time_s"]), 30.22)
            self.assertTrue(all(bool(r["value"]) == (r["status"] == "ok") for r in rows))
            self.assertGreater(sum(bool(r["angle_deg"]) for r in rows), 1480)
            self.assertLess(float(rows[0]["value"]), 100)
            self.assertTrue(2300 < float(rows[1200]["value"]) < 2700)
            self.assertTrue(800 < float(rows[-1]["value"]) < 1200)
