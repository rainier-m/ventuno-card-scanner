from __future__ import annotations

import threading
from typing import Protocol

import numpy as np


class OcrBackend(Protocol):
    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        ...


def sort_ocr_results(raw_results: list) -> list[tuple[str, float]]:
    """Sort RapidOCR [box, text, score] detections into natural top-to-bottom, left-to-right reading order.

    Groups boxes whose vertical centers fall within one line-height tolerance so slightly tilted
    card titles never read right-to-left (e.g. mana cost '3' before 'Thalia,').
    """
    parsed: list[tuple[float, float, float, str, float]] = []
    for item in raw_results:
        if len(item) < 3:
            continue
        box, raw_text, raw_score = item[0], item[1], item[2]
        text = str(raw_text).strip()
        if not text:
            continue
        score = float(raw_score)
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x_min = min(xs)
            y_center = 0.5 * (min(ys) + max(ys))
            height = max(12.0, max(ys) - min(ys))
        except Exception:
            x_min, y_center, height = 0.0, 0.0, 20.0
        parsed.append((y_center, x_min, height, text, score))

    if not parsed:
        return []

    # Sort roughly top-to-bottom, then cluster into horizontal lines
    parsed.sort(key=lambda r: (r[0], r[1]))
    lines: list[list[tuple[float, float, float, str, float]]] = []
    for entry in parsed:
        y_c, _, h, _, _ = entry
        placed = False
        for line in lines:
            avg_y = sum(r[0] for r in line) / len(line)
            avg_h = sum(r[2] for r in line) / len(line)
            if abs(y_c - avg_y) <= max(22.0, avg_h * 0.9):
                line.append(entry)
                placed = True
                break
        if not placed:
            lines.append([entry])

    # Sort each line left-to-right by x_min
    ordered: list[tuple[str, float]] = []
    for line in lines:
        line.sort(key=lambda r: r[1])
        for _, _, _, text, score in line:
            ordered.append((text, score))
    return ordered


class RapidOcrBackend:
    """Thread-safe lazy-initialized RapidOCR (ONNX Runtime) wrapper."""

    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        with self._lock:
            engine = self._ensure_loaded()
            result, _ = engine(image_bgr)
        if not result:
            return []
        return sort_ocr_results(result)
