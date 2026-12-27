from __future__ import annotations

import threading
from typing import Protocol

import numpy as np


class OcrBackend(Protocol):
    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        ...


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
        lines: list[tuple[str, float]] = []
        for item in result:
            # RapidOCR item format: [box, text, score]
            if len(item) >= 3:
                text = str(item[1]).strip()
                score = float(item[2])
                if text:
                    lines.append((text, score))
        return lines
