from __future__ import annotations

import threading
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from card_scanner.camera.base import CameraSource
from card_scanner.models import CameraControlSpec


class ReplayCameraSource(CameraSource):
    """Deterministic image-folder or in-memory frame camera for Windows dev & CI tests."""

    def __init__(
        self,
        frames: Sequence[np.ndarray] | None = None,
        image_dir: Path | None = None,
        loop: bool = True,
    ) -> None:
        self._frames: list[np.ndarray] = list(frames) if frames else []
        self.image_dir = Path(image_dir) if image_dir else None
        self.loop = loop
        self._index = 0
        self._lock = threading.Lock()
        self._controls: dict[str, CameraControlSpec] = {
            "focus_auto": CameraControlSpec(name="focus_auto", driver_name="focus_auto", kind="bool", min_value=0, max_value=1, value=0, default=1),
            "focus_absolute": CameraControlSpec(name="focus_absolute", driver_name="focus_absolute", kind="int", min_value=0, max_value=250, step=5, value=50, default=0),
            "exposure_auto": CameraControlSpec(name="exposure_auto", driver_name="exposure_auto", kind="menu", min_value=0, max_value=3, value=1, default=3),
            "exposure_absolute": CameraControlSpec(name="exposure_absolute", driver_name="exposure_absolute", kind="int", min_value=3, max_value=2047, value=166, default=250),
            "brightness": CameraControlSpec(name="brightness", driver_name="brightness", kind="int", min_value=0, max_value=255, value=128, default=128),
            "contrast": CameraControlSpec(name="contrast", driver_name="contrast", kind="int", min_value=0, max_value=255, value=128, default=128),
        }

    def open(self) -> None:
        if not self._frames and self.image_dir and self.image_dir.exists():
            exts = {".jpg", ".jpeg", ".png", ".bmp"}
            paths = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in exts)
            for p in paths:
                img = cv2.imread(str(p))
                if img is not None:
                    self._frames.append(img)

    def push_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._frames.append(frame_bgr)

    def read_frame(self) -> np.ndarray | None:
        with self._lock:
            if not self._frames:
                return None
            if self._index >= len(self._frames):
                if self.loop:
                    self._index = len(self._frames) - 1
                else:
                    return None
            frame = self._frames[self._index].copy()
            self._index += 1
            return frame

    def get_controls(self) -> list[CameraControlSpec]:
        return list(self._controls.values())

    def set_control(self, name: str, value: int) -> bool:
        if name not in self._controls:
            return False
        spec = self._controls[name]
        clamped = max(spec.min_value, min(spec.max_value, int(value)))
        self._controls[name] = spec.model_copy(update={"value": clamped})
        return True

    def close(self) -> None:
        return None
