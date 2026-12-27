from __future__ import annotations

import platform

import cv2
import numpy as np

from card_scanner.camera.base import CameraSource
from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.camera.v4l2 import V4L2WebcamSource
from card_scanner.config import CameraConfig
from card_scanner.models import CameraControlSpec


class OpenCVWebcamSource(CameraSource):
    """Cross-platform OpenCV webcam backend (Windows/macOS/Linux fallback)."""

    def __init__(
        self,
        device: int | str = 0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return
        cap = cv2.VideoCapture(self.device)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap

    def read_frame(self) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def get_controls(self) -> list[CameraControlSpec]:
        if self._cap is None or not self._cap.isOpened():
            return []
        specs = [
            ("brightness", cv2.CAP_PROP_BRIGHTNESS, 0, 255),
            ("contrast", cv2.CAP_PROP_CONTRAST, 0, 255),
            ("exposure_absolute", cv2.CAP_PROP_EXPOSURE, -13, 0),
            ("focus_absolute", cv2.CAP_PROP_FOCUS, 0, 255),
        ]
        result: list[CameraControlSpec] = []
        for name, prop, lo, hi in specs:
            val = int(round(self._cap.get(prop)))
            result.append(
                CameraControlSpec(
                    name=name,
                    driver_name=name,
                    kind="int",
                    min_value=lo,
                    max_value=hi,
                    value=val,
                    default=val,
                )
            )
        return result

    def set_control(self, name: str, value: int) -> bool:
        if self._cap is None or not self._cap.isOpened():
            return False
        prop_map = {
            "brightness": cv2.CAP_PROP_BRIGHTNESS,
            "contrast": cv2.CAP_PROP_CONTRAST,
            "exposure_auto": cv2.CAP_PROP_AUTO_EXPOSURE,
            "exposure_absolute": cv2.CAP_PROP_EXPOSURE,
            "focus_auto": cv2.CAP_PROP_AUTOFOCUS,
            "focus_absolute": cv2.CAP_PROP_FOCUS,
        }
        prop = prop_map.get(name)
        if prop is None:
            return False
        return bool(self._cap.set(prop, float(value)))

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def create_camera_source(cfg: CameraConfig) -> CameraSource:
    if cfg.backend == "replay" or cfg.replay_dir is not None:
        return ReplayCameraSource(image_dir=cfg.replay_dir)
    if cfg.backend == "v4l2" or (cfg.backend == "auto" and platform.system() == "Linux"):
        return V4L2WebcamSource(
            device=cfg.device,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
        )
    return OpenCVWebcamSource(
        device=cfg.device,
        width=cfg.width,
        height=cfg.height,
        fps=cfg.fps,
    )
