from __future__ import annotations

import re
import shutil
import subprocess

import cv2
import numpy as np

from card_scanner.camera.base import CameraSource
from card_scanner.models import CameraControlSpec

# Maps Linux V4L2 driver control names (both legacy & modern kernels) to canonical names
_DRIVER_TO_CANONICAL: dict[str, str] = {
    "brightness": "brightness",
    "contrast": "contrast",
    "saturation": "saturation",
    "gain": "gain",
    "sharpness": "sharpness",
    "exposure_auto": "exposure_auto",
    "auto_exposure": "exposure_auto",
    "exposure_absolute": "exposure_absolute",
    "exposure_time_absolute": "exposure_absolute",
    "focus_auto": "focus_auto",
    "focus_automatic_continuous": "focus_auto",
    "focus_absolute": "focus_absolute",
    "white_balance_temperature_auto": "white_balance_auto",
    "white_balance_automatic": "white_balance_auto",
    "white_balance_temperature": "white_balance_temperature",
}

_CTRL_LINE_RE = re.compile(
    r"^\s*([a-z0-9_]+)\s+0x[0-9a-f]+\s+\((int|bool|menu)\)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def parse_v4l2_controls(output: str) -> list[CameraControlSpec]:
    specs: list[CameraControlSpec] = []
    seen: set[str] = set()
    for line in output.splitlines():
        m = _CTRL_LINE_RE.match(line)
        if not m:
            continue
        driver_name = m.group(1).strip()
        canonical = _DRIVER_TO_CANONICAL.get(driver_name)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        kind = m.group(2).lower()
        rest = m.group(3)

        def _extract_int(key: str, default_val: int) -> int:
            km = re.search(rf"\b{key}=(-?\d+)\b", rest)
            return int(km.group(1)) if km else default_val

        min_v = _extract_int("min", 0)
        max_v = _extract_int("max", 1 if kind == "bool" else 255)
        step_v = _extract_int("step", 1)
        default_v = _extract_int("default", 0)
        cur_v = _extract_int("value", default_v)

        specs.append(
            CameraControlSpec(
                name=canonical,
                driver_name=driver_name,
                kind=kind,  # type: ignore[arg-type]
                min_value=min_v,
                max_value=max_v,
                step=step_v,
                value=cur_v,
                default=default_v,
            )
        )
    return specs


class V4L2WebcamSource(CameraSource):
    """Logitech 1080p Pro Stream (C922x) / UVC webcam controller over Linux V4L2."""

    def __init__(
        self,
        device: int | str = 0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
    ) -> None:
        self.device = device
        self.device_path = f"/dev/video{device}" if isinstance(device, int) else str(device)
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._driver_map: dict[str, str] = {}

    def open(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.device)
        if cap.isOpened():
            # Request MJPG so Logitech C922x delivers full 1080p @ 30fps over USB
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap
        self.get_controls()

    def read_frame(self) -> np.ndarray | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def get_controls(self) -> list[CameraControlSpec]:
        if not shutil.which("v4l2-ctl"):
            return []
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "-d", self.device_path, "--list-ctrls"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            specs = parse_v4l2_controls(proc.stdout)
            self._driver_map = {s.name: s.driver_name for s in specs}
            return specs
        except Exception:
            return []

    def set_control(self, name: str, value: int) -> bool:
        if not shutil.which("v4l2-ctl"):
            return False
        if not self._driver_map:
            self.get_controls()
        driver_name = self._driver_map.get(name, name)
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "-d", self.device_path, f"--set-ctrl={driver_name}={int(value)}"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
