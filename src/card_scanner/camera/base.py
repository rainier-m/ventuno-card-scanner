from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from card_scanner.models import CameraControlSpec


class CameraSource(ABC):
    @abstractmethod
    def open(self) -> None:
        ...

    @abstractmethod
    def read_frame(self) -> np.ndarray | None:
        ...

    @abstractmethod
    def get_controls(self) -> list[CameraControlSpec]:
        ...

    @abstractmethod
    def set_control(self, name: str, value: int) -> bool:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    def save_profile(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {c.name: c.value for c in self.get_controls()}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_profile(self, path: Path) -> dict[str, bool]:
        path = Path(path)
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        applied: dict[str, bool] = {}
        # Apply auto toggles before absolute values so manual focus/exposure stick
        ordered_keys = sorted(raw.keys(), key=lambda k: (0 if "auto" in k else 1, k))
        for k in ordered_keys:
            applied[k] = self.set_control(k, int(raw[k]))
        return applied

    def lock_manual_controls(self, profile_path: Path | None = None) -> dict[str, bool]:
        """Disable auto focus/exposure/white-balance and lock current settled values."""
        specs = {c.name: c for c in self.get_controls()}
        applied: dict[str, bool] = {}

        # Snapshot current auto-settled values before switching to manual
        settled_values: dict[str, int] = {}
        for abs_name in ("focus_absolute", "exposure_absolute", "white_balance_temperature", "gain"):
            if abs_name in specs:
                settled_values[abs_name] = int(specs[abs_name].value)

        # 1) Disable auto modes first (UVC exposure_auto menu uses 1 = Manual, 3 = Auto)
        if "focus_auto" in specs:
            applied["focus_auto"] = self.set_control("focus_auto", 0)
        if "exposure_auto" in specs:
            exp_spec = specs["exposure_auto"]
            manual_val = 1 if (exp_spec.kind == "menu" and exp_spec.max_value >= 3) else 0
            applied["exposure_auto"] = self.set_control("exposure_auto", manual_val)
        if "white_balance_auto" in specs:
            applied["white_balance_auto"] = self.set_control("white_balance_auto", 0)

        # 2) Re-apply captured settled values so framing/exposure stay crisp
        for abs_name, val in settled_values.items():
            applied[abs_name] = self.set_control(abs_name, val)

        if profile_path is not None:
            self.save_profile(profile_path)
        return applied
