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
