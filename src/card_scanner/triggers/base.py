from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, Protocol

import numpy as np

from card_scanner.models import ScanDecision

FeederMode = Literal["pause_on_review", "continue_with_stack_index", "divert_bin"]


class TriggerSource(ABC):
    @abstractmethod
    def update(self, frame_bgr: np.ndarray, has_card: bool, timestamp_ms: float) -> bool:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...


class FeederController(Protocol):
    mode: FeederMode

    def feed_next(self) -> bool:
        ...

    def wait_settled(self, timeout_s: float = 5.0) -> bool:
        ...

    def acknowledge_scan(
        self, decision: ScanDecision, target_bin: int | None = None
    ) -> int | None:
        """Notify feeder of scan outcome; returns stack_index when applicable."""
        ...

    def pause(self) -> None:
        ...

    def resume(self) -> None:
        ...
