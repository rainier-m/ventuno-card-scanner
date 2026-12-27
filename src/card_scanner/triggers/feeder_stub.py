from __future__ import annotations

from card_scanner.models import ScanDecision
from card_scanner.triggers.base import FeederMode


class MockFeederController:
    """Phase 1 hardware-agnostic stub implementing the Phase 2 FeederController contract."""

    def __init__(self, mode: FeederMode = "continue_with_stack_index") -> None:
        self.mode: FeederMode = mode
        self.paused: bool = False
        self.review_stack_count: int = 0
        self.history: list[tuple[ScanDecision, int | None]] = []

    def feed_next(self) -> bool:
        return not self.paused

    def wait_settled(self, timeout_s: float = 5.0) -> bool:
        return not self.paused

    def acknowledge_scan(
        self, decision: ScanDecision, target_bin: int | None = None
    ) -> int | None:
        self.history.append((decision, target_bin))
        if decision == "needs_review":
            self.review_stack_count += 1
            if self.mode == "pause_on_review":
                self.paused = True
            return self.review_stack_count
        return None

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False
