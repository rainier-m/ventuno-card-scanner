from __future__ import annotations

import cv2
import numpy as np

from card_scanner.triggers.base import TriggerSource


class MotionSettleTrigger(TriggerSource):
    """Fires once when a card stabilizes under the webcam; suppresses repeat scans until removed/swapped."""

    def __init__(
        self,
        settle_ms: int = 400,
        motion_threshold: float = 8.0,
        removal_diff_threshold: float = 18.0,
    ) -> None:
        self.settle_ms = float(settle_ms)
        self.motion_threshold = float(motion_threshold)
        self.removal_diff_threshold = float(removal_diff_threshold)

        self._prev_thumb: np.ndarray | None = None
        self._last_scanned_thumb: np.ndarray | None = None
        self._stable_since_ms: float | None = None
        self._locked_after_scan = False
        self._empty_streak = 0

    @staticmethod
    def _to_thumb(image_bgr: np.ndarray, size: tuple[int, int] = (120, 160)) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _mean_diff(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(cv2.absdiff(a, b)))

    def reset(self) -> None:
        self._prev_thumb = None
        self._last_scanned_thumb = None
        self._stable_since_ms = None
        self._locked_after_scan = False
        self._empty_streak = 0

    def mark_scanned(
        self, frame_bgr: np.ndarray, card_crop: np.ndarray | None = None
    ) -> None:
        """Lock trigger against re-scanning the card just captured manually."""
        source = card_crop if card_crop is not None else frame_bgr
        thumb = self._to_thumb(source)
        self._locked_after_scan = True
        self._last_scanned_thumb = thumb.copy()
        self._prev_thumb = thumb
        self._stable_since_ms = None

    def update(
        self,
        frame_bgr: np.ndarray,
        has_card: bool,
        timestamp_ms: float,
        card_crop: np.ndarray | None = None,
    ) -> bool:
        # Compare inside card_crop when available so 9%-area desk cards aren't diluted by background
        source = card_crop if (has_card and card_crop is not None) else frame_bgr
        thumb = self._to_thumb(source)

        if not has_card:
            self._empty_streak += 1
            self._stable_since_ms = None
            if self._empty_streak >= 2:
                self._locked_after_scan = False
                self._last_scanned_thumb = None
            self._prev_thumb = thumb
            return False

        self._empty_streak = 0

        # If we already scanned the card currently sitting on the bed, stay locked until card changes significantly
        if self._locked_after_scan and self._last_scanned_thumb is not None:
            diff_from_scanned = self._mean_diff(thumb, self._last_scanned_thumb)
            if diff_from_scanned < self.removal_diff_threshold:
                self._prev_thumb = thumb
                return False
            # New card placed directly without an empty frame in between
            self._locked_after_scan = False
            self._stable_since_ms = None

        if self._prev_thumb is None:
            self._prev_thumb = thumb
            self._stable_since_ms = timestamp_ms
            return False

        frame_diff = self._mean_diff(thumb, self._prev_thumb)
        self._prev_thumb = thumb

        if frame_diff > self.motion_threshold:
            self._stable_since_ms = timestamp_ms
            return False

        if self._stable_since_ms is None:
            self._stable_since_ms = timestamp_ms
            return False

        if (timestamp_ms - self._stable_since_ms) >= self.settle_ms:
            self._locked_after_scan = True
            self._last_scanned_thumb = thumb.copy()
            self._stable_since_ms = None
            return True

        return False
