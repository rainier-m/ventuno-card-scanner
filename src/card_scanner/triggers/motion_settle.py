from __future__ import annotations

import cv2
import numpy as np

from card_scanner.triggers.base import TriggerSource


class MotionSettleTrigger(TriggerSource):
    """Fires once when a card stabilizes under the webcam; never re-scans the same card until removed or swapped.

    Hardened against real-world webcam quirks:
    - Brief contour dropouts (< empty_reset_ms) do NOT unlock the trigger.
    - Exposure/brightness shifts on the same card do NOT unlock because structural dHash + LAB chroma stay stable.
    """

    def __init__(
        self,
        settle_ms: int = 400,
        motion_threshold: float = 8.0,
        removal_diff_threshold: float = 18.0,
        empty_reset_ms: int = 600,
        hash_diff_threshold: int = 10,
        chroma_diff_threshold: float = 12.0,
    ) -> None:
        self.settle_ms = float(settle_ms)
        self.motion_threshold = float(motion_threshold)
        self.removal_diff_threshold = float(removal_diff_threshold)
        self.empty_reset_ms = float(empty_reset_ms)
        self.hash_diff_threshold = int(hash_diff_threshold)
        self.chroma_diff_threshold = float(chroma_diff_threshold)

        self._prev_thumb: np.ndarray | None = None
        self._last_scanned_thumb: np.ndarray | None = None
        self._last_scanned_frame_thumb: np.ndarray | None = None
        self._last_scanned_hash: np.ndarray | None = None
        self._last_scanned_chroma: np.ndarray | None = None
        self._stable_since_ms: float | None = None
        self._empty_since_ms: float | None = None
        self._locked_after_scan = False

    @staticmethod
    def _to_thumb(image_bgr: np.ndarray, size: tuple[int, int] = (120, 160)) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _dhash_bits(image_bgr: np.ndarray) -> np.ndarray:
        """64-bit structural difference hash (invariant to uniform brightness/exposure shifts)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        return (small[:, 1:] > small[:, :-1]).reshape(-1)

    @staticmethod
    def _chroma_thumb(image_bgr: np.ndarray) -> np.ndarray:
        """LAB a/b channels (color without luminance, invariant to exposure shifts)."""
        small = cv2.resize(image_bgr, (60, 80), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        return lab[:, :, 1:].astype(np.float32)

    @staticmethod
    def _mean_diff(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(cv2.absdiff(a, b)))

    def _is_same_card(self, source_bgr: np.ndarray, thumb: np.ndarray) -> bool:
        if self._last_scanned_thumb is None:
            return False
        raw_diff = self._mean_diff(thumb, self._last_scanned_thumb)
        if raw_diff < self.removal_diff_threshold:
            return True

        # Even if raw pixel brightness shifted (auto-exposure / hand shadow), check structural dHash + chroma
        if self._last_scanned_hash is not None and self._last_scanned_chroma is not None:
            cur_hash = self._dhash_bits(source_bgr)
            rot_hash = self._dhash_bits(cv2.rotate(source_bgr, cv2.ROTATE_180))
            h_dist = min(
                int(np.count_nonzero(cur_hash != self._last_scanned_hash)),
                int(np.count_nonzero(rot_hash != self._last_scanned_hash)),
            )
            cur_chroma = self._chroma_thumb(source_bgr)
            chroma_diff = float(np.mean(np.abs(cur_chroma - self._last_scanned_chroma)))
            if h_dist <= self.hash_diff_threshold and chroma_diff <= self.chroma_diff_threshold:
                return True
        return False

    def reset(self) -> None:
        self._prev_thumb = None
        self._last_scanned_thumb = None
        self._last_scanned_frame_thumb = None
        self._last_scanned_hash = None
        self._last_scanned_chroma = None
        self._stable_since_ms = None
        self._empty_since_ms = None
        self._locked_after_scan = False

    def mark_scanned(
        self, frame_bgr: np.ndarray, card_crop: np.ndarray | None = None
    ) -> None:
        """Lock trigger against re-scanning the card just captured."""
        source = card_crop if card_crop is not None else frame_bgr
        thumb = self._to_thumb(source)
        self._locked_after_scan = True
        self._last_scanned_thumb = thumb.copy()
        self._last_scanned_frame_thumb = self._to_thumb(frame_bgr, size=(160, 90))
        self._last_scanned_hash = self._dhash_bits(source)
        self._last_scanned_chroma = self._chroma_thumb(source)
        self._prev_thumb = thumb
        self._stable_since_ms = None
        self._empty_since_ms = None

    def update(
        self,
        frame_bgr: np.ndarray,
        has_card: bool,
        timestamp_ms: float,
        card_crop: np.ndarray | None = None,
    ) -> bool:
        source = card_crop if (has_card and card_crop is not None) else frame_bgr
        thumb = self._to_thumb(source)

        if not has_card:
            self._stable_since_ms = None
            if self._locked_after_scan and self._last_scanned_frame_thumb is not None:
                # Only treat the mat as genuinely empty if the camera frame pixels actually changed
                # (prevents Canny contour dropouts on an unmoved card from ever unlocking the trigger!)
                cur_full_thumb = self._to_thumb(frame_bgr, size=(160, 90))
                if self._mean_diff(cur_full_thumb, self._last_scanned_frame_thumb) < 4.0:
                    self._empty_since_ms = None
                    self._prev_thumb = thumb
                    return False

            if self._empty_since_ms is None:
                self._empty_since_ms = timestamp_ms
            elif (timestamp_ms - self._empty_since_ms) >= self.empty_reset_ms:
                # Sustained genuinely empty mat -> safe to unlock for the next physical card
                self._locked_after_scan = False
                self._last_scanned_thumb = None
                self._last_scanned_frame_thumb = None
                self._last_scanned_hash = None
                self._last_scanned_chroma = None
            self._prev_thumb = thumb
            return False

        self._empty_since_ms = None

        # Keep locked until a genuinely different card appears (immune to flicker & exposure shifts)
        if self._locked_after_scan and self._last_scanned_thumb is not None:
            if self._is_same_card(source, thumb):
                self._prev_thumb = thumb
                return False
            # Genuinely different card swapped onto the bed directly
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
            self.mark_scanned(frame_bgr, card_crop=card_crop)
            return True

        return False
