from __future__ import annotations

import cv2
import numpy as np

from card_scanner.triggers.base import TriggerSource


class MotionSettleTrigger(TriggerSource):
    """Fires once when a card stabilizes under the webcam; never re-scans a static card.

    Hardened against real-world webcam quirks:
    - Uses a lighting-invariant (zero-mean + dHash) physical scene check anchored to the
      scanned card's bounding box on the raw camera frame: Canny contour dropouts, wrong
      sub-contours, 60Hz lamp flicker, or auto-exposure drift on an unmoved card NEVER unlock
      the trigger.
    - Never unlocks on a single glitch frame during a direct card swap; a genuinely new card
      must remain stationary AND distinct from the locked card for the full `settle_ms`.
    - Genuinely removing the card off the mat for `empty_reset_ms` unlocks cleanly so a
      second physical copy of the same card can be scanned next.
    """

    def __init__(
        self,
        settle_ms: int = 400,
        motion_threshold: float = 8.0,
        removal_diff_threshold: float = 18.0,
        empty_reset_ms: int = 600,
        hash_diff_threshold: int = 10,
        chroma_diff_threshold: float = 12.0,
        scene_diff_threshold: float = 3.5,
        bbox_diff_threshold: float = 12.0,
        scene_hash_threshold: int = 8,
    ) -> None:
        self.settle_ms = float(settle_ms)
        self.motion_threshold = float(motion_threshold)
        self.removal_diff_threshold = float(removal_diff_threshold)
        self.empty_reset_ms = float(empty_reset_ms)
        self.hash_diff_threshold = int(hash_diff_threshold)
        self.chroma_diff_threshold = float(chroma_diff_threshold)
        self.scene_diff_threshold = float(scene_diff_threshold)
        self.bbox_diff_threshold = float(bbox_diff_threshold)
        self.scene_hash_threshold = int(scene_hash_threshold)

        self._prev_thumb: np.ndarray | None = None
        self._last_scanned_thumb: np.ndarray | None = None
        self._last_scanned_hash: np.ndarray | None = None
        self._last_scanned_chroma: np.ndarray | None = None
        self._last_scanned_bbox: tuple[int, int, int, int] | None = None
        self._last_scanned_region_zm: np.ndarray | None = None
        self._last_scanned_region_hash: np.ndarray | None = None
        self._stable_since_ms: float | None = None
        self._empty_since_ms: float | None = None
        self._locked_after_scan = False
        self.last_scene_diff: float = 0.0
        self.last_scene_hash_dist: int = 0

    @property
    def state(self) -> str:
        if self._locked_after_scan:
            if self._stable_since_ms is not None:
                return "settling"
            return "locked"
        if self._stable_since_ms is not None:
            return "settling"
        return "ready"

    @staticmethod
    def _to_thumb(image_bgr: np.ndarray, size: tuple[int, int] = (120, 160)) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _zero_mean_thumb(image_bgr: np.ndarray, size: tuple[int, int] = (120, 90)) -> np.ndarray:
        """Mean-centered grayscale thumbnail (invariant to uniform brightness/exposure shifts)."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        return small - float(np.mean(small))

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

    @staticmethod
    def _contour_bbox(
        frame_bgr: np.ndarray, contour: np.ndarray | None
    ) -> tuple[int, int, int, int] | None:
        if contour is None or contour.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        pts = contour.reshape(-1, 2)
        x1 = max(0, min(w - 1, int(np.floor(np.min(pts[:, 0])))))
        y1 = max(0, min(h - 1, int(np.floor(np.min(pts[:, 1])))))
        x2 = max(x1 + 1, min(w, int(np.ceil(np.max(pts[:, 0])))))
        y2 = max(y1 + 1, min(h, int(np.ceil(np.max(pts[:, 1])))))
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _crop_region(
        frame_bgr: np.ndarray, bbox: tuple[int, int, int, int] | None
    ) -> np.ndarray:
        if bbox is None:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        return frame_bgr[y1:y2, x1:x2]

    def _physical_scene_unchanged(self, frame_bgr: np.ndarray) -> bool:
        """True if the raw camera pixels where the last card sat have NOT materially changed."""
        if self._last_scanned_region_zm is None or self._last_scanned_region_hash is None:
            return False
        region = self._crop_region(frame_bgr, self._last_scanned_bbox)
        cur_zm = self._zero_mean_thumb(region)
        cur_hash = self._dhash_bits(region)
        zm_diff = float(np.mean(np.abs(cur_zm - self._last_scanned_region_zm)))
        h_dist = int(np.count_nonzero(cur_hash != self._last_scanned_region_hash))
        self.last_scene_diff = round(zm_diff, 2)
        self.last_scene_hash_dist = h_dist
        diff_limit = (
            self.bbox_diff_threshold
            if self._last_scanned_bbox is not None
            else self.scene_diff_threshold
        )
        return zm_diff < diff_limit and h_dist <= self.scene_hash_threshold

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
        self._last_scanned_hash = None
        self._last_scanned_chroma = None
        self._last_scanned_bbox = None
        self._last_scanned_region_zm = None
        self._last_scanned_region_hash = None
        self._stable_since_ms = None
        self._empty_since_ms = None
        self._locked_after_scan = False
        self.last_scene_diff = 0.0
        self.last_scene_hash_dist = 0

    def mark_scanned(
        self,
        frame_bgr: np.ndarray,
        card_crop: np.ndarray | None = None,
        card_contour: np.ndarray | None = None,
    ) -> None:
        """Lock trigger against re-scanning the card just captured."""
        source = card_crop if card_crop is not None else frame_bgr
        thumb = self._to_thumb(source)
        bbox = self._contour_bbox(frame_bgr, card_contour)
        region = self._crop_region(frame_bgr, bbox)
        self._locked_after_scan = True
        self._last_scanned_thumb = thumb.copy()
        self._last_scanned_hash = self._dhash_bits(source)
        self._last_scanned_chroma = self._chroma_thumb(source)
        self._last_scanned_bbox = bbox
        self._last_scanned_region_zm = self._zero_mean_thumb(region)
        self._last_scanned_region_hash = self._dhash_bits(region)
        self._prev_thumb = thumb
        self._stable_since_ms = None
        self._empty_since_ms = None

    def update(
        self,
        frame_bgr: np.ndarray,
        has_card: bool,
        timestamp_ms: float,
        card_crop: np.ndarray | None = None,
        card_contour: np.ndarray | None = None,
    ) -> bool:
        source = card_crop if (has_card and card_crop is not None) else frame_bgr
        thumb = self._to_thumb(source)

        if not has_card:
            self._stable_since_ms = None
            if self._locked_after_scan and self._physical_scene_unchanged(frame_bgr):
                # Physical pixels where the card sits haven't changed (just contour dropout or lighting flicker)
                self._empty_since_ms = None
                self._prev_thumb = thumb
                return False

            if self._empty_since_ms is None:
                self._empty_since_ms = timestamp_ms
            elif (timestamp_ms - self._empty_since_ms) >= self.empty_reset_ms:
                # Sustained genuinely empty mat -> safe to unlock for the next physical card
                self._locked_after_scan = False
                self._last_scanned_thumb = None
                self._last_scanned_hash = None
                self._last_scanned_chroma = None
                self._last_scanned_bbox = None
                self._last_scanned_region_zm = None
                self._last_scanned_region_hash = None
            self._prev_thumb = thumb
            return False

        self._empty_since_ms = None

        # While locked, stay locked whenever EITHER the physical scene OR the deskewed card is unchanged.
        # Crucially, DO NOT clear the lock on a single glitch frame — a swapped card must stay both
        # different AND stationary for the entire settle_ms before firing.
        if self._locked_after_scan and self._last_scanned_thumb is not None:
            if self._physical_scene_unchanged(frame_bgr) or self._is_same_card(source, thumb):
                self._stable_since_ms = None
                self._prev_thumb = thumb
                return False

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
            self.mark_scanned(frame_bgr, card_crop=card_crop, card_contour=card_contour)
            return True

        return False
