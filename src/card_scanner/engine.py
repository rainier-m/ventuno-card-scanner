from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Callable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from card_scanner.camera.base import CameraSource
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.matching.matcher import CardMatcher
from card_scanner.models import MatchResult, ReviewItem, ScanRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.triggers.base import FeederController
from card_scanner.triggers.motion_settle import MotionSettleTrigger
from card_scanner.vision.detector import DetectedCard, detect_and_deskew, select_sharpest_frame
from card_scanner.vision.pipeline import VisionPipeline

EventCallback = Callable[[dict], None]


class ScannerEngine:
    CAMERA_FAIL_REOPEN_THRESHOLD = 20
    CAMERA_RETRY_SLEEP_S = 0.25

    def __init__(
        self,
        config: AppConfig,
        camera: CameraSource,
        catalog_db: CatalogDB,
        collection_db: CollectionDB,
        registry: CatalogRegistry,
        vision: VisionPipeline,
        matcher: CardMatcher,
        feeder: FeederController | None = None,
    ) -> None:
        self.config = config
        self.camera = camera
        self.catalog_db = catalog_db
        self.collection_db = collection_db
        self.registry = registry
        self.vision = vision
        self.matcher = matcher
        self.feeder = feeder

        self.active_game: str = config.active_game
        self.auto_scan: bool = config.auto_scan
        self.show_roi_overlay: bool = False
        self.active_session_id: int = collection_db.get_or_create_default_session(config.active_game).id or 1

        self.trigger = MotionSettleTrigger(
            settle_ms=config.trigger.settle_ms,
            empty_reset_ms=config.trigger.empty_reset_ms,
            motion_threshold=config.trigger.motion_threshold,
            removal_diff_threshold=config.trigger.removal_diff_threshold,
        )

        self._subscribers: list[EventCallback] = []
        self._lock = threading.RLock()
        self._camera_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_detected: DetectedCard | None = None
        self._last_diagnostics: dict | None = None
        self._camera_restarts: int = 0
        self._last_error: str | None = None
        self._latest_metrics: dict[str, float | bool | int | str | None] = {
            "has_card": False,
            "sharpness": 0.0,
            "glare_pct": 0.0,
            "camera_restarts": 0,
            "loop_alive": False,
            "last_error": None,
        }

    def subscribe(self, callback: EventCallback) -> None:
        with self._lock:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: EventCallback) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def _emit(self, payload: dict) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(payload)
            except Exception:
                continue

    def set_active_game(self, game_id: str) -> None:
        if game_id != "auto" and game_id not in self.registry.all_ids():
            raise ValueError(f"Unsupported game_id: {game_id}")
        with self._lock:
            self.active_game = game_id
        self._emit({"type": "status_changed", "active_game": game_id})

    def set_auto_scan(self, enabled: bool) -> None:
        with self._lock:
            self.auto_scan = bool(enabled)
            self.trigger.reset()
        self._emit({"type": "status_changed", "auto_scan": self.auto_scan})

    def set_active_session(self, session_id: int) -> None:
        with self._lock:
            self.active_session_id = session_id
        self._emit({"type": "status_changed", "active_session_id": session_id})

    def set_show_roi_overlay(self, enabled: bool) -> None:
        with self._lock:
            self.show_roi_overlay = bool(enabled)

    def _safe_read_frame(self) -> np.ndarray | None:
        with self._camera_lock:
            return self.camera.read_frame()

    def get_camera_controls(self):
        with self._camera_lock:
            return self.camera.get_controls()

    def set_camera_control(self, name: str, value: int) -> bool:
        with self._camera_lock:
            return self.camera.set_control(name, value)

    def save_camera_profile(self, path) -> None:
        with self._camera_lock:
            self.camera.save_profile(path)

    def start(self) -> None:
        with self._camera_lock:
            self.camera.open()
            if self.config.camera.profile_path.exists():
                self.camera.load_profile(self.config.camera.profile_path)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="scanner-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        with self._camera_lock:
            self.camera.close()

    def _reopen_camera(self) -> None:
        logger.warning("Reopening camera after consecutive read failures")
        with self._camera_lock:
            try:
                self.camera.close()
            except Exception:
                pass
            time.sleep(self.CAMERA_RETRY_SLEEP_S)
            self.camera.open()
            if self.config.camera.profile_path.exists():
                self.camera.load_profile(self.config.camera.profile_path)
        with self._lock:
            self._camera_restarts += 1
            self._latest_metrics["camera_restarts"] = self._camera_restarts

    def _run_loop(self) -> None:
        consecutive_none = 0
        while not self._stop_event.is_set():
            try:
                frame = self._safe_read_frame()
                if frame is None:
                    consecutive_none += 1
                    if consecutive_none >= self.CAMERA_FAIL_REOPEN_THRESHOLD:
                        consecutive_none = 0
                        self._reopen_camera()
                    else:
                        time.sleep(0.05)
                    continue
                consecutive_none = 0

                detected = detect_and_deskew(frame)
                should_scan = False
                with self._lock:
                    self._latest_frame = frame
                    self._latest_detected = detected
                    self._latest_metrics = {
                        "has_card": detected is not None,
                        "sharpness": round(detected.sharpness, 1) if detected else 0.0,
                        "glare_pct": round(detected.glare_pct, 1) if detected else 0.0,
                        "camera_restarts": self._camera_restarts,
                        "loop_alive": True,
                        "last_error": self._last_error,
                    }
                    if self.auto_scan:
                        ts_ms = time.monotonic() * 1000.0
                        should_scan = self.trigger.update(
                            frame,
                            has_card=(detected is not None),
                            timestamp_ms=ts_ms,
                            card_crop=(detected.warped_bgr if detected is not None else None),
                        )

                if should_scan:
                    burst = [frame]
                    for _ in range(max(0, self.config.trigger.burst_frames - 1)):
                        f2 = self._safe_read_frame()
                        if f2 is not None:
                            burst.append(f2)
                    self.process_single_scan(burst)
            except Exception as exc:
                logger.exception("Unhandled error in scanner loop; keeping thread alive")
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._latest_metrics["last_error"] = self._last_error
                time.sleep(0.1)
                continue
            time.sleep(0.03)

    def get_latest_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_frame is not None:
                return self._latest_frame.copy()
        return self._safe_read_frame()

    def get_metrics(self) -> dict[str, float | bool | int | str | None]:
        with self._lock:
            metrics = dict(self._latest_metrics)
            metrics["loop_alive"] = bool(self._thread is not None and self._thread.is_alive())
            metrics["camera_restarts"] = self._camera_restarts
            metrics["last_error"] = self._last_error
            return metrics

    def get_last_diagnostics(self) -> dict | None:
        with self._lock:
            return dict(self._last_diagnostics) if self._last_diagnostics is not None else None

    def get_latest_annotated_jpeg(self, show_roi: bool | None = None) -> bytes | None:
        with self._lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            detected = self._latest_detected
            roi_flag = self.show_roi_overlay if show_roi is None else show_roi
            active_game = self.active_game

        if frame is None:
            frame = self._safe_read_frame()
            if frame is None:
                return None
            detected = detect_and_deskew(frame)

        canvas = frame.copy()
        if detected is not None:
            color = (60, 220, 100) if detected.sharpness >= self.config.matching.min_sharpness else (0, 185, 255)
            cv2.polylines(canvas, [detected.contour.reshape(-1, 1, 2)], True, color, 3)
            label = f"CARD | Sharpness: {detected.sharpness:.0f} | Glare: {detected.glare_pct:.1f}%"
            cv2.putText(canvas, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

            if roi_flag and active_game in self.registry.all_ids():
                # Draw small inset of deskewed card with ROI boxes in top-right corner
                inset = detected.warped_bgr.copy()
                h, w = inset.shape[:2]
                for box in self.registry.get(active_game).roi_profile():
                    cv2.rectangle(
                        inset,
                        (int(box.x1 * w), int(box.y1 * h)),
                        (int(box.x2 * w), int(box.y2 * h)),
                        (0, 220, 255),
                        3,
                    )
                    cv2.putText(
                        inset,
                        box.name,
                        (int(box.x1 * w) + 6, int(box.y1 * h) + 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 220, 255),
                        2,
                    )
                thumb = cv2.resize(inset, (210, 293))
                ch, cw = canvas.shape[:2]
                if cw > 230 and ch > 320:
                    canvas[16 : 16 + 293, cw - 226 : cw - 16] = thumb
        else:
            cv2.putText(
                canvas,
                "Waiting for 63x88mm card...",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (180, 180, 180),
                2,
                cv2.LINE_AA,
            )

        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return bytes(buf) if ok else None

    def _recognize_frame(
        self, frame_bgr: np.ndarray, game_id: str
    ) -> tuple[DetectedCard | None, MatchResult | None, bool]:
        games_to_try = [game_id] if game_id != "auto" else ["mtg", "cyberpunk"]
        best_detected: DetectedCard | None = None
        best_result: MatchResult | None = None
        best_rotated = False

        for gid in games_to_try:
            adapter = self.registry.get(gid)
            detected, extraction, was_rotated = self.vision.analyze_frame(frame_bgr, adapter)
            if detected is None or extraction is None:
                continue
            res = self.matcher.match(gid, extraction, detected=detected)

            # If upright didn't auto-accept (e.g. upside-down card whose rules text landed in the title ROI),
            # also test the 180-deg rotated crop through OCR + catalog matcher and pick the better match.
            if res.decision != "auto_accept" and not was_rotated:
                rot_bgr = cv2.rotate(detected.warped_bgr, cv2.ROTATE_180)
                rot_det = DetectedCard(
                    contour=detected.contour,
                    warped_bgr=rot_bgr,
                    aspect_ratio=detected.aspect_ratio,
                    area_ratio=detected.area_ratio,
                    sharpness=detected.sharpness,
                    glare_pct=detected.glare_pct,
                )
                rot_ext = self.vision.ocr_warped_card(rot_bgr, adapter)
                rot_res = self.matcher.match(gid, rot_ext, detected=rot_det)
                if (rot_res.decision == "auto_accept", rot_res.confidence) > (
                    res.decision == "auto_accept",
                    res.confidence,
                ):
                    detected, res, was_rotated = rot_det, rot_res, True

            if best_result is None or (
                (res.decision == "auto_accept", res.confidence)
                > (best_result.decision == "auto_accept", best_result.confidence)
            ):
                best_detected = detected
                best_result = res
                best_rotated = was_rotated
            if res.decision == "auto_accept" and game_id != "auto":
                break
        return best_detected, best_result, best_rotated

    @staticmethod
    def _build_diagnostics(
        detected: DetectedCard | None,
        match_res: MatchResult | None,
        was_rotated: bool,
        crop_name: str | None = None,
    ) -> dict:
        ext = match_res.extraction if match_res is not None else None
        return {
            "game_id": match_res.game_id if match_res else None,
            "decision": match_res.decision if match_res else "no_card",
            "reason": match_res.reason if match_res else "no_card_detected",
            "confidence": round(match_res.confidence, 4) if match_res else 0.0,
            "crop_url": f"/api/scans/{crop_name}" if crop_name else None,
            "geometry": (
                {
                    "aspect_ratio": round(detected.aspect_ratio, 3),
                    "area_ratio": round(detected.area_ratio, 3),
                    "sharpness": round(detected.sharpness, 1),
                    "glare_pct": round(detected.glare_pct, 1),
                    "rotated_180": was_rotated,
                }
                if detected is not None
                else None
            ),
            "ocr": (
                {
                    "title_text": ext.title_text,
                    "set_code": ext.set_code,
                    "collector_number": ext.collector_number,
                    "type_line": ext.type_line,
                    "raw_lines": list(ext.raw_lines),
                    "ocr_confidence": round(ext.ocr_confidence, 4),
                    "metadata": dict(ext.metadata),
                }
                if ext is not None
                else None
            ),
            "candidates": [
                {
                    "printing_id": c.card.printing_id,
                    "name": c.card.name,
                    "set_code": c.card.set_code,
                    "collector_number": c.card.collector_number,
                    "score": c.score,
                    "name_score": c.name_score,
                    "collector_bonus": c.collector_bonus,
                    "visual_score": c.visual_score,
                    "price_usd": c.card.price_usd,
                }
                for c in (match_res.candidates[:5] if match_res else [])
            ],
        }

    def _save_crop(self, image_bgr: np.ndarray, prefix: str) -> str:
        self.config.scans_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
        cv2.imwrite(str(self.config.scans_dir / filename), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return filename

    def trigger_manual_scan(self, game_id: str | None = None) -> dict:
        frames: list[np.ndarray] = []
        for _ in range(max(1, self.config.trigger.burst_frames)):
            f = self._safe_read_frame()
            if f is not None:
                frames.append(f)
        if not frames:
            latest = self.get_latest_frame()
            if latest is not None:
                frames.append(latest)
        if not frames:
            return {"decision": "no_frame", "reason": "camera_unavailable"}
        result = self.process_single_scan(frames, game_id=game_id)
        if result.get("decision") in ("auto_accept", "needs_review"):
            with self._lock:
                det = detect_and_deskew(frames[-1])
                self.trigger.mark_scanned(
                    frames[-1], card_crop=(det.warped_bgr if det is not None else None)
                )
        return result

    def process_single_scan(
        self,
        frames: Sequence[np.ndarray],
        game_id: str | None = None,
    ) -> dict:
        with self._lock:
            gid = game_id or self.active_game
            session_id = self.active_session_id
        sharpest, _ = select_sharpest_frame(frames)
        detected, match_res, was_rotated = self._recognize_frame(sharpest, gid)

        # Single fast micro-retry if blurry or low confidence — skip when frame is already sharp & only ambiguous
        should_retry = match_res is None or (
            match_res.decision == "needs_review"
            and not (
                match_res.reason == "ambiguous_printing"
                and detected is not None
                and detected.sharpness >= self.config.matching.min_sharpness
            )
        )
        if should_retry:
            if self.config.trigger.retry_delay_ms > 0:
                time.sleep(self.config.trigger.retry_delay_ms / 1000.0)
            retry_frame = self._safe_read_frame()
            if retry_frame is not None:
                retry_det, retry_res, retry_rot = self._recognize_frame(retry_frame, gid)
                if retry_res is not None and (
                    match_res is None
                    or retry_res.decision == "auto_accept"
                    or retry_res.confidence > match_res.confidence
                ):
                    detected, match_res, was_rotated = retry_det, retry_res, retry_rot

        if detected is None or match_res is None:
            diag = self._build_diagnostics(detected, match_res, was_rotated, crop_name=None)
            with self._lock:
                self._last_diagnostics = diag
            return {"decision": "no_card", "reason": "no_card_detected", "diagnostics": diag}

        if match_res.decision == "auto_accept" and match_res.matched_card is not None:
            card = match_res.matched_card
            crop_name = self._save_crop(detected.warped_bgr, "scan")
            diag = self._build_diagnostics(detected, match_res, was_rotated, crop_name=crop_name)
            with self._lock:
                self._last_diagnostics = diag
            scan = self.collection_db.add_scan(
                ScanRecord(
                    session_id=session_id,
                    game_id=card.game_id,
                    printing_id=card.printing_id,
                    name=card.name,
                    set_code=card.set_code,
                    set_name=card.set_name,
                    collector_number=card.collector_number,
                    finish="nonfoil",
                    quantity=1,
                    confidence=match_res.confidence,
                    price_usd=card.price_usd,
                    image_path=crop_name,
                )
            )
            if self.feeder is not None:
                self.feeder.acknowledge_scan("auto_accept")
            payload = {
                "type": "scan_accepted",
                "decision": "auto_accept",
                "scan": scan.model_dump(),
                "diagnostics": diag,
            }
            self._emit(payload)
            return payload

        # Low confidence / ambiguous -> Review Queue
        crop_name = self._save_crop(detected.warped_bgr, "review")
        diag = self._build_diagnostics(detected, match_res, was_rotated, crop_name=crop_name)
        with self._lock:
            self._last_diagnostics = diag
        stack_idx: int | None = None
        if self.feeder is not None:
            stack_idx = self.feeder.acknowledge_scan("needs_review")
        review = self.collection_db.add_review_item(
            ReviewItem(
                session_id=session_id,
                game_id=match_res.game_id,
                reason=match_res.reason,
                raw_ocr_text=match_res.extraction.raw_text if match_res.extraction else "",
                confidence=match_res.confidence,
                image_path=crop_name,
                candidates=match_res.candidates[:5],
                stack_index=stack_idx,
            )
        )
        payload = {
            "type": "scan_review",
            "decision": "needs_review",
            "review": review.model_dump(),
            "diagnostics": diag,
        }
        self._emit(payload)
        return payload
