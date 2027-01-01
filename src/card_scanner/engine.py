from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from card_scanner.calibration.benchmark import (
    extract_highres_training_crops,
    save_calibration_sample,
)
from card_scanner.camera.base import CameraSource
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.hardware.ventuno_leds import VentunoLedController
from card_scanner.matching.matcher import CardMatcher
from card_scanner.models import CardRecord, MatchResult, ReviewItem, ScanRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.triggers.base import FeederController
from card_scanner.triggers.motion_settle import MotionSettleTrigger
from card_scanner.vision.detector import (
    DetectedCard,
    detect_and_deskew,
    select_and_denoise_burst,
)
from card_scanner.vision.pipeline import VisionPipeline

EventCallback = Callable[[dict], None]


@dataclass
class _StagedFrame:
    stage_id: str
    raw_frame: np.ndarray
    detected: DetectedCard
    burst_frames_used: int = 1
    rotation_deg: int = 0
    version: int = 1
    edge_warning: bool = False
    warnings: list[str] = field(default_factory=list)
    ready: bool = True
    created_at: float = field(default_factory=time.time)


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
        leds: VentunoLedController | None = None,
    ) -> None:
        self.config = config
        self.camera = camera
        self.catalog_db = catalog_db
        self.collection_db = collection_db
        self.registry = registry
        self.vision = vision
        self.matcher = matcher
        self.feeder = feeder
        self.leds = leds or VentunoLedController(
            enabled=config.leds.enabled,
            socket_path=config.leds.socket_path,
            result_hold_s=config.leds.result_hold_s,
        )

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
        self._staged: _StagedFrame | None = None
        self._last_diagnostics: dict | None = None
        self._last_scan_id: int | None = None
        self._last_scan_raw_frame: np.ndarray | None = None
        self._last_scan_crop_bgr: np.ndarray | None = None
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

    def lock_camera_manual(self, path=None) -> dict[str, bool]:
        target = path if path is not None else self.config.camera.profile_path
        with self._camera_lock:
            return self.camera.lock_manual_controls(profile_path=target)

    def capture_sharpest_burst(self, count: int | None = None) -> tuple[np.ndarray | None, int]:
        n = max(1, count if count is not None else self.config.trigger.burst_frames)
        frames: list[np.ndarray] = []
        for _ in range(n):
            f = self._safe_read_frame()
            if f is not None:
                frames.append(f)
        if not frames:
            latest = self.get_latest_frame()
            if latest is not None:
                frames.append(latest)
        if not frames:
            return None, 0
        denoised, _, used = select_and_denoise_burst(frames)
        return denoised, used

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
        self.leds.set_idle()
        self.leds.close()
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
                    if self.auto_scan:
                        ts_ms = time.monotonic() * 1000.0
                        should_scan = self.trigger.update(
                            frame,
                            has_card=(detected is not None),
                            timestamp_ms=ts_ms,
                            card_crop=(detected.warped_bgr if detected is not None else None),
                            card_contour=(detected.contour if detected is not None else None),
                        )
                    self._latest_metrics = {
                        "has_card": detected is not None,
                        "sharpness": round(detected.sharpness, 1) if detected else 0.0,
                        "glare_pct": round(detected.glare_pct, 1) if detected else 0.0,
                        "frame_ready": bool(
                            detected is not None
                            and detected.sharpness >= self.config.matching.min_sharpness
                            and detected.glare_pct <= 18.0
                            and not self._is_near_frame_edge(frame, detected.contour)
                        ),
                        "edge_warning": bool(
                            detected is not None
                            and self._is_near_frame_edge(frame, detected.contour)
                        ),
                        "trigger_state": self.trigger.state if self.auto_scan else ("staged" if self._staged is not None else "manual"),
                        "scene_diff": self.trigger.last_scene_diff,
                        "scene_hash_dist": self.trigger.last_scene_hash_dist,
                        "camera_restarts": self._camera_restarts,
                        "loop_alive": True,
                        "last_error": self._last_error,
                    }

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

    @staticmethod
    def _is_near_frame_edge(frame_bgr: np.ndarray, contour: np.ndarray, margin_px: int = 12) -> bool:
        if contour is None or contour.size == 0:
            return False
        h, w = frame_bgr.shape[:2]
        pts = contour.reshape(-1, 2)
        return bool(
            np.min(pts[:, 0]) <= margin_px
            or np.min(pts[:, 1]) <= margin_px
            or np.max(pts[:, 0]) >= (w - 1 - margin_px)
            or np.max(pts[:, 1]) >= (h - 1 - margin_px)
        )

    @staticmethod
    def _draw_framing_guide(canvas: np.ndarray, has_card: bool, frame_ready: bool) -> None:
        """Draw subtle 63:88 framing corner brackets so cards stay centered with clean mat margin."""
        h, w = canvas.shape[:2]
        # Landscape 88:63 target zone centered with ~11% vertical margin
        guide_h = int(h * 0.78)
        guide_w = int(round(guide_h * (88.0 / 63.0)))
        if guide_w > int(w * 0.86):
            guide_w = int(w * 0.86)
            guide_h = int(round(guide_w * (63.0 / 88.0)))
        x1 = (w - guide_w) // 2
        y1 = (h - guide_h) // 2
        x2 = x1 + guide_w
        y2 = y1 + guide_h
        corner = max(24, int(min(guide_w, guide_h) * 0.08))
        color = (60, 220, 100) if frame_ready else ((0, 185, 255) if has_card else (160, 175, 195))
        thick = 3 if frame_ready else 2
        # Top-left
        cv2.line(canvas, (x1, y1), (x1 + corner, y1), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1, y1 + corner), color, thick, cv2.LINE_AA)
        # Top-right
        cv2.line(canvas, (x2, y1), (x2 - corner, y1), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2, y1 + corner), color, thick, cv2.LINE_AA)
        # Bottom-left
        cv2.line(canvas, (x1, y2), (x1 + corner, y2), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1, y2 - corner), color, thick, cv2.LINE_AA)
        # Bottom-right
        cv2.line(canvas, (x2, y2), (x2 - corner, y2), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner), color, thick, cv2.LINE_AA)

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
        edge_warn = bool(detected is not None and self._is_near_frame_edge(canvas, detected.contour))
        frame_ready = bool(
            detected is not None
            and detected.sharpness >= self.config.matching.min_sharpness
            and detected.glare_pct <= 18.0
            and not edge_warn
        )
        self._draw_framing_guide(canvas, has_card=(detected is not None), frame_ready=frame_ready)

        if detected is not None:
            color = (60, 220, 100) if frame_ready else (0, 185, 255)
            cv2.polylines(canvas, [detected.contour.reshape(-1, 1, 2)], True, color, 3)
            status_tag = "FRAMED & READY" if frame_ready else ("NEAR EDGE" if edge_warn else "CHECK FOCUS/GLARE")
            label = f"{status_tag} | Sharp: {detected.sharpness:.0f} | Glare: {detected.glare_pct:.1f}%"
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
                "Step 1: Center card inside brackets, then click Frame Card",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (190, 200, 215),
                2,
                cv2.LINE_AA,
            )

        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return bytes(buf) if ok else None

    @staticmethod
    def _serialize_staged(staged: _StagedFrame) -> dict:
        d = staged.detected
        return {
            "framed": True,
            "stage_id": staged.stage_id,
            "preview_url": f"/api/scan/staged/{staged.stage_id}?v={staged.version}",
            "rotation_deg": staged.rotation_deg,
            "burst_frames_used": staged.burst_frames_used,
            "ready": staged.ready,
            "edge_warning": staged.edge_warning,
            "warnings": list(staged.warnings),
            "geometry": {
                "aspect_ratio": round(d.aspect_ratio, 3),
                "area_ratio": round(d.area_ratio, 3),
                "sharpness": round(d.sharpness, 1),
                "glare_pct": round(d.glare_pct, 1),
            },
        }

    def get_staged_info(self) -> dict | None:
        with self._lock:
            if self._staged is None:
                return None
            return self._serialize_staged(self._staged)

    def frame_card(self) -> dict:
        """Step 1: Capture a denoised burst and stage the straightened card preview without running OCR."""
        raw_frame, burst_used = self.capture_sharpest_burst()
        if raw_frame is None:
            return {
                "framed": False,
                "reason": "camera_unavailable",
                "message": "No camera frame available.",
            }
        detected = detect_and_deskew(raw_frame)
        if detected is None:
            return {
                "framed": False,
                "reason": "no_card_detected",
                "message": "No 63x88mm card detected — center the card inside the framing brackets and try again.",
            }

        # Auto-orient upright so the top of the card always faces the top of the page
        with self._lock:
            gid = self.active_game
        orient_gid = gid if gid in self.registry.all_ids() else "mtg"
        oriented_bgr, _ = self.vision.orient_card_upright(
            detected.warped_bgr, self.registry.get(orient_gid)
        )
        detected = DetectedCard(
            contour=detected.contour,
            warped_bgr=oriented_bgr,
            aspect_ratio=detected.aspect_ratio,
            area_ratio=detected.area_ratio,
            sharpness=detected.sharpness,
            glare_pct=detected.glare_pct,
        )

        edge_warn = self._is_near_frame_edge(raw_frame, detected.contour)
        warnings: list[str] = []
        if edge_warn:
            warnings.append("Card is close to frame edge — slide slightly toward the center.")
        if detected.sharpness < self.config.matching.min_sharpness:
            warnings.append(f"Low sharpness ({detected.sharpness:.0f}) — check camera focus.")
        if detected.glare_pct > 18.0:
            warnings.append(f"High glare ({detected.glare_pct:.1f}%) — soften or angle light.")

        staged = _StagedFrame(
            stage_id=uuid.uuid4().hex[:10],
            raw_frame=raw_frame,
            detected=detected,
            burst_frames_used=burst_used,
            rotation_deg=0,
            version=1,
            edge_warning=edge_warn,
            warnings=warnings,
            ready=(len(warnings) == 0),
        )
        with self._lock:
            self._staged = staged
        self.leds.flash_frame_corners()
        return self._serialize_staged(staged)

    def get_staged_preview_jpeg(
        self, stage_id: str | None = None, show_roi: bool = False
    ) -> bytes | None:
        with self._lock:
            staged = self._staged
            active_game = self.active_game
        if staged is None:
            return None
        if stage_id is not None and staged.stage_id != stage_id:
            return None
        img = staged.detected.warped_bgr.copy()
        if show_roi and active_game in self.registry.all_ids():
            h, w = img.shape[:2]
            for box in self.registry.get(active_game).roi_profile():
                cv2.rectangle(
                    img,
                    (int(box.x1 * w), int(box.y1 * h)),
                    (int(box.x2 * w), int(box.y2 * h)),
                    (0, 220, 255),
                    3,
                )
                cv2.putText(
                    img,
                    box.name,
                    (int(box.x1 * w) + 6, int(box.y1 * h) + 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 220, 255),
                    2,
                )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return bytes(buf) if ok else None

    def rotate_staged_frame(self, stage_id: str) -> dict | None:
        with self._lock:
            staged = self._staged
            if staged is None or staged.stage_id != stage_id:
                return None
            rot_bgr = cv2.rotate(staged.detected.warped_bgr, cv2.ROTATE_180)
            staged.detected = DetectedCard(
                contour=staged.detected.contour,
                warped_bgr=rot_bgr,
                aspect_ratio=staged.detected.aspect_ratio,
                area_ratio=staged.detected.area_ratio,
                sharpness=staged.detected.sharpness,
                glare_pct=staged.detected.glare_pct,
            )
            staged.rotation_deg = (staged.rotation_deg + 180) % 360
            staged.version += 1
            return self._serialize_staged(staged)

    def clear_staged_frame(self, stage_id: str | None = None) -> bool:
        with self._lock:
            if self._staged is None:
                return False
            if stage_id is not None and self._staged.stage_id != stage_id:
                return False
            self._staged = None
        self.leds.set_idle()
        return True

    def _recognize_warped(
        self,
        detected: DetectedCard,
        game_id: str,
        initial_rotated: bool = False,
    ) -> tuple[DetectedCard, MatchResult | None, bool]:
        games_to_try = [game_id] if game_id != "auto" else ["mtg", "cyberpunk"]
        best_detected = detected
        best_result: MatchResult | None = None
        best_rotated = initial_rotated

        for gid in games_to_try:
            adapter = self.registry.get(gid)
            ext = self.vision.ocr_warped_card(detected.warped_bgr, adapter)
            res = self.matcher.match(gid, ext, detected=detected)
            cur_det = detected
            cur_rot = initial_rotated

            if res.decision != "auto_accept":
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
                rank_rot = (
                    rot_res.decision == "auto_accept",
                    rot_res.confidence,
                    bool(rot_ext.type_line),
                    rot_ext.ocr_confidence,
                )
                rank_cur = (
                    res.decision == "auto_accept",
                    res.confidence,
                    bool(ext.type_line),
                    ext.ocr_confidence,
                )
                if rank_rot > rank_cur:
                    cur_det, res, cur_rot = rot_det, rot_res, (not initial_rotated)

            if best_result is None or (
                (res.decision == "auto_accept", res.confidence)
                > (best_result.decision == "auto_accept", best_result.confidence)
            ):
                best_detected = cur_det
                best_result = res
                best_rotated = cur_rot
            if res.decision == "auto_accept" and game_id != "auto":
                break
        return best_detected, best_result, best_rotated

    def process_staged_frame(
        self, stage_id: str, game_id: str | None = None
    ) -> dict:
        """Step 2: Run OCR + matching on the staged framed card and commit the result."""
        with self._lock:
            staged = self._staged
            if staged is None or staged.stage_id != stage_id:
                raise KeyError(f"Staged frame {stage_id!r} not found")
            gid = game_id or self.active_game
            session_id = self.active_session_id
            self._staged = None

        self.leds.start_processing()
        try:
            self.leds.advance_progress(25)
            detected, match_res, was_rotated = self._recognize_warped(
                staged.detected,
                gid,
                initial_rotated=(staged.rotation_deg == 180),
            )
            self.leds.advance_progress(85)
            with self._lock:
                self.trigger.mark_scanned(
                    staged.raw_frame,
                    card_crop=detected.warped_bgr,
                    card_contour=detected.contour,
                )
            result = self._commit_scan_result(
                session_id=session_id,
                detected=detected,
                match_res=match_res,
                was_rotated=was_rotated,
                best_raw_frame=staged.raw_frame,
                burst_used=staged.burst_frames_used,
            )
            self.leds.show_result(str(result.get("decision") or "idle"))
            return result
        except Exception:
            self.leds.set_idle()
            raise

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
        filename = f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
        cv2.imwrite(
            str(self.config.scans_dir / filename),
            image_bgr,
            [int(cv2.IMWRITE_PNG_COMPRESSION), 3],
        )
        return filename

    def _raw_companion_path(self, crop_filename: str | None) -> Path | None:
        if not crop_filename:
            return None
        safe_stem = Path(crop_filename).stem
        return (self.config.scans_dir / f"{safe_stem}_raw.png").resolve()

    def _save_raw_companion(self, frame_bgr: np.ndarray, crop_filename: str) -> Path | None:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        self.config.scans_dir.mkdir(parents=True, exist_ok=True)
        raw_path = self._raw_companion_path(crop_filename)
        if raw_path is None:
            return None
        cv2.imwrite(str(raw_path), frame_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        return raw_path

    def cleanup_review_raw(self, image_path: str | None) -> None:
        raw_path = self._raw_companion_path(image_path)
        if raw_path is not None and raw_path.parent == self.config.scans_dir.resolve():
            raw_path.unlink(missing_ok=True)

    def save_training_sample(
        self,
        game_id: str,
        frame_bgr: np.ndarray,
        expected_name: str,
        expected_set: str = "",
        expected_collector: str = "",
        *,
        expected_printing_id: str = "",
        finish: str = "nonfoil",
        source: str = "manual_calibration",
        prewarped_crop_bgr: np.ndarray | None = None,
        extra_meta: dict | None = None,
    ) -> Path:
        adapter = self.registry.get(game_id) if game_id in self.registry.all_ids() else None
        crop_bgr, roi_crops, metrics = extract_highres_training_crops(
            frame_bgr,
            adapter=adapter,
            target_size=(945, 1320),
            prewarped_crop_bgr=prewarped_crop_bgr,
        )
        cam_controls = {c.name: c.value for c in self.get_camera_controls()}
        merged_meta: dict = dict(metrics)
        if cam_controls:
            merged_meta["camera_controls"] = cam_controls
        if extra_meta:
            merged_meta.update(extra_meta)
        return save_calibration_sample(
            self.config.calibration_dir,
            game_id,
            frame_bgr,
            expected_name,
            expected_set,
            expected_collector,
            expected_printing_id=expected_printing_id,
            finish=finish,
            source=source,
            crop_bgr=crop_bgr,
            roi_crops=roi_crops,
            extra_meta=merged_meta,
        )

    def save_training_sample_for_review(
        self,
        review: ReviewItem,
        chosen: CardRecord,
        finish: str = "nonfoil",
    ) -> Path | None:
        if not review.image_path:
            return None
        scans_root = self.config.scans_dir.resolve()
        crop_path = (scans_root / Path(review.image_path).name).resolve()
        raw_path = self._raw_companion_path(review.image_path)

        raw_img = (
            cv2.imread(str(raw_path))
            if raw_path is not None and raw_path.exists() and raw_path.parent == scans_root
            else None
        )
        crop_img = (
            cv2.imread(str(crop_path))
            if crop_path.exists() and crop_path.parent == scans_root
            else None
        )
        primary_frame = raw_img if raw_img is not None else crop_img
        if primary_frame is None:
            return None

        meta_path = self.save_training_sample(
            game_id=chosen.game_id,
            frame_bgr=primary_frame,
            expected_name=chosen.name,
            expected_set=chosen.set_code,
            expected_collector=chosen.collector_number,
            expected_printing_id=chosen.printing_id,
            finish=finish,
            source="review_correction",
            prewarped_crop_bgr=crop_img,
            extra_meta={
                "has_full_raw_frame": raw_img is not None,
                "ocr_raw": review.raw_ocr_text,
                "review_reason": review.reason,
                "initial_confidence": review.confidence,
            },
        )
        self.cleanup_review_raw(review.image_path)
        return meta_path

    def save_training_sample_for_scan(self, scan: ScanRecord) -> Path | None:
        raw_img: np.ndarray | None = None
        crop_img: np.ndarray | None = None
        with self._lock:
            if self._last_scan_id is not None and self._last_scan_id == scan.id:
                if self._last_scan_raw_frame is not None:
                    raw_img = self._last_scan_raw_frame.copy()
                if self._last_scan_crop_bgr is not None:
                    crop_img = self._last_scan_crop_bgr.copy()

        scans_root = self.config.scans_dir.resolve()
        if scan.image_path:
            if raw_img is None:
                raw_path = self._raw_companion_path(scan.image_path)
                if raw_path is not None and raw_path.exists() and raw_path.parent == scans_root:
                    raw_img = cv2.imread(str(raw_path))
            if crop_img is None:
                crop_path = (scans_root / Path(scan.image_path).name).resolve()
                if crop_path.exists() and crop_path.parent == scans_root:
                    crop_img = cv2.imread(str(crop_path))

        primary_frame = raw_img if raw_img is not None else crop_img
        if primary_frame is None:
            return None

        return self.save_training_sample(
            game_id=scan.game_id,
            frame_bgr=primary_frame,
            expected_name=scan.name,
            expected_set=scan.set_code,
            expected_collector=scan.collector_number,
            expected_printing_id=scan.printing_id,
            finish=scan.finish,
            source="scan_export",
            prewarped_crop_bgr=crop_img,
            extra_meta={
                "has_full_raw_frame": raw_img is not None,
                "scan_id": scan.id,
                "scan_confidence": scan.confidence,
            },
        )

    def get_scans_storage_stats(self) -> dict:
        scans_root = self.config.scans_dir
        if not scans_root.exists():
            return {"file_count": 0, "total_mb": 0.0, "prunable_count": 0, "prunable_mb": 0.0}
        pending_files: set[str] = set()
        for r in self.collection_db.list_review_items("pending"):
            if r.image_path:
                name = Path(r.image_path).name
                pending_files.add(name)
                pending_files.add(f"{Path(name).stem}_raw.png")
        total_count = 0
        total_bytes = 0
        prunable_count = 0
        prunable_bytes = 0
        for p in scans_root.iterdir():
            if not p.is_file():
                continue
            sz = p.stat().st_size
            total_count += 1
            total_bytes += sz
            if p.name not in pending_files:
                prunable_count += 1
                prunable_bytes += sz
        return {
            "file_count": total_count,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "prunable_count": prunable_count,
            "prunable_mb": round(prunable_bytes / (1024 * 1024), 2),
        }

    def prune_scan_images(self) -> dict:
        """Delete local webcam scan images not needed by pending Review Queue items."""
        scans_root = self.config.scans_dir
        if not scans_root.exists():
            return {"deleted_files": 0, "freed_mb": 0.0}
        pending_files: set[str] = set()
        for r in self.collection_db.list_review_items("pending"):
            if r.image_path:
                name = Path(r.image_path).name
                pending_files.add(name)
                pending_files.add(f"{Path(name).stem}_raw.png")
        deleted_files = 0
        freed_bytes = 0
        for p in list(scans_root.iterdir()):
            if not p.is_file() or p.name in pending_files:
                continue
            try:
                sz = p.stat().st_size
                p.unlink()
                deleted_files += 1
                freed_bytes += sz
            except OSError:
                continue
        return {
            "deleted_files": deleted_files,
            "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        }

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
                    frames[-1],
                    card_crop=(det.warped_bgr if det is not None else None),
                    card_contour=(det.contour if det is not None else None),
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
        self.leds.start_processing()
        try:
            sharpest, _, burst_used = select_and_denoise_burst(frames)
            best_raw_frame = sharpest
            self.leds.advance_progress(25)
            detected, match_res, was_rotated = self._recognize_frame(sharpest, gid)
            self.leds.advance_progress(72)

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
                        best_raw_frame = retry_frame
                        burst_used = 1

            self.leds.advance_progress(90)
            result = self._commit_scan_result(
                session_id=session_id,
                detected=detected,
                match_res=match_res,
                was_rotated=was_rotated,
                best_raw_frame=best_raw_frame,
                burst_used=burst_used,
            )
            self.leds.show_result(str(result.get("decision") or "idle"))
            return result
        except Exception:
            self.leds.set_idle()
            raise

    def _commit_scan_result(
        self,
        *,
        session_id: int,
        detected: DetectedCard | None,
        match_res: MatchResult | None,
        was_rotated: bool,
        best_raw_frame: np.ndarray,
        burst_used: int,
    ) -> dict:
        if detected is None or match_res is None:
            diag = self._build_diagnostics(detected, match_res, was_rotated, crop_name=None)
            diag["burst_frames_used"] = burst_used
            with self._lock:
                self._last_diagnostics = diag
            return {"decision": "no_card", "reason": "no_card_detected", "diagnostics": diag}

        if match_res.decision == "auto_accept" and match_res.matched_card is not None:
            card = match_res.matched_card
            crop_name = (
                self._save_crop(detected.warped_bgr, "scan")
                if self.config.save_accepted_scan_images
                else None
            )
            diag = self._build_diagnostics(detected, match_res, was_rotated, crop_name=crop_name)
            diag["burst_frames_used"] = burst_used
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
            with self._lock:
                self._last_scan_id = scan.id
                self._last_scan_raw_frame = best_raw_frame.copy()
                self._last_scan_crop_bgr = detected.warped_bgr.copy()
            if self.feeder is not None:
                self.feeder.acknowledge_scan("auto_accept")
            scan_dict = scan.model_dump()
            if card.image_uri:
                scan_dict["online_image_url"] = card.image_uri
                scan_dict["online_image_large_url"] = card.image_uri.replace("/small/", "/normal/")
            payload = {
                "type": "scan_accepted",
                "decision": "auto_accept",
                "scan": scan_dict,
                "diagnostics": diag,
            }
            self._emit(payload)
            return payload

        # Low confidence / ambiguous -> Review Queue (save lossless raw 1080p companion too!)
        crop_name = self._save_crop(detected.warped_bgr, "review")
        self._save_raw_companion(best_raw_frame, crop_name)
        diag = self._build_diagnostics(detected, match_res, was_rotated, crop_name=crop_name)
        diag["burst_frames_used"] = burst_used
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
