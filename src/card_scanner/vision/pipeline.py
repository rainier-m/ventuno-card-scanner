from __future__ import annotations

import cv2
import numpy as np

from card_scanner.catalogs.base import CatalogAdapter, RoiBox
from card_scanner.models import OcrExtraction
from card_scanner.vision.detector import DetectedCard, detect_and_deskew
from card_scanner.vision.ocr import OcrBackend, RapidOcrBackend


class VisionPipeline:
    def __init__(self, ocr_backend: OcrBackend | None = None) -> None:
        self.ocr_backend: OcrBackend = ocr_backend or RapidOcrBackend()

    @staticmethod
    def preprocess_for_ocr(image_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def crop_roi(image_bgr: np.ndarray, box: RoiBox) -> np.ndarray:
        h, w = image_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(box.x1 * w))))
        y1 = max(0, min(h - 1, int(round(box.y1 * h))))
        x2 = max(x1 + 1, min(w, int(round(box.x2 * w))))
        y2 = max(y1 + 1, min(h, int(round(box.y2 * h))))
        crop = image_bgr[y1:y2, x1:x2]
        rot = float(getattr(box, "rotation_deg", 0.0) or 0.0)
        if rot == -90.0 or rot == 270.0:
            return cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if rot == 90.0 or rot == -270.0:
            return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        if rot == 180.0 or rot == -180.0:
            return cv2.rotate(crop, cv2.ROTATE_180)
        if rot != 0.0:
            ch, cw = crop.shape[:2]
            cx, cy = cw / 2.0, ch / 2.0
            mat = cv2.getRotationMatrix2D((cx, cy), rot, 1.0)
            cos_v = abs(mat[0, 0])
            sin_v = abs(mat[0, 1])
            new_w = int(round(ch * sin_v + cw * cos_v))
            new_h = int(round(ch * cos_v + cw * sin_v))
            mat[0, 2] += (new_w / 2.0) - cx
            mat[1, 2] += (new_h / 2.0) - cy
            return cv2.warpAffine(crop, mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        return crop

    def _run_ocr_on_card(
        self,
        warped_bgr: np.ndarray,
        adapter: CatalogAdapter,
        allow_full_fallback: bool = True,
    ) -> tuple[OcrExtraction, bool]:
        enhanced = self.preprocess_for_ocr(warped_bgr)
        all_lines: list[str] = []
        confidences: list[float] = []
        roi_texts: dict[str, str] = {}
        roi_title_found = False

        if adapter.ocr_mode == "full":
            pairs = self.ocr_backend.extract_lines(enhanced)
            for text, conf in pairs:
                all_lines.append(text)
                confidences.append(conf)
            roi_title_found = bool(all_lines)
        else:
            for box in adapter.roi_profile():
                crop = self.crop_roi(enhanced, box)
                pairs = self.ocr_backend.extract_lines(crop)
                texts = [t for t, _ in pairs]
                sep = "\n" if adapter.game_id == "cyberpunk" else " "
                roi_texts[box.name] = sep.join(texts).strip()
                all_lines.extend(texts)
                confidences.extend(c for _, c in pairs)

            roi_title_found = bool(roi_texts.get("title") or roi_texts.get("legend_title"))
            if not roi_title_found and allow_full_fallback:
                full_pairs = self.ocr_backend.extract_lines(enhanced)
                for text, conf in full_pairs:
                    all_lines.append(text)
                    confidences.append(conf)

        extraction = adapter.parse_ocr_lines(all_lines, roi_texts=roi_texts)
        if confidences:
            extraction.ocr_confidence = float(sum(confidences) / len(confidences))
        return extraction, bool(roi_title_found and extraction.title_text.strip())

    def ocr_warped_card(
        self,
        warped_bgr: np.ndarray,
        adapter: CatalogAdapter,
    ) -> OcrExtraction:
        extraction, _ = self._run_ocr_on_card(warped_bgr, adapter, allow_full_fallback=True)
        return extraction

    def orient_card_upright(
        self,
        warped_bgr: np.ndarray,
        adapter: CatalogAdapter,
    ) -> tuple[np.ndarray, bool]:
        """Fast lightweight check to ensure a deskewed card has its top at the top of the image."""
        profile = {box.name: box for box in adapter.roi_profile()}

        def _probe_score(img: np.ndarray) -> tuple[int, float, int]:
            enh = self.preprocess_for_ocr(img)
            # Cyberpunk has a dedicated top-right card-type badge (LEGEND / UNIT / GEAR / PROGRAM)
            if adapter.game_id == "cyberpunk" and "type_line" in profile:
                t_pairs = self.ocr_backend.extract_lines(self.crop_roi(enh, profile["type_line"]))
                t_text = " ".join(t for t, _ in t_pairs).strip()
                t_conf = max((c for _, c in t_pairs), default=0.0)
                parsed = adapter.parse_ocr_lines([t_text] if t_text else [], roi_texts={"type_line": t_text})
                if parsed.type_line:
                    return (2, float(t_conf), len(t_text))
                # Fallback: check title + legend_title boxes
                best_c = 0.0
                best_len = 0
                for key in ("legend_title", "title"):
                    if key in profile:
                        pairs = self.ocr_backend.extract_lines(self.crop_roi(enh, profile[key]))
                        txt = " ".join(t for t, _ in pairs).strip()
                        letters = sum(1 for ch in txt if ch.isalpha())
                        if letters >= 3:
                            conf = sum(c for _, c in pairs) / len(pairs)
                            if (conf, letters) > (best_c, best_len):
                                best_c, best_len = float(conf), letters
                return (1 if best_len >= 3 else 0, best_c, best_len)

            # MTG / Sorcery / general: probe title ROI
            if "title" in profile:
                pairs = self.ocr_backend.extract_lines(self.crop_roi(enh, profile["title"]))
                txt = " ".join(t for t, _ in pairs).strip()
                letters = sum(1 for ch in txt if ch.isalpha())
                conf = (sum(c for _, c in pairs) / len(pairs)) if pairs else 0.0
                return (1 if letters >= 3 else 0, float(conf), letters)
            return (0, 0.0, 0)

        s0 = _probe_score(warped_bgr)
        # Fast exit when 0-deg already reads a strong upright badge/title (zero extra latency!)
        if adapter.game_id == "cyberpunk" and s0[0] >= 2:
            return warped_bgr, False
        if adapter.game_id != "cyberpunk" and s0[0] >= 1 and s0[1] >= 0.72:
            return warped_bgr, False

        rot = cv2.rotate(warped_bgr, cv2.ROTATE_180)
        s180 = _probe_score(rot)
        if s180 > s0:
            return rot, True
        return warped_bgr, False

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        adapter: CatalogAdapter,
        allow_rotate_180: bool = True,
    ) -> tuple[DetectedCard | None, OcrExtraction | None, bool]:
        detected = detect_and_deskew(frame_bgr)
        if detected is None:
            return None, None, False

        # First pass without full-card fallback so upside-down footer/copyright text doesn't mask an empty title ROI
        extraction, roi_title_found = self._run_ocr_on_card(
            detected.warped_bgr, adapter, allow_full_fallback=False
        )
        if allow_rotate_180 and (not roi_title_found or not extraction.title_text.strip()):
            rotated_img = cv2.rotate(detected.warped_bgr, cv2.ROTATE_180)
            rotated_ext, rot_title_found = self._run_ocr_on_card(
                rotated_img, adapter, allow_full_fallback=True
            )
            if (rot_title_found and not roi_title_found) or (
                rotated_ext.title_text.strip()
                and (not extraction.title_text.strip() or rotated_ext.ocr_confidence > extraction.ocr_confidence)
            ):
                detected = DetectedCard(
                    contour=detected.contour,
                    warped_bgr=rotated_img,
                    aspect_ratio=detected.aspect_ratio,
                    area_ratio=detected.area_ratio,
                    sharpness=detected.sharpness,
                    glare_pct=detected.glare_pct,
                )
                return detected, rotated_ext, True

        # If upright still lacked title ROI and 180 flip didn't beat it, run upright full-card fallback
        if not roi_title_found and adapter.ocr_mode == "roi":
            extraction, _ = self._run_ocr_on_card(
                detected.warped_bgr, adapter, allow_full_fallback=True
            )

        return detected, extraction, False
