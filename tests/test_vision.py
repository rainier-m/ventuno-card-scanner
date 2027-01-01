import cv2
import numpy as np
import pytest

from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.vision.detector import (
    detect_and_deskew,
    select_sharpest_frame,
)
from card_scanner.vision.pipeline import VisionPipeline


def _make_synthetic_card_frame(
    angle_deg: float = 0.0,
    glare_patch: bool = False,
    top_marker_bright: bool = True,
) -> np.ndarray:
    """Place a crisp 63:88 card onto a dark matte desk background."""
    bg = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    card_w, card_h = 378, 528  # exact 63:88 * 6
    card = np.full((card_h, card_w, 3), (170, 150, 130), dtype=np.uint8)
    cv2.rectangle(card, (8, 8), (card_w - 8, card_h - 8), (220, 210, 195), 4)
    # Add crisp texture lines inside card so Laplacian variance is high
    for y in range(60, 460, 25):
        cv2.line(card, (30, y), (card_w - 30, y), (40, 40, 40), 2)

    if top_marker_bright:
        # Put a distinct bright banner near top of card (used by orientation test)
        cv2.rectangle(card, (40, 22), (card_w - 60, 62), (240, 240, 240), -1)
    else:
        # Put bright banner at bottom instead (simulates 180-deg upside down card)
        cv2.rectangle(card, (40, card_h - 62), (card_w - 60, card_h - 22), (240, 240, 240), -1)

    if glare_patch:
        cv2.rectangle(card, (40, 80), (card_w - 40, 360), (255, 255, 255), -1)

    # Place centered on background with optional rotation
    cx, cy = 960, 540
    x0, y0 = cx - card_w // 2, cy - card_h // 2
    bg[y0 : y0 + card_h, x0 : x0 + card_w] = card
    if angle_deg != 0.0:
        mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        bg = cv2.warpAffine(bg, mat, (1920, 1080), borderValue=(25, 25, 25))
    return bg


def test_detect_and_deskew_warps_tilted_card_to_630x880():
    frame = _make_synthetic_card_frame(angle_deg=12.0)
    detected = detect_and_deskew(frame)
    assert detected is not None
    assert detected.warped_bgr.shape == (880, 630, 3)
    assert 0.61 <= detected.aspect_ratio <= 0.82
    assert detected.sharpness > 50.0
    assert detected.glare_pct < 15.0


def test_detect_and_deskew_returns_none_on_empty_desk_or_wrong_aspect():
    empty = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    assert detect_and_deskew(empty) is None

    # Wide 16:9 non-card object (aspect ~0.35 or ~2.8)
    wide = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    cv2.rectangle(wide, (300, 420), (1600, 620), (200, 200, 200), -1)
    assert detect_and_deskew(wide) is None


def test_glare_percentage_flags_white_blowout():
    normal = detect_and_deskew(_make_synthetic_card_frame(glare_patch=False))
    glare = detect_and_deskew(_make_synthetic_card_frame(glare_patch=True))
    assert normal is not None and glare is not None
    assert normal.glare_pct < 10.0
    assert glare.glare_pct > 25.0


def test_select_sharpest_frame_picks_unblurred_frame():
    crisp = _make_synthetic_card_frame()
    blur1 = cv2.GaussianBlur(crisp, (15, 15), 0)
    blur2 = cv2.GaussianBlur(crisp, (25, 25), 0)
    picked, score = select_sharpest_frame([blur1, crisp, blur2])
    assert np.array_equal(picked, crisp)
    assert score > 20.0


class _OrientationAwareStubOcr:
    """Returns text only when the bright title banner appears in the cropped title ROI."""

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        mean_val = float(np.mean(image_bgr))
        if mean_val > 210.0:
            return [("Sol Ring", 0.96)]
        return []


def test_vision_pipeline_auto_rotates_180_when_upright_ocr_empty():
    upside_down = _make_synthetic_card_frame(top_marker_bright=False)
    pipeline = VisionPipeline(ocr_backend=_OrientationAwareStubOcr())
    detected, extraction, was_rotated = pipeline.analyze_frame(upside_down, MagicAdapter())

    assert detected is not None
    assert extraction is not None
    assert was_rotated is True
    assert extraction.title_text == "Sol Ring"
    assert extraction.ocr_confidence == pytest.approx(0.96)


def test_detect_and_deskew_full_art_colored_card_on_textured_gray_playmat():
    # Simulate a textured gray Logitech playmat with a full-art red Cyberpunk Legend card (no black border)
    rng = np.random.default_rng(42)
    frame = np.full((720, 1280, 3), (168, 162, 158), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(720, 1280, 3), dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Full-art crimson/red card rotated horizontally (landscape on mat, aspect ~63:88)
    x1, y1, cw, ch = 360, 140, 520, 372
    card_patch = np.full((ch, cw, 3), (42, 36, 172), dtype=np.uint8)  # BGR crimson red
    # Add colorful interior art gradients so edge detectors don't see a simple monochrome box
    cv2.circle(card_patch, (260, 180), 110, (120, 95, 220), -1)
    cv2.rectangle(card_patch, (20, 20), (160, 340), (35, 32, 65), -1)
    frame[y1 : y1 + ch, x1 : x1 + cw] = card_patch

    detected = detect_and_deskew(frame)
    assert detected is not None
    assert detected.warped_bgr.shape == (880, 630, 3)
    assert abs(detected.aspect_ratio - (63.0 / 88.0)) < 0.06
    assert 0.15 < detected.area_ratio < 0.30


def test_orient_card_upright_flips_upside_down_cyberpunk_and_mtg_cards():
    from card_scanner.catalogs.cyberpunk import CyberpunkAdapter

    # Synthetic card whose top-half is darker (luma=60) and bottom-half is brighter (luma=200)
    upright = np.zeros((880, 630, 3), dtype=np.uint8)
    upright[:440, :] = 60
    upright[440:, :] = 200
    upside_down = cv2.rotate(upright, cv2.ROTATE_180)

    class _TopOnlyCyberpunkOcr:
        def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
            # Top-right type_line ROI sits in the darker top half when upright
            if float(np.mean(image_bgr)) < 120:
                return [("LEGEND", 0.98)]
            return []

    pipe = VisionPipeline(ocr_backend=_TopOnlyCyberpunkOcr())
    cpk = CyberpunkAdapter()

    fixed, flipped = pipe.orient_card_upright(upside_down, cpk)
    assert flipped is True
    assert float(np.mean(fixed[:440, :])) < 120

    same, flipped2 = pipe.orient_card_upright(upright, cpk)
    assert flipped2 is False
    assert float(np.mean(same[:440, :])) < 120
