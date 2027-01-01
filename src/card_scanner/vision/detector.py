from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

TARGET_CARD_ASPECT = 63.0 / 88.0  # ~0.7159


@dataclass
class DetectedCard:
    contour: np.ndarray
    warped_bgr: np.ndarray
    aspect_ratio: float
    area_ratio: float
    sharpness: float
    glare_pct: float


def compute_sharpness(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_glare_pct(image_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    glare_mask = (val >= 248) & (sat <= 20)
    return float(np.mean(glare_mask) * 100.0)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    # Ensure portrait orientation (top edge shorter than side edge)
    top_w = float(np.linalg.norm(tr - tl))
    left_h = float(np.linalg.norm(bl - tl))
    if top_w > left_h:
        # Rotate points 90 deg CCW so the right edge (typical card top on desk) maps to top
        ordered = np.array([tr, br, bl, tl], dtype=np.float32)
    return ordered


def _quad_aspect(ordered_pts: np.ndarray) -> float:
    tl, tr, br, bl = ordered_pts
    w = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    h = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    if h <= 1e-6 or w <= 1e-6:
        return 0.0
    return float(min(w, h) / max(w, h))


def _quad_from_contour(
    cnt: np.ndarray,
    frame_area: float,
    min_area_ratio: float,
    max_area_ratio: float,
    aspect_tolerance: float,
    min_extent: float = 0.78,
    use_hull: bool = False,
    prefer_min_area_rect: bool = False,
) -> tuple[float, np.ndarray, float, float] | None:
    shape_cnt = cv2.convexHull(cnt) if use_hull else cnt
    area = float(cv2.contourArea(shape_cnt))
    area_ratio = area / frame_area
    if not (min_area_ratio <= area_ratio <= max_area_ratio):
        return None

    rect = cv2.minAreaRect(shape_cnt)
    rw, rh = rect[1]
    if rw <= 1e-3 or rh <= 1e-3:
        return None
    extent = area / float(rw * rh)
    if extent < min_extent:
        return None

    if prefer_min_area_rect:
        quad = _order_quad_points(cv2.boxPoints(rect))
    else:
        peri = cv2.arcLength(shape_cnt, True)
        approx = cv2.approxPolyDP(shape_cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = _order_quad_points(approx)
        else:
            quad = _order_quad_points(cv2.boxPoints(rect))

    aspect = _quad_aspect(quad)
    if abs(aspect - TARGET_CARD_ASPECT) > aspect_tolerance:
        return None
    return (area_ratio, quad, aspect, area_ratio)


def _find_best_card_quad(
    edges: np.ndarray,
    frame_area: float,
    min_area_ratio: float,
    max_area_ratio: float,
    aspect_tolerance: float,
    min_extent: float = 0.78,
) -> tuple[float, np.ndarray, float, float] | None:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_candidate: tuple[float, np.ndarray, float, float] | None = None
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        cand = _quad_from_contour(
            cnt,
            frame_area,
            min_area_ratio,
            max_area_ratio,
            aspect_tolerance,
            min_extent=min_extent,
            use_hull=False,
        )
        if cand is not None and (best_candidate is None or cand[0] > best_candidate[0]):
            best_candidate = cand
    return best_candidate


def _find_dark_border_card_quad(
    gray_blurred: np.ndarray,
    frame_area: float,
    min_area_ratio: float,
    max_area_ratio: float,
    aspect_tolerance: float,
) -> tuple[float, np.ndarray, float, float] | None:
    """Detect black-bordered TCG cards on light/colored playmats even when touching a frame edge."""
    h, w = gray_blurred.shape[:2]
    margin = max(8, int(w * 0.08))
    mat_strips = np.concatenate(
        [gray_blurred[:, :margin].reshape(-1), gray_blurred[:, w - margin :].reshape(-1)]
    )
    mat_luma = float(np.median(mat_strips))
    if mat_luma < 85.0:
        return None

    dark_thresh = min(72, int(mat_luma * 0.58))
    dark_mask = (gray_blurred < dark_thresh).astype(np.uint8) * 255
    closed = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        iterations=1,
    )
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_candidate: tuple[float, np.ndarray, float, float] | None = None
    # Sort by bounding-box area since the dark border is a hollow frame until convexHull fills it
    ranked = sorted(
        contours,
        key=lambda c: cv2.minAreaRect(c)[1][0] * cv2.minAreaRect(c)[1][1],
        reverse=True,
    )[:8]
    for cnt in ranked:
        cand = _quad_from_contour(
            cnt,
            frame_area,
            min_area_ratio,
            max_area_ratio,
            aspect_tolerance,
            min_extent=0.82,
            use_hull=True,
            prefer_min_area_rect=True,
        )
        if cand is not None and (best_candidate is None or cand[0] > best_candidate[0]):
            best_candidate = cand
    return best_candidate


def _find_lab_foreground_card_quad(
    frame_bgr: np.ndarray,
    frame_area: float,
    min_area_ratio: float,
    max_area_ratio: float,
    aspect_tolerance: float,
) -> tuple[float, np.ndarray, float, float] | None:
    """Segment full-art / colored-border cards from textured playmats via CIELAB distance."""
    h, w = frame_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    m_x = max(8, int(w * 0.08))
    m_y = max(8, int(h * 0.08))
    border_px = np.concatenate(
        [
            lab[:, :m_x].reshape(-1, 3),
            lab[:, w - m_x :].reshape(-1, 3),
            lab[:m_y, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_px, axis=0)
    bg_dist = np.sqrt(
        (border_px[:, 0] - bg_med[0]) ** 2
        + 2.0 * (border_px[:, 1] - bg_med[1]) ** 2
        + 2.0 * (border_px[:, 2] - bg_med[2]) ** 2
    )
    bg_mad = float(np.median(bg_dist))
    dist = np.sqrt(
        (lab[:, :, 0] - bg_med[0]) ** 2
        + 2.0 * (lab[:, :, 1] - bg_med[1]) ** 2
        + 2.0 * (lab[:, :, 2] - bg_med[2]) ** 2
    )
    thresh = max(24.0, bg_mad * 4.5 + 10.0)
    mask = (dist > thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        iterations=1,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
        iterations=2,
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_candidate: tuple[float, np.ndarray, float, float] | None = None
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
        cand = _quad_from_contour(
            cnt,
            frame_area,
            min_area_ratio,
            max_area_ratio,
            aspect_tolerance,
            min_extent=0.80,
            use_hull=True,
            prefer_min_area_rect=True,
        )
        if cand is not None and (best_candidate is None or cand[0] > best_candidate[0]):
            best_candidate = cand
    return best_candidate


def detect_and_deskew(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int] = (630, 880),
    min_area_ratio: float = 0.04,
    max_area_ratio: float = 0.92,
    aspect_tolerance: float = 0.12,
    interpolation: int = cv2.INTER_LINEAR,
) -> DetectedCard | None:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    frame_area = float(h_img * w_img)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    best_candidate = _find_best_card_quad(
        edges, frame_area, min_area_ratio, max_area_ratio, aspect_tolerance
    )

    # Pass 2: Dark-border card frame detector (resilient to edge-touching & mat stitching)
    if best_candidate is None:
        best_candidate = _find_dark_border_card_quad(
            blurred, frame_area, min_area_ratio, max_area_ratio, aspect_tolerance
        )

    # Pass 3: Color-aware fallback for borderless full-art pastel cards on colored playmats
    if best_candidate is None:
        lab = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
        e_l = cv2.Canny(lab[:, :, 0], 25, 90)
        e_a = cv2.Canny(lab[:, :, 1], 18, 65)
        e_b = cv2.Canny(lab[:, :, 2], 18, 65)
        color_edges = cv2.bitwise_or(e_l, cv2.bitwise_or(e_a, e_b))
        best_candidate = _find_best_card_quad(
            color_edges, frame_area, min_area_ratio, max_area_ratio, aspect_tolerance
        )

    # Pass 4: CIELAB background-distance segmentation for full-art / colored-border cards
    if best_candidate is None:
        best_candidate = _find_lab_foreground_card_quad(
            frame_bgr, frame_area, min_area_ratio, max_area_ratio, aspect_tolerance
        )

    if best_candidate is None:
        return None

    _, quad, aspect, area_ratio = best_candidate
    dst_w, dst_h = target_size
    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(frame_bgr, matrix, (dst_w, dst_h), flags=interpolation)

    return DetectedCard(
        contour=quad.astype(np.int32),
        warped_bgr=warped,
        aspect_ratio=aspect,
        area_ratio=area_ratio,
        sharpness=compute_sharpness(warped),
        glare_pct=compute_glare_pct(warped),
    )


def select_sharpest_frame(
    frames: Sequence[np.ndarray],
) -> tuple[np.ndarray, float]:
    if not frames:
        raise ValueError("frames sequence must not be empty")
    best_frame = frames[0]
    best_score = -1.0
    for f in frames:
        score = compute_sharpness(f)
        if score > best_score:
            best_score = score
            best_frame = f
    return best_frame, best_score


def select_and_denoise_burst(
    frames: Sequence[np.ndarray],
    max_align_diff: float = 6.0,
    min_relative_sharpness: float = 0.85,
) -> tuple[np.ndarray, float, int]:
    """Select the sharpest frame and average stationary aligned frames to cut webcam noise.

    If frames differ by more than `max_align_diff` (hand or card motion), they are excluded
    so there is zero motion ghosting.
    """
    if not frames:
        raise ValueError("frames sequence must not be empty")
    if len(frames) == 1:
        f0 = frames[0]
        return f0, compute_sharpness(f0), 1

    scored = [(f, compute_sharpness(f)) for f in frames]
    best_frame, best_score = max(scored, key=lambda item: item[1])

    ref_gray = cv2.resize(
        cv2.cvtColor(best_frame, cv2.COLOR_BGR2GRAY),
        (320, 180),
        interpolation=cv2.INTER_AREA,
    )
    sharp_floor = best_score * min_relative_sharpness

    aligned: list[np.ndarray] = [best_frame]
    for f, sc in scored:
        if f is best_frame or f.shape != best_frame.shape:
            continue
        if sc < sharp_floor:
            continue
        gray = cv2.resize(
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
            (320, 180),
            interpolation=cv2.INTER_AREA,
        )
        diff = float(np.mean(cv2.absdiff(ref_gray, gray)))
        if diff <= max_align_diff:
            aligned.append(f)

    if len(aligned) == 1:
        return best_frame, best_score, 1

    acc = np.zeros(best_frame.shape, dtype=np.float32)
    for f in aligned:
        acc += f.astype(np.float32)
    denoised = np.clip(np.rint(acc / float(len(aligned))), 0, 255).astype(np.uint8)
    return denoised, compute_sharpness(denoised), len(aligned)
