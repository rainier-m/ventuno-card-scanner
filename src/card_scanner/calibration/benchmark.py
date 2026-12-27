from __future__ import annotations

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, Field

from card_scanner.catalogs.base import CatalogAdapter
from card_scanner.matching.matcher import CardMatcher
from card_scanner.storage.catalog_db import normalize_collector
from card_scanner.vision.pipeline import VisionPipeline


class BenchmarkSampleResult(BaseModel):
    sample_id: str
    expected_name: str
    expected_set: str = ""
    expected_collector: str = ""
    predicted_name: str | None = None
    predicted_set: str | None = None
    predicted_collector: str | None = None
    decision: str
    reason: str
    confidence: float
    name_ok: bool
    printing_ok: bool
    raw_ocr: str = ""
    latency_ms: float = 0.0


class BenchmarkReport(BaseModel):
    game_id: str
    total: int = 0
    detected_count: int = 0
    auto_accepted: int = 0
    name_correct: int = 0
    printing_correct: int = 0
    accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    samples: list[BenchmarkSampleResult] = Field(default_factory=list)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:40] or "card"


def save_calibration_sample(
    calibration_dir: Path,
    game_id: str,
    frame_bgr: np.ndarray,
    expected_name: str,
    expected_set: str = "",
    expected_collector: str = "",
) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", game_id):
        raise ValueError(f"Invalid game_id for calibration path: {game_id!r}")
    base_dir = Path(calibration_dir).resolve()
    game_dir = (base_dir / game_id).resolve()
    if game_dir.parent != base_dir:
        raise ValueError(f"Calibration path escapes base directory: {game_id!r}")
    game_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    sample_id = f"{ts}_{_slugify(expected_name)}"
    img_path = game_dir / f"{sample_id}.png"
    meta_path = game_dir / f"{sample_id}.json"

    cv2.imwrite(str(img_path), frame_bgr)
    meta = {
        "sample_id": sample_id,
        "game_id": game_id,
        "image_file": img_path.name,
        "expected_name": expected_name.strip(),
        "expected_set": expected_set.strip(),
        "expected_collector": expected_collector.strip(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def run_benchmark(
    dataset_dir: Path,
    game_id: str,
    adapter: CatalogAdapter,
    pipeline: VisionPipeline,
    matcher: CardMatcher,
) -> BenchmarkReport:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return BenchmarkReport(game_id=game_id)

    meta_files = sorted(dataset_dir.glob("*.json"))
    results: list[BenchmarkSampleResult] = []
    detected_count = 0
    auto_accepted = 0
    name_correct = 0
    printing_correct = 0
    total_latency = 0.0

    for mf in meta_files:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        img_path = dataset_dir / meta["image_file"]
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        t0 = time.perf_counter()
        detected, extraction, _ = pipeline.analyze_frame(frame, adapter)
        if detected is None or extraction is None:
            elapsed = (time.perf_counter() - t0) * 1000.0
            total_latency += elapsed
            results.append(
                BenchmarkSampleResult(
                    sample_id=meta["sample_id"],
                    expected_name=meta["expected_name"],
                    expected_set=meta.get("expected_set", ""),
                    expected_collector=meta.get("expected_collector", ""),
                    decision="no_card",
                    reason="no_card_detected",
                    confidence=0.0,
                    name_ok=False,
                    printing_ok=False,
                    latency_ms=round(elapsed, 1),
                )
            )
            continue

        detected_count += 1
        match_res = matcher.match(game_id, extraction, detected=detected)
        elapsed = (time.perf_counter() - t0) * 1000.0
        total_latency += elapsed

        top_card = match_res.matched_card or (match_res.candidates[0].card if match_res.candidates else None)
        pred_name = top_card.name if top_card else None
        pred_set = top_card.set_code if top_card else None
        pred_col = top_card.collector_number if top_card else None

        exp_name = meta["expected_name"].strip().lower()
        exp_set = meta.get("expected_set", "").strip().lower()
        exp_col = normalize_collector(meta.get("expected_collector", ""))

        is_name_ok = bool(pred_name and pred_name.strip().lower() == exp_name)
        is_print_ok = is_name_ok
        if is_print_ok and exp_set:
            is_print_ok = bool(pred_set and pred_set.strip().lower() == exp_set)
        if is_print_ok and exp_col:
            is_print_ok = bool(pred_col and normalize_collector(pred_col) == exp_col)

        if match_res.decision == "auto_accept":
            auto_accepted += 1
        if is_name_ok:
            name_correct += 1
        if is_print_ok:
            printing_correct += 1

        results.append(
            BenchmarkSampleResult(
                sample_id=meta["sample_id"],
                expected_name=meta["expected_name"],
                expected_set=meta.get("expected_set", ""),
                expected_collector=meta.get("expected_collector", ""),
                predicted_name=pred_name,
                predicted_set=pred_set,
                predicted_collector=pred_col,
                decision=match_res.decision,
                reason=match_res.reason,
                confidence=round(match_res.confidence, 4),
                name_ok=is_name_ok,
                printing_ok=is_print_ok,
                raw_ocr=extraction.raw_text,
                latency_ms=round(elapsed, 1),
            )
        )

    total = len(results)
    return BenchmarkReport(
        game_id=game_id,
        total=total,
        detected_count=detected_count,
        auto_accepted=auto_accepted,
        name_correct=name_correct,
        printing_correct=printing_correct,
        accuracy=round(name_correct / total, 4) if total else 0.0,
        avg_latency_ms=round(total_latency / total, 1) if total else 0.0,
        samples=results,
    )
