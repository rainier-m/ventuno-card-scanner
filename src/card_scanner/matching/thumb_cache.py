from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import httpx
import imagehash
import numpy as np
from PIL import Image

from card_scanner.models import CardRecord
from card_scanner.storage.catalog_db import CatalogDB

VisualSignature = tuple[str, str, list[float]]


def compute_visual_signature(image_bgr: np.ndarray) -> VisualSignature:
    resized = cv2.resize(image_bgr, (256, 356), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    dhash_hex = str(imagehash.dhash(pil_img, hash_size=8))
    phash_hex = str(imagehash.phash(pil_img, hash_size=8))

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return dhash_hex, phash_hex, [round(float(v), 5) for v in vec]


def visual_similarity(sig_a: VisualSignature, sig_b: VisualSignature) -> float:
    d_a = imagehash.hex_to_hash(sig_a[0])
    d_b = imagehash.hex_to_hash(sig_b[0])
    p_a = imagehash.hex_to_hash(sig_a[1])
    p_b = imagehash.hex_to_hash(sig_b[1])

    d_sim = 1.0 - ((d_a - d_b) / 64.0)
    p_sim = 1.0 - ((p_a - p_b) / 64.0)

    va = np.asarray(sig_a[2], dtype=np.float32)
    vb = np.asarray(sig_b[2], dtype=np.float32)
    if va.size == vb.size and va.size > 0:
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        c_sim = float(np.dot(va, vb) / denom) if denom > 1e-6 else 0.0
    else:
        c_sim = 0.0

    score = 0.35 * d_sim + 0.35 * p_sim + 0.30 * max(0.0, min(1.0, c_sim))
    return float(max(0.0, min(1.0, score)))


def _safe_filename(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", raw)[:120]


class ThumbnailCache:
    def __init__(
        self,
        thumbs_dir: Path,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
        enabled: bool = True,
        max_candidates: int = 15,
        timeout_s: float = 3.0,
        min_request_interval_s: float = 0.0,
    ) -> None:
        self.thumbs_dir = Path(thumbs_dir)
        self.catalog_db = catalog_db
        self._external_client = client
        self.enabled = enabled
        self.max_candidates = max_candidates
        self.timeout_s = timeout_s
        self.min_request_interval_s = min_request_interval_s
        self._last_fetch_ts = 0.0

    def get_or_fetch_signature(self, card: CardRecord) -> VisualSignature | None:
        cached = self.catalog_db.get_visual_hash(card.game_id, card.printing_id)
        if cached is not None:
            return cached["dhash"], cached["phash"], list(cached["color_hist"])

        game_dir = self.thumbs_dir / card.game_id
        local_path = game_dir / f"{_safe_filename(card.printing_id)}.img"
        if local_path.exists():
            img = cv2.imread(str(local_path))
            if img is not None:
                sig = compute_visual_signature(img)
                self.catalog_db.save_visual_hash(
                    card.game_id, card.printing_id, sig[0], sig[1], sig[2], str(local_path)
                )
                return sig

        if not self.enabled or not card.image_uri:
            return None

        if self.min_request_interval_s > 0:
            elapsed = time.monotonic() - self._last_fetch_ts
            if elapsed < self.min_request_interval_s:
                time.sleep(self.min_request_interval_s - elapsed)

        owns_client = self._external_client is None
        http = self._external_client or httpx.Client(
            timeout=httpx.Timeout(self.timeout_s, connect=self.timeout_s),
            headers={"User-Agent": "VentunoCardScanner/0.1"},
            follow_redirects=True,
        )
        try:
            self._last_fetch_ts = time.monotonic()
            resp = http.get(card.image_uri)
            if resp.status_code != 200 or not resp.content:
                return None
            arr = np.frombuffer(resp.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return None
            game_dir.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(resp.content)
            sig = compute_visual_signature(img)
            self.catalog_db.save_visual_hash(
                card.game_id, card.printing_id, sig[0], sig[1], sig[2], str(local_path)
            )
            return sig
        except Exception:
            return None
        finally:
            if owns_client:
                http.close()
