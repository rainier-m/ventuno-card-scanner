from __future__ import annotations

from rapidfuzz import fuzz

from card_scanner.matching.thumb_cache import (
    ThumbnailCache,
    compute_visual_signature,
    visual_similarity,
)
from card_scanner.models import CandidateMatch, CardRecord, MatchResult, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB, normalize_collector
from card_scanner.vision.detector import DetectedCard


def _name_similarity(query: str, target: str) -> float:
    q = query.strip().lower()
    t = target.strip().lower()
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0
    r_full = fuzz.ratio(q, t) / 100.0
    r_token = fuzz.token_set_ratio(q, t) / 100.0
    return float(0.6 * r_full + 0.4 * r_token)


class CardMatcher:
    def __init__(
        self,
        catalog_db: CatalogDB,
        thumb_cache: ThumbnailCache,
        name_threshold: float = 0.85,
        margin_threshold: float = 0.05,
        min_sharpness: float = 35.0,
    ) -> None:
        self.catalog_db = catalog_db
        self.thumb_cache = thumb_cache
        self.name_threshold = name_threshold
        self.margin_threshold = margin_threshold
        self.min_sharpness = min_sharpness

    def _gather_candidates(
        self, game_id: str, extraction: OcrExtraction
    ) -> list[CardRecord]:
        by_id: dict[str, CardRecord] = {}

        if extraction.set_code and extraction.collector_number:
            for c in self.catalog_db.find_by_set_collector(
                game_id, extraction.set_code, extraction.collector_number
            ):
                by_id[c.printing_id] = c

        if extraction.title_text.strip():
            for c in self.catalog_db.search_by_name(game_id, extraction.title_text, limit=40):
                by_id[c.printing_id] = c

        if len(by_id) < 5:
            for line in extraction.raw_lines[:5]:
                if len(line.strip()) >= 3:
                    for c in self.catalog_db.search_by_name(game_id, line, limit=15):
                        by_id[c.printing_id] = c

        # If catalog is small (e.g. Cyberpunk seed) and FTS missed due to OCR typo, fall back to scan
        if not by_id:
            for c in self.catalog_db.list_cards(game_id, limit=250):
                by_id[c.printing_id] = c

        return list(by_id.values())

    def match(
        self,
        game_id: str,
        extraction: OcrExtraction,
        detected: DetectedCard | None = None,
    ) -> MatchResult:
        raw_cards = self._gather_candidates(game_id, extraction)
        if not raw_cards:
            return MatchResult(
                game_id=game_id,
                decision="needs_review",
                reason="no_candidates",
                confidence=0.0,
                matched_card=None,
                candidates=[],
                extraction=extraction,
            )

        ext_set = (extraction.set_code or "").strip().lower()
        ext_col = normalize_collector(extraction.collector_number or "")

        scored: list[CandidateMatch] = []
        for card in raw_cards:
            n_score = _name_similarity(extraction.title_text, card.name)
            # Also check raw lines if title OCR picked a subline
            for line in extraction.raw_lines[:4]:
                n_score = max(n_score, _name_similarity(line, card.name))

            set_match = bool(ext_set and card.set_code.lower() == ext_set)
            col_match = bool(ext_col and normalize_collector(card.collector_number) == ext_col)
            if set_match and col_match:
                c_bonus = 0.15
            elif set_match or col_match:
                c_bonus = 0.04
            else:
                c_bonus = 0.0

            base_score = min(1.0, n_score + c_bonus)
            scored.append(
                CandidateMatch(
                    card=card,
                    score=round(base_score, 4),
                    name_score=round(n_score, 4),
                    collector_bonus=c_bonus,
                )
            )

        scored.sort(key=lambda m: (m.score, m.name_score, m.collector_bonus), reverse=True)

        # Check sharpness gate (still return top-5 candidates for easy review)
        if detected is not None and detected.sharpness < self.min_sharpness:
            return MatchResult(
                game_id=game_id,
                decision="needs_review",
                reason="blurry_frame",
                confidence=scored[0].score,
                matched_card=None,
                candidates=scored[:5],
                extraction=extraction,
            )

        top = scored[0]
        if top.name_score < self.name_threshold and top.collector_bonus < 0.14:
            return MatchResult(
                game_id=game_id,
                decision="needs_review",
                reason="low_name_score",
                confidence=top.score,
                matched_card=None,
                candidates=scored[:5],
                extraction=extraction,
            )

        # Determine if visual tie-breaking is needed for close reprints
        exact_unique_collector = (
            top.collector_bonus >= 0.14
            and (len(scored) == 1 or scored[1].collector_bonus < 0.14)
        )
        needs_tiebreak = (
            len(scored) >= 2
            and not exact_unique_collector
            and (top.score - scored[1].score) < self.margin_threshold
        )

        if needs_tiebreak and detected is not None:
            query_sig = compute_visual_signature(detected.warped_bgr)
            tie_pool = [
                c for c in scored[: self.thumb_cache.max_candidates]
                if (top.score - c.score) <= 0.08
            ]
            visual_hits = 0
            for cand in tie_pool:
                cand_sig = self.thumb_cache.get_or_fetch_signature(cand.card)
                if cand_sig is not None:
                    v_score = visual_similarity(query_sig, cand_sig)
                    cand.visual_score = round(v_score, 4)
                    cand.score = round(0.55 * cand.name_score + 0.45 * v_score + cand.collector_bonus, 4)
                    visual_hits += 1
            if visual_hits >= 2:
                tie_pool.sort(key=lambda m: (m.score, m.visual_score or 0.0), reverse=True)
                rest = [c for c in scored if c not in tie_pool]
                scored = tie_pool + rest
                top = scored[0]

        if len(scored) >= 2 and not exact_unique_collector:
            margin = top.score - scored[1].score
            if margin < self.margin_threshold:
                return MatchResult(
                    game_id=game_id,
                    decision="needs_review",
                    reason="ambiguous_printing",
                    confidence=top.score,
                    matched_card=None,
                    candidates=scored[:5],
                    extraction=extraction,
                )

        return MatchResult(
            game_id=game_id,
            decision="auto_accept",
            reason="confident_match",
            confidence=min(1.0, top.score),
            matched_card=top.card,
            candidates=scored[:5],
            extraction=extraction,
        )
