from __future__ import annotations

import re
import time
from rapidfuzz import fuzz

from card_scanner.matching.thumb_cache import (
    ThumbnailCache,
    compute_visual_signature,
    visual_similarity,
)
from card_scanner.models import CandidateMatch, CardRecord, MatchResult, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB, normalize_collector
from card_scanner.vision.detector import DetectedCard


def _clean_title_for_match(text: str) -> str:
    cleaned = text.strip().lower()
    # Strip stray leading/trailing mana cost digits (e.g. "3 thes survivor thalia,")
    cleaned = re.sub(r"^\d{1,2}\s+", "", cleaned)
    cleaned = re.sub(r"\s+\d{1,2}$", "", cleaned)
    return cleaned.strip()


def _single_name_similarity(q: str, t: str) -> float:
    if not q or not t:
        return 0.0
    if q == t:
        return 1.0
    # Normalize punctuation like ":" / "—" / "," so "Johnny Silverhand Never Stop Fighting"
    # matches "Johnny Silverhand: Never Stop Fighting" cleanly.
    q_norm = re.sub(r"[:—–,\-]+", " ", q)
    q_norm = re.sub(r"\s+", " ", q_norm).strip()
    t_norm = re.sub(r"[:—–,\-]+", " ", t)
    t_norm = re.sub(r"\s+", " ", t_norm).strip()
    if q_norm == t_norm:
        return 1.0
    # Also tolerate occasional missing spaces in tight bold fonts ("NEVERSTOPFIGHTING")
    q_compact = re.sub(r"\s+", "", q_norm)
    t_compact = re.sub(r"\s+", "", t_norm)
    if q_compact and q_compact == t_compact:
        return 0.98
    # Use token_sort_ratio (order-invariant without letting 1-word tokens like "Survivor" score 1.0!)
    r_full = fuzz.ratio(q_norm, t_norm) / 100.0
    r_sort = fuzz.token_sort_ratio(q_norm, t_norm) / 100.0
    r_compact = (fuzz.ratio(q_compact, t_compact) / 100.0) * 0.96 if (len(q_compact) >= 8 and len(t_compact) >= 8) else 0.0
    return float(max(r_sort, 0.5 * r_full + 0.5 * r_sort, r_compact))


def _name_similarity(query: str, target: str) -> float:
    q = _clean_title_for_match(query)
    t = target.strip().lower()
    if not q or not t:
        return 0.0
    best = _single_name_similarity(q, t)
    # Match double-faced / split / adventure / omen cards ("Front Face // Back Face")
    # against each individual face name when OCR only sees the top title bar.
    if " // " in t:
        for face in t.split(" // "):
            face_clean = face.strip()
            if face_clean:
                best = max(best, _single_name_similarity(q, face_clean))
    return best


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
            lookup_cols = [extraction.collector_number]
            if extraction.metadata.get("is_beta") and not extraction.collector_number.startswith("β"):
                lookup_cols.append(f"β{extraction.collector_number.zfill(3)}")
            for col in lookup_cols:
                for c in self.catalog_db.find_by_set_collector(game_id, extraction.set_code, col):
                    by_id[c.printing_id] = c
            base_set = str(extraction.metadata.get("base_set_code") or "").strip()
            if base_set and not by_id:
                for c in self.catalog_db.find_by_set_collector(
                    game_id, base_set, extraction.collector_number
                ):
                    by_id[c.printing_id] = c

        if extraction.title_text.strip() and extraction.collector_number:
            # Essential for Basic Lands (800+ printings of Plains/Island/etc.) when set_code is missed
            for c in self.catalog_db.find_by_name_and_collector(
                game_id, _clean_title_for_match(extraction.title_text), extraction.collector_number
            ):
                by_id[c.printing_id] = c

        if extraction.title_text.strip() and extraction.set_code:
            # Pull exact set and token-set (e.g. "fra" + "tfra") for common tokens like Beast/Goblin
            clean_title = _clean_title_for_match(extraction.title_text)
            sc = extraction.set_code.strip().lower()
            for c in self.catalog_db.find_by_name_and_set(game_id, clean_title, sc):
                by_id[c.printing_id] = c
            if not sc.startswith("t"):
                for c in self.catalog_db.find_by_name_and_set(game_id, clean_title, f"t{sc}"):
                    by_id[c.printing_id] = c

        if extraction.title_text.strip():
            for c in self.catalog_db.search_by_name(game_id, extraction.title_text, limit=40):
                by_id[c.printing_id] = c

        # Only scan raw_lines when title_text itself yielded no catalog hits (avoids type-line noise like "Enchantment")
        if not by_id:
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
        ext_is_beta = bool(extraction.metadata.get("is_beta"))
        ext_beta_col = f"β{(extraction.collector_number or '').strip().lower().zfill(3)}" if ext_col else ""

        is_token_ocr = ("token" in (extraction.type_line or "").lower()) or bool(
            extraction.metadata.get("is_token")
        )
        has_nontoken_type = bool((extraction.type_line or "").strip()) and not is_token_ocr
        scored: list[CandidateMatch] = []
        for card in raw_cards:
            n_score = _name_similarity(extraction.title_text, card.name)
            # Only fall back to raw_lines when title_text wasn't extracted
            if not extraction.title_text.strip():
                for line in extraction.raw_lines[:4]:
                    n_score = max(n_score, _name_similarity(line, card.name))

            is_token_card = card.card_type.lower().startswith("token")
            # Penalize Token cards when we clearly read a non-token type line (e.g. Thalia vs Survivor token)
            if has_nontoken_type and is_token_card:
                n_score = max(0.0, n_score - 0.12)
            # Penalize non-token cards when footer/type explicitly indicates a Token (e.g. T0006 Leviathan)
            elif is_token_ocr and not is_token_card:
                n_score = max(0.0, n_score - 0.12)

            card_set = card.set_code.lower()
            set_match = bool(
                ext_set
                and (
                    card_set == ext_set
                    or (is_token_card and not has_nontoken_type and card_set == f"t{ext_set}")
                )
            )
            card_col_norm = normalize_collector(card.collector_number)
            card_is_beta = card_col_norm.startswith("β") or bool(card.extra.get("is_beta"))
            if ext_is_beta:
                exact_beta_match = bool(ext_col and card_col_norm == ext_beta_col)
                fallback_num_match = bool(ext_col and not card_is_beta and card_col_norm == ext_col)
                col_match = exact_beta_match or fallback_num_match
            else:
                exact_beta_match = False
                fallback_num_match = False
                col_match = bool(ext_col and card_col_norm == ext_col)
            if set_match and col_match:
                c_bonus = 0.08 if fallback_num_match else 0.15
            elif col_match and n_score >= self.name_threshold:
                # Exact collector number (e.g. "205" vs "296", or "87" vs "87p") cleanly breaks ties
                c_bonus = 0.06
            elif set_match and is_token_card and not has_nontoken_type and n_score >= 0.95:
                # Token printed with set code (e.g. "BEAST" + "FRA" -> "tfra") breaks ties cleanly
                c_bonus = 0.06
            elif set_match or col_match:
                c_bonus = 0.04
            else:
                c_bonus = 0.0

            # Keep score uncapped during ranking/margin math so collector bonuses aren't clipped at 1.0
            base_score = n_score + c_bonus
            scored.append(
                CandidateMatch(
                    card=card,
                    score=round(base_score, 4),
                    name_score=round(n_score, 4),
                    collector_bonus=c_bonus,
                )
            )

        scored.sort(key=lambda m: (m.score, m.name_score, m.collector_bonus), reverse=True)

        def _top_candidates() -> list[CandidateMatch]:
            out: list[CandidateMatch] = []
            for c in scored[:5]:
                out.append(
                    CandidateMatch(
                        card=c.card,
                        score=round(min(1.0, c.score), 4),
                        name_score=c.name_score,
                        visual_score=c.visual_score,
                        collector_bonus=c.collector_bonus,
                    )
                )
            return out

        # Check sharpness gate (still return top-5 candidates for easy review)
        if detected is not None and detected.sharpness < self.min_sharpness:
            return MatchResult(
                game_id=game_id,
                decision="needs_review",
                reason="blurry_frame",
                confidence=round(min(1.0, scored[0].score), 4),
                matched_card=None,
                candidates=_top_candidates(),
                extraction=extraction,
            )

        top = scored[0]
        # Require minimum name sanity even when set+collector matches (blocks garbage OCR accidental hits)
        if top.name_score < self.name_threshold:
            if not (top.collector_bonus >= 0.14 and top.name_score >= 0.45):
                return MatchResult(
                    game_id=game_id,
                    decision="needs_review",
                    reason="low_name_score",
                    confidence=round(min(1.0, top.score), 4),
                    matched_card=None,
                    candidates=_top_candidates(),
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

        incomplete_visual_tiebreak = False
        if needs_tiebreak and detected is not None:
            query_sig = compute_visual_signature(detected.warped_bgr)
            all_tied = [c for c in scored if (top.score - c.score) <= 0.08]
            tie_pool = all_tied[: self.thumb_cache.max_candidates]
            if len(all_tied) > len(tie_pool):
                incomplete_visual_tiebreak = True

            deadline = time.monotonic() + max(4.0, self.thumb_cache.timeout_s * 1.5)
            tie_ids = {c.card.printing_id for c in tie_pool}
            visual_hits = 0
            for cand in tie_pool:
                cand_sig = self.thumb_cache.get_or_fetch_signature(cand.card, deadline=deadline)
                if cand_sig is not None:
                    v_score = visual_similarity(query_sig, cand_sig)
                    cand.visual_score = round(v_score, 4)
                    cand.score = round(0.55 * cand.name_score + 0.45 * v_score + cand.collector_bonus, 4)
                    visual_hits += 1
                else:
                    incomplete_visual_tiebreak = True

            if visual_hits > 0:
                # Never let an un-fetched printing keep raw score 1.0 above visually scored candidates
                tie_pool.sort(
                    key=lambda m: (m.visual_score is not None, m.score, m.visual_score or 0.0),
                    reverse=True,
                )
                rest = [c for c in scored if c.card.printing_id not in tie_ids]
                scored = tie_pool + rest
                top = scored[0]

        if incomplete_visual_tiebreak:
            return MatchResult(
                game_id=game_id,
                decision="needs_review",
                reason="ambiguous_printing",
                confidence=round(min(1.0, top.score), 4),
                matched_card=None,
                candidates=_top_candidates(),
                extraction=extraction,
            )

        if len(scored) >= 2 and not exact_unique_collector:
            margin = top.score - scored[1].score
            if margin < self.margin_threshold:
                return MatchResult(
                    game_id=game_id,
                    decision="needs_review",
                    reason="ambiguous_printing",
                    confidence=round(min(1.0, top.score), 4),
                    matched_card=None,
                    candidates=_top_candidates(),
                    extraction=extraction,
                )

        return MatchResult(
            game_id=game_id,
            decision="auto_accept",
            reason="confident_match",
            confidence=round(min(1.0, top.score), 4),
            matched_card=top.card,
            candidates=_top_candidates(),
            extraction=extraction,
        )
