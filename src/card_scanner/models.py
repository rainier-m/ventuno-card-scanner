from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CardRecord(BaseModel):
    game_id: str
    printing_id: str
    oracle_id: str = ""
    name: str
    set_code: str = ""
    set_name: str = ""
    collector_number: str = ""
    rarity: str = ""
    card_type: str = ""
    colors: list[str] = Field(default_factory=list)
    finishes: list[str] = Field(default_factory=lambda: ["nonfoil"])
    price_usd: float | None = None
    image_uri: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class OcrExtraction(BaseModel):
    game_id: str
    title_text: str = ""
    set_code: str | None = None
    collector_number: str | None = None
    type_line: str = ""
    raw_lines: list[str] = Field(default_factory=list)
    ocr_confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def raw_text(self) -> str:
        return " | ".join(line for line in self.raw_lines if line.strip())


class CandidateMatch(BaseModel):
    card: CardRecord
    score: float
    name_score: float
    collector_bonus: float = 0.0
    visual_score: float | None = None


ScanDecision = Literal["auto_accept", "needs_review"]
FinishType = Literal["nonfoil", "foil", "etched", "promo"]
BinderKind = Literal["binder", "collection", "trade", "deck"]


class MatchResult(BaseModel):
    game_id: str
    decision: ScanDecision
    reason: str
    confidence: float
    matched_card: CardRecord | None = None
    candidates: list[CandidateMatch] = Field(default_factory=list)
    extraction: OcrExtraction | None = None


class SessionRecord(BaseModel):
    id: int | None = None
    name: str
    game_id: str = "mtg"
    created_at: str = Field(default_factory=utc_now_iso)


class ScanRecord(BaseModel):
    id: int | None = None
    session_id: int
    game_id: str
    printing_id: str
    name: str
    set_code: str = ""
    set_name: str = ""
    collector_number: str = ""
    finish: str = "nonfoil"
    quantity: int = Field(default=1, ge=1)
    confidence: float = 0.0
    price_usd: float | None = None
    image_path: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class ReviewItem(BaseModel):
    id: int | None = None
    session_id: int
    game_id: str
    reason: str
    raw_ocr_text: str = ""
    confidence: float = 0.0
    image_path: str | None = None
    candidates: list[CandidateMatch] = Field(default_factory=list)
    status: Literal["pending", "resolved", "discarded"] = "pending"
    stack_index: int | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class CameraControlSpec(BaseModel):
    name: str
    driver_name: str
    kind: Literal["int", "bool", "menu"] = "int"
    min_value: int = 0
    max_value: int = 255
    step: int = 1
    value: int = 0
    default: int = 0


class BinderRecord(BaseModel):
    id: int | None = None
    name: str
    kind: BinderKind = "binder"
    game_id: str = "all"
    description: str = ""
    total_cards: int = 0
    unique_cards: int = 0
    estimated_value_usd: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class BinderItemRecord(BaseModel):
    id: int | None = None
    binder_id: int
    game_id: str
    printing_id: str
    name: str
    set_code: str = ""
    set_name: str = ""
    collector_number: str = ""
    finish: str = "nonfoil"
    quantity: int = Field(default=1, ge=1)
    price_usd: float | None = None
    image_path: str | None = None
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
