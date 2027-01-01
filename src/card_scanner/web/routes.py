from __future__ import annotations

import asyncio
import json
import re
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from card_scanner.calibration.benchmark import (
    list_calibration_counts,
    run_benchmark,
)
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.models import BinderKind, FinishType
from card_scanner.network.tailscale import get_tailscale_status
from card_scanner.storage.exporters import (
    export_archidekt_csv,
    export_generic_csv,
    export_json,
    export_obsidian_markdown,
)
from card_scanner.web.ws_hub import WebSocketHub


class SettingsUpdate(BaseModel):
    active_game: str | None = None
    auto_scan: bool | None = None
    active_session_id: int | None = None
    show_roi_overlay: bool | None = None


class SessionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    game_id: str = "mtg"


class ScanPatch(BaseModel):
    finish: FinishType | None = None
    quantity: int | None = Field(default=None, ge=1)


class ScanReassignBody(BaseModel):
    game_id: str
    printing_id: str
    finish: FinishType | None = None
    quantity: int | None = Field(default=None, ge=1)
    binder_id: int | None = None


class BulkScanIdsBody(BaseModel):
    ids: list[int] = Field(min_length=1)


class BulkAddBinderBody(BaseModel):
    ids: list[int] = Field(min_length=1)
    binder_id: int


class CollectionScopeBody(BaseModel):
    session_id: int | None = None
    game_id: str | None = None
    before_iso: str | None = None


class ReviewResolveBody(BaseModel):
    game_id: str
    printing_id: str
    finish: FinishType = "nonfoil"
    binder_id: int | None = None


class BinderCreateBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: BinderKind = "binder"
    game_id: str = "all"
    description: str = ""


class BinderPatchBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    kind: BinderKind | None = None
    game_id: str | None = None
    description: str | None = None


class BinderItemMoveBody(BaseModel):
    target_binder_id: int


class BinderAddFromScanBody(BaseModel):
    scan_id: int
    quantity: int = Field(default=1, ge=1)
    finish: FinishType | None = None
    notes: str = ""


class BinderAddFromCardBody(BaseModel):
    game_id: str
    printing_id: str
    quantity: int = Field(default=1, ge=1)
    finish: FinishType = "nonfoil"
    notes: str = ""


class BinderItemPatchBody(BaseModel):
    quantity: int | None = Field(default=None, ge=1)
    finish: FinishType | None = None
    notes: str | None = None


class CameraControlUpdate(BaseModel):
    name: str
    value: int


class LedTestBody(BaseModel):
    action: Literal["frame_flash", "progress", "success", "review", "idle"]
    progress_pct: int = Field(default=65, ge=0, le=100)


class CatalogSyncBody(BaseModel):
    game_id: str


class CalibrateSampleBody(BaseModel):
    game_id: str = "mtg"
    expected_name: str = Field(min_length=1)
    expected_set: str = ""
    expected_collector: str = ""


class BenchmarkBody(BaseModel):
    game_id: str = "mtg"


def build_router(
    engine: ScannerEngine,
    config: AppConfig,
    ws_hub: WebSocketHub,
) -> APIRouter:
    router = APIRouter()

    def _enrich_records(records: list[dict]) -> list[dict]:
        if not records:
            return records
        pairs = [(r.get("game_id", ""), r.get("printing_id", "")) for r in records]
        meta_map = engine.catalog_db.get_card_metadata(pairs)
        for r in records:
            meta = meta_map.get((r.get("game_id", ""), r.get("printing_id", "")))
            if not meta:
                r.setdefault("colors", [])
                r.setdefault("card_type", "")
                r.setdefault("rarity", "")
                continue
            uri = meta.get("image_uri")
            if uri:
                r["online_image_url"] = uri
                r["online_image_large_url"] = uri.replace("/small/", "/normal/")
            r["colors"] = list(meta.get("colors") or [])
            r["card_type"] = meta.get("card_type") or ""
            r["rarity"] = meta.get("rarity") or ""
        return records

    def _enrich_one(record: dict) -> dict:
        return _enrich_records([record])[0]

    @router.get("/api/status")
    def get_status() -> dict:
        summary = engine.collection_db.collection_summary(engine.active_session_id)
        pending = engine.collection_db.list_review_items("pending")
        latest_review = pending[0].model_dump() if pending else None
        ts = get_tailscale_status()
        return {
            "active_game": engine.active_game,
            "auto_scan": engine.auto_scan,
            "active_session_id": engine.active_session_id,
            "show_roi_overlay": engine.show_roi_overlay,
            "games": [
                {"id": a.game_id, "name": a.display_name}
                for a in engine.registry.list_adapters()
            ],
            "catalog_counts": engine.catalog_db.count_by_game(),
            "calibration_counts": list_calibration_counts(config.calibration_dir),
            "metrics": engine.get_metrics(),
            "summary": summary,
            "total_binder_cards": engine.collection_db.total_binder_cards(),
            "pokewallet_configured": config.pokewallet_api_key is not None,
            "tailscale": ts.model_dump(),
            "last_diagnostics": engine.get_last_diagnostics(),
            "latest_pending_review": latest_review,
            "staged_frame": engine.get_staged_info(),
            "scans_storage": engine.get_scans_storage_stats(),
            "leds": engine.leds.get_status(),
        }

    @router.get("/api/diagnostics")
    def get_diagnostics() -> dict:
        return {
            "last_scan": engine.get_last_diagnostics(),
            "metrics": engine.get_metrics(),
            "catalog_counts": engine.catalog_db.count_by_game(),
            "recent_scans": [s.model_dump() for s in engine.collection_db.list_scans(limit=10)],
            "pending_review": [r.model_dump() for r in engine.collection_db.list_review_items("pending")[:10]],
        }

    @router.post("/api/settings")
    def update_settings(body: SettingsUpdate) -> dict:
        if body.active_game is not None:
            try:
                engine.set_active_game(body.active_game)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        if body.auto_scan is not None:
            engine.set_auto_scan(body.auto_scan)
        if body.active_session_id is not None:
            engine.set_active_session(body.active_session_id)
        if body.show_roi_overlay is not None:
            engine.set_show_roi_overlay(body.show_roi_overlay)
        return get_status()

    @router.post("/api/scan/trigger")
    def trigger_scan(game_id: str | None = None) -> dict:
        return engine.trigger_manual_scan(game_id=game_id)

    @router.post("/api/scan/frame")
    def frame_card() -> dict:
        return engine.frame_card()

    @router.get("/api/scan/staged/{stage_id}")
    def get_staged_preview(stage_id: str, roi: bool = False) -> Response:
        jpeg = engine.get_staged_preview_jpeg(stage_id=stage_id, show_roi=roi)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="Staged frame not found")
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/api/scan/staged/{stage_id}/rotate")
    def rotate_staged_card(stage_id: str) -> dict:
        info = engine.rotate_staged_frame(stage_id)
        if info is None:
            raise HTTPException(status_code=404, detail="Staged frame not found")
        return info

    @router.post("/api/scan/staged/{stage_id}/process")
    def process_staged_card(stage_id: str, game_id: str | None = None) -> dict:
        try:
            return engine.process_staged_frame(stage_id, game_id=game_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Staged frame not found or already processed")

    @router.delete("/api/scan/staged/{stage_id}")
    def cancel_staged_card(stage_id: str) -> dict:
        ok = engine.clear_staged_frame(stage_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Staged frame not found")
        return {"cleared": True, "stage_id": stage_id}

    @router.get("/api/sessions")
    def list_sessions() -> dict:
        return {
            "active_session_id": engine.active_session_id,
            "sessions": [s.model_dump() for s in engine.collection_db.list_sessions()],
        }

    @router.post("/api/sessions")
    def create_session(body: SessionCreate) -> dict:
        sess = engine.collection_db.create_session(body.name, body.game_id)
        if sess.id is not None:
            engine.set_active_session(sess.id)
        return sess.model_dump()

    @router.get("/api/collection")
    def get_collection(
        session_id: int | None = None,
        game_id: str | None = None,
        search: str | None = None,
        limit: int = 500,
    ) -> dict:
        scans = engine.collection_db.list_scans(
            session_id=session_id, game_id=game_id, search=search, limit=limit
        )
        summary = engine.collection_db.collection_summary(session_id)
        return {"items": _enrich_records([s.model_dump() for s in scans]), "summary": summary}

    @router.patch("/api/collection/{scan_id}")
    def patch_scan(scan_id: int, body: ScanPatch) -> dict:
        updated = engine.collection_db.update_scan(
            scan_id, finish=body.finish, quantity=body.quantity
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Scan not found")
        return _enrich_one(updated.model_dump())

    @router.delete("/api/collection/{scan_id}")
    def delete_scan(scan_id: int) -> dict:
        ok = engine.collection_db.delete_scan(scan_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Scan not found")
        return {"deleted": True, "id": scan_id}

    @router.post("/api/collection/bulk-delete")
    def bulk_delete_scans(body: BulkScanIdsBody) -> dict:
        deleted = engine.collection_db.delete_scans_bulk(body.ids)
        return {"deleted": deleted}

    @router.post("/api/collection/deduplicate")
    def deduplicate_collection(body: CollectionScopeBody) -> dict:
        removed = engine.collection_db.deduplicate_scans(session_id=body.session_id)
        return {"removed": removed}

    @router.post("/api/collection/clear")
    def clear_collection(body: CollectionScopeBody) -> dict:
        removed = engine.collection_db.clear_scans(
            session_id=body.session_id,
            game_id=body.game_id,
            before_iso=body.before_iso,
        )
        return {"removed": removed}

    @router.post("/api/collection/bulk-add-binder")
    def bulk_add_scans_to_binder(body: BulkAddBinderBody) -> dict:
        if engine.collection_db.get_binder(body.binder_id) is None:
            raise HTTPException(status_code=404, detail="Binder not found")
        added = 0
        for sid in body.ids:
            scan = engine.collection_db.get_scan(sid)
            if scan is not None:
                engine.collection_db.add_scan_to_binder(body.binder_id, scan, quantity=scan.quantity, finish=scan.finish)
                added += 1
        binder = engine.collection_db.get_binder(body.binder_id)
        return {
            "added": added,
            "binder": binder.model_dump() if binder else None,
            "total_binder_cards": engine.collection_db.total_binder_cards(),
        }

    @router.post("/api/collection/{scan_id}/reassign")
    def reassign_scan(scan_id: int, body: ScanReassignBody) -> dict:
        chosen = engine.catalog_db.get_card(body.game_id, body.printing_id)
        if chosen is None:
            raise HTTPException(status_code=404, detail="Chosen card not found in catalog")
        updated = engine.collection_db.reassign_scan(
            scan_id, chosen, finish=body.finish, quantity=body.quantity
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Scan not found")
        sample_path = engine.save_training_sample_for_scan(updated)
        binder_item = None
        if body.binder_id is not None:
            try:
                binder_item = engine.collection_db.add_scan_to_binder(
                    body.binder_id, updated, quantity=1, finish=updated.finish
                )
            except KeyError:
                raise HTTPException(status_code=404, detail="Selected binder not found")
        enriched = _enrich_one(updated.model_dump())
        ws_hub.broadcast_threadsafe({"type": "scan_accepted", "scan": enriched})
        result = dict(enriched)
        result["training_sample_saved"] = sample_path is not None
        result["binder_item"] = _enrich_one(binder_item.model_dump()) if binder_item is not None else None
        return result

    @router.post("/api/collection/{scan_id}/reopen-review")
    def reopen_scan_to_review(scan_id: int) -> dict:
        review = engine.collection_db.reopen_scan_to_review(scan_id)
        if review is None:
            raise HTTPException(status_code=404, detail="Scan not found")
        ws_hub.broadcast_threadsafe({"type": "scan_review", "review": review.model_dump()})
        return review.model_dump()

    @router.post("/api/collection/{scan_id}/save-sample")
    def save_scan_as_training_sample(scan_id: int) -> dict:
        scan = engine.collection_db.get_scan(scan_id)
        if scan is None:
            raise HTTPException(status_code=404, detail="Scan not found")
        meta_path = engine.save_training_sample_for_scan(scan)
        if meta_path is None:
            raise HTTPException(status_code=404, detail="No scan image available to save")
        return {
            "saved": True,
            "meta_path": str(meta_path),
            "calibration_counts": list_calibration_counts(config.calibration_dir),
        }

    @router.get("/api/review")
    def list_review(status: str = "pending") -> dict:
        items = engine.collection_db.list_review_items(status=status)
        return {"items": [i.model_dump() for i in items]}

    @router.post("/api/review/{review_id}/resolve")
    def resolve_review(review_id: int, body: ReviewResolveBody) -> dict:
        card = engine.catalog_db.get_card(body.game_id, body.printing_id)
        if card is None:
            raise HTTPException(status_code=404, detail="Chosen card not found in catalog")
        review_item = engine.collection_db.get_review_item(review_id)
        try:
            scan = engine.collection_db.resolve_review_item(
                review_id, card, finish=body.finish
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Review item not found")
        sample_path = (
            engine.save_training_sample_for_review(review_item, card, finish=body.finish)
            if review_item is not None
            else None
        )
        binder_item = None
        if body.binder_id is not None:
            try:
                binder_item = engine.collection_db.add_scan_to_binder(
                    body.binder_id, scan, quantity=1, finish=body.finish
                )
            except KeyError:
                raise HTTPException(status_code=404, detail="Selected binder not found")
        enriched = _enrich_one(scan.model_dump())
        ws_hub.broadcast_threadsafe({"type": "scan_accepted", "scan": enriched})
        result = dict(enriched)
        result["training_sample_saved"] = sample_path is not None
        result["training_sample_path"] = str(sample_path) if sample_path else None
        result["binder_item"] = _enrich_one(binder_item.model_dump()) if binder_item is not None else None
        return result

    @router.post("/api/review/{review_id}/discard")
    def discard_review(review_id: int) -> dict:
        review_item = engine.collection_db.get_review_item(review_id)
        ok = engine.collection_db.discard_review_item(review_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Pending review item not found")
        if review_item is not None:
            engine.cleanup_review_raw(review_item.image_path)
        return {"discarded": True, "id": review_id}

    @router.get("/api/catalog/search")
    def search_catalog(game_id: str = "mtg", q: str = "", limit: int = 20) -> dict:
        cards = engine.catalog_db.search_by_name(game_id, q, limit=limit)
        return {"items": [c.model_dump() for c in cards]}

    @router.post("/api/catalog/sync")
    def sync_catalog(body: CatalogSyncBody) -> dict:
        try:
            adapter = engine.registry.get(body.game_id)
            count = adapter.sync(engine.catalog_db)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        return {
            "game_id": body.game_id,
            "upserted": count,
            "catalog_counts": engine.catalog_db.count_by_game(),
        }

    @router.post("/api/catalog/import")
    async def import_catalog(
        game_id: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict:
        try:
            adapter = engine.registry.get(game_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        suffix = Path(file.filename or "upload.json").suffix.lower()
        if suffix not in (".json", ".csv"):
            raise HTTPException(status_code=400, detail="Only .json and .csv files are supported")

        max_bytes = 20 * 1024 * 1024  # 20 MB cap
        total_read = 0
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > max_bytes:
                    tmp.close()
                    tmp_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="Catalog file exceeds 20 MB limit")
                tmp.write(chunk)
        try:
            count = await asyncio.to_thread(adapter.import_file, engine.catalog_db, tmp_path)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid catalog file: {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)
        return {
            "game_id": game_id,
            "imported": count,
            "catalog_counts": engine.catalog_db.count_by_game(),
        }

    @router.get("/api/camera/controls")
    def get_camera_controls() -> dict:
        return {"controls": [c.model_dump() for c in engine.get_camera_controls()]}

    @router.post("/api/camera/controls")
    def set_camera_control(body: CameraControlUpdate) -> dict:
        ok = engine.set_camera_control(body.name, body.value)
        return {
            "ok": ok,
            "controls": [c.model_dump() for c in engine.get_camera_controls()],
        }

    @router.post("/api/camera/profile/save")
    def save_camera_profile() -> dict:
        engine.save_camera_profile(config.camera.profile_path)
        return {"saved": True, "path": str(config.camera.profile_path)}

    @router.post("/api/camera/lock-manual")
    def lock_camera_manual() -> dict:
        applied = engine.lock_camera_manual(config.camera.profile_path)
        return {
            "locked": True,
            "path": str(config.camera.profile_path),
            "applied": applied,
            "controls": [c.model_dump() for c in engine.get_camera_controls()],
        }

    @router.post("/api/calibrate/sample")
    def capture_calibration_sample(body: CalibrateSampleBody) -> dict:
        try:
            engine.registry.get(body.game_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        frame, burst_used = engine.capture_sharpest_burst()
        if frame is None:
            raise HTTPException(status_code=503, detail="No camera frame available")
        meta_path = engine.save_training_sample(
            body.game_id,
            frame,
            body.expected_name,
            body.expected_set,
            body.expected_collector,
            source="manual_calibration",
            extra_meta={"burst_frames_used": burst_used, "has_full_raw_frame": True},
        )
        return {
            "saved": True,
            "meta_path": str(meta_path),
            "burst_frames_used": burst_used,
            "calibration_counts": list_calibration_counts(config.calibration_dir),
        }

    @router.post("/api/calibrate/benchmark")
    def run_calibration_benchmark(body: BenchmarkBody) -> dict:
        try:
            adapter = engine.registry.get(body.game_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        report = run_benchmark(
            dataset_dir=config.calibration_dir / body.game_id,
            game_id=body.game_id,
            adapter=adapter,
            pipeline=engine.vision,
            matcher=engine.matcher,
        )
        return report.model_dump()

    @router.get("/api/binders")
    def list_binders() -> dict:
        engine.collection_db.get_or_create_default_binder()
        binders = engine.collection_db.list_binders()
        return {
            "binders": [b.model_dump() for b in binders],
            "total_binder_cards": engine.collection_db.total_binder_cards(),
        }

    @router.post("/api/binders")
    def create_binder(body: BinderCreateBody) -> dict:
        binder = engine.collection_db.create_binder(
            name=body.name,
            kind=body.kind,
            game_id=body.game_id,
            description=body.description,
        )
        return binder.model_dump()

    @router.patch("/api/binders/{binder_id}")
    def patch_binder(binder_id: int, body: BinderPatchBody) -> dict:
        updated = engine.collection_db.update_binder(
            binder_id,
            name=body.name,
            kind=body.kind,
            game_id=body.game_id,
            description=body.description,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Binder not found")
        return updated.model_dump()

    @router.delete("/api/binders/{binder_id}")
    def delete_binder(binder_id: int) -> dict:
        ok = engine.collection_db.delete_binder(binder_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Binder not found")
        return {"deleted": True, "id": binder_id}

    @router.get("/api/binders/{binder_id}/items")
    def list_binder_items(
        binder_id: int,
        game_id: str | None = None,
        search: str | None = None,
        limit: int = 1000,
    ) -> dict:
        binder = engine.collection_db.get_binder(binder_id)
        if binder is None:
            raise HTTPException(status_code=404, detail="Binder not found")
        items = engine.collection_db.list_binder_items(
            binder_id, game_id=game_id, search=search, limit=limit
        )
        return {
            "binder": binder.model_dump(),
            "items": _enrich_records([it.model_dump() for it in items]),
        }

    @router.post("/api/binders/{binder_id}/items/from-scan")
    def add_scan_to_binder(binder_id: int, body: BinderAddFromScanBody) -> dict:
        scan = engine.collection_db.get_scan(body.scan_id)
        if scan is None:
            raise HTTPException(status_code=404, detail="Confirmed scan not found")
        try:
            item = engine.collection_db.add_scan_to_binder(
                binder_id,
                scan,
                quantity=body.quantity,
                finish=body.finish,
                notes=body.notes,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Binder not found")
        binder = engine.collection_db.get_binder(binder_id)
        return {
            "item": _enrich_one(item.model_dump()),
            "binder": binder.model_dump() if binder else None,
            "total_binder_cards": engine.collection_db.total_binder_cards(),
        }

    @router.post("/api/binders/{binder_id}/items/from-card")
    def add_card_to_binder(binder_id: int, body: BinderAddFromCardBody) -> dict:
        card = engine.catalog_db.get_card(body.game_id, body.printing_id)
        if card is None:
            raise HTTPException(status_code=404, detail="Card not found in catalog")
        try:
            item = engine.collection_db.add_card_to_binder(
                binder_id,
                card,
                quantity=body.quantity,
                finish=body.finish,
                notes=body.notes,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Binder not found")
        binder = engine.collection_db.get_binder(binder_id)
        return {
            "item": _enrich_one(item.model_dump()),
            "binder": binder.model_dump() if binder else None,
            "total_binder_cards": engine.collection_db.total_binder_cards(),
        }

    @router.patch("/api/binders/items/{item_id}")
    def patch_binder_item(item_id: int, body: BinderItemPatchBody) -> dict:
        updated = engine.collection_db.update_binder_item(
            item_id,
            quantity=body.quantity,
            finish=body.finish,
            notes=body.notes,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Binder item not found")
        return _enrich_one(updated.model_dump())

    @router.post("/api/binders/items/{item_id}/move")
    def move_binder_item(item_id: int, body: BinderItemMoveBody) -> dict:
        try:
            moved = engine.collection_db.move_binder_item(item_id, body.target_binder_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Target binder not found")
        if moved is None:
            raise HTTPException(status_code=404, detail="Binder item not found")
        return _enrich_one(moved.model_dump())

    @router.delete("/api/binders/items/{item_id}")
    def delete_binder_item(item_id: int) -> dict:
        ok = engine.collection_db.remove_binder_item(item_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Binder item not found")
        return {"deleted": True, "id": item_id}

    @router.get("/api/binders/{binder_id}/export/{fmt}")
    def export_binder(
        binder_id: int,
        fmt: Literal["archidekt", "csv", "json", "obsidian"],
    ) -> PlainTextResponse:
        binder = engine.collection_db.get_binder(binder_id)
        if binder is None:
            raise HTTPException(status_code=404, detail="Binder not found")
        scans = engine.collection_db.binder_items_as_scans(binder_id)
        slug = re.sub(r"[^a-z0-9]+", "_", binder.name.lower()).strip("_") or "binder"
        if fmt == "archidekt":
            return PlainTextResponse(
                export_archidekt_csv(scans),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{slug}_archidekt.csv"'},
            )
        if fmt == "csv":
            return PlainTextResponse(
                export_generic_csv(scans),
                media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{slug}.csv"'},
            )
        if fmt == "json":
            return PlainTextResponse(
                export_json(scans),
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{slug}.json"'},
            )
        return PlainTextResponse(
            export_obsidian_markdown(scans, session_name=binder.name),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{slug}.md"'},
        )

    @router.get("/api/export/{fmt}")
    def export_collection(
        fmt: Literal["archidekt", "csv", "json", "obsidian"],
        session_id: int | None = None,
        game_id: str | None = None,
    ) -> PlainTextResponse:
        scans = engine.collection_db.list_scans(
            session_id=session_id, game_id=game_id, limit=10000
        )
        if fmt == "archidekt":
            content = export_archidekt_csv(scans)
            return PlainTextResponse(
                content,
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="archidekt_import.csv"'},
            )
        if fmt == "csv":
            content = export_generic_csv(scans)
            return PlainTextResponse(
                content,
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="collection.csv"'},
            )
        if fmt == "json":
            content = export_json(scans)
            return PlainTextResponse(
                content,
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="collection.json"'},
            )
        sessions = {s.id: s.name for s in engine.collection_db.list_sessions()}
        sess_name = sessions.get(session_id, "Scanned Collection") if session_id else "All Scanned Cards"
        content = export_obsidian_markdown(scans, session_name=sess_name)
        return PlainTextResponse(
            content,
            media_type="text/markdown",
            headers={"Content-Disposition": 'attachment; filename="scanned_collection.md"'},
        )

    @router.get("/api/storage/scans")
    def get_scans_storage() -> dict:
        return engine.get_scans_storage_stats()

    @router.post("/api/storage/prune-scans")
    def prune_local_scans() -> dict:
        res = engine.prune_scan_images()
        res["scans_storage"] = engine.get_scans_storage_stats()
        return res

    @router.post("/api/hardware/leds/test")
    def test_ventuno_leds(body: LedTestBody) -> dict:
        if body.action == "frame_flash":
            ok = engine.leds.flash_frame_corners()
        elif body.action == "progress":
            engine.leds.start_processing(estimated_ms=1200.0)
            engine.leds.advance_progress(body.progress_pct)
            ok = engine.leds.get_status()["connected"]
        elif body.action == "success":
            ok = engine.leds.show_result("auto_accept")
        elif body.action == "review":
            ok = engine.leds.show_result("needs_review")
        else:
            ok = engine.leds.set_idle()
        return {"ok": ok, "action": body.action, "leds": engine.leds.get_status()}

    @router.get("/api/scans/{filename}")
    def get_scan_image(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = (config.scans_dir / safe_name).resolve()
        if not target.exists() or target.parent != config.scans_dir.resolve():
            raise HTTPException(status_code=404, detail="Scan image not found")
        media = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
        return FileResponse(str(target), media_type=media)

    @router.get("/stream/mjpeg")
    async def mjpeg_stream(request: Request, roi: bool | None = None):
        async def _gen():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    jpeg = await asyncio.to_thread(
                        engine.get_latest_annotated_jpeg,
                        roi if roi is not None else engine.show_roi_overlay,
                    )
                    if jpeg:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                        )
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @router.websocket("/ws/events")
    async def websocket_events(ws: WebSocket) -> None:
        await ws_hub.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            ws_hub.disconnect(ws)
        except Exception:
            ws_hub.disconnect(ws)

    return router
