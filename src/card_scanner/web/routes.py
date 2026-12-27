from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from card_scanner.calibration.benchmark import run_benchmark, save_calibration_sample
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.models import FinishType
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


class ReviewResolveBody(BaseModel):
    game_id: str
    printing_id: str
    finish: FinishType = "nonfoil"


class CameraControlUpdate(BaseModel):
    name: str
    value: int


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

    @router.get("/api/status")
    def get_status() -> dict:
        summary = engine.collection_db.collection_summary(engine.active_session_id)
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
            "metrics": engine.get_metrics(),
            "summary": summary,
            "pokewallet_configured": config.pokewallet_api_key is not None,
            "tailscale": ts.model_dump(),
            "last_diagnostics": engine.get_last_diagnostics(),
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
        return {"items": [s.model_dump() for s in scans], "summary": summary}

    @router.patch("/api/collection/{scan_id}")
    def patch_scan(scan_id: int, body: ScanPatch) -> dict:
        updated = engine.collection_db.update_scan(
            scan_id, finish=body.finish, quantity=body.quantity
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Scan not found")
        return updated.model_dump()

    @router.delete("/api/collection/{scan_id}")
    def delete_scan(scan_id: int) -> dict:
        ok = engine.collection_db.delete_scan(scan_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Scan not found")
        return {"deleted": True, "id": scan_id}

    @router.get("/api/review")
    def list_review(status: str = "pending") -> dict:
        items = engine.collection_db.list_review_items(status=status)
        return {"items": [i.model_dump() for i in items]}

    @router.post("/api/review/{review_id}/resolve")
    def resolve_review(review_id: int, body: ReviewResolveBody) -> dict:
        card = engine.catalog_db.get_card(body.game_id, body.printing_id)
        if card is None:
            raise HTTPException(status_code=404, detail="Chosen card not found in catalog")
        try:
            scan = engine.collection_db.resolve_review_item(
                review_id, card, finish=body.finish
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Review item not found")
        ws_hub.broadcast_threadsafe({"type": "scan_accepted", "scan": scan.model_dump()})
        return scan.model_dump()

    @router.post("/api/review/{review_id}/discard")
    def discard_review(review_id: int) -> dict:
        ok = engine.collection_db.discard_review_item(review_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Pending review item not found")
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

    @router.post("/api/calibrate/sample")
    def capture_calibration_sample(body: CalibrateSampleBody) -> dict:
        try:
            engine.registry.get(body.game_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        frame = engine.get_latest_frame()
        if frame is None:
            raise HTTPException(status_code=503, detail="No camera frame available")
        meta_path = save_calibration_sample(
            config.calibration_dir,
            body.game_id,
            frame,
            body.expected_name,
            body.expected_set,
            body.expected_collector,
        )
        return {"saved": True, "meta_path": str(meta_path)}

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

    @router.get("/api/scans/{filename}")
    def get_scan_image(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = (config.scans_dir / safe_name).resolve()
        if not target.exists() or target.parent != config.scans_dir.resolve():
            raise HTTPException(status_code=404, detail="Scan image not found")
        return FileResponse(str(target), media_type="image/jpeg")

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
