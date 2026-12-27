from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.web.routes import build_router
from card_scanner.web.ws_hub import WebSocketHub

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    engine: ScannerEngine,
    config: AppConfig,
    start_engine: bool = True,
) -> FastAPI:
    ws_hub = WebSocketHub()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ws_hub.bind_loop(asyncio.get_running_loop())
        engine.subscribe(ws_hub.broadcast_threadsafe)
        if start_engine:
            engine.start()
        try:
            yield
        finally:
            engine.unsubscribe(ws_hub.broadcast_threadsafe)
            if start_engine:
                engine.stop()

    app = FastAPI(title="Ventuno Q Card Scanner", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def no_cache_ui_assets(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    app.include_router(build_router(engine, config, ws_hub))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app
