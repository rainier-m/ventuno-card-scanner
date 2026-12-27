from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from card_scanner.calibration.benchmark import run_benchmark
from card_scanner.camera.opencv_cam import create_camera_source
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.network.tailscale import get_tailscale_status
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.pipeline import VisionPipeline


def _build_registry(cfg: AppConfig) -> CatalogRegistry:
    api_key = cfg.pokewallet_api_key.get_secret_value() if cfg.pokewallet_api_key else None
    return CatalogRegistry.default(pokewallet_api_key=api_key)


def cmd_sync(args: argparse.Namespace, cfg: AppConfig) -> int:
    catalog_db = CatalogDB(cfg.catalog_db_path)
    registry = _build_registry(cfg)
    targets = registry.all_ids() if args.game == "all" else [args.game]
    for gid in targets:
        adapter = registry.get(gid)
        print(f"Syncing {adapter.display_name} ({gid})...")
        count = adapter.sync(catalog_db)
        print(f"  -> Upserted {count} cards.")
    catalog_db.close()
    return 0


def cmd_import(args: argparse.Namespace, cfg: AppConfig) -> int:
    catalog_db = CatalogDB(cfg.catalog_db_path)
    registry = _build_registry(cfg)
    adapter = registry.get(args.game)
    count = adapter.import_file(catalog_db, Path(args.file))
    print(f"Imported {count} {adapter.display_name} cards from {args.file}")
    catalog_db.close()
    return 0


def cmd_benchmark(args: argparse.Namespace, cfg: AppConfig) -> int:
    catalog_db = CatalogDB(cfg.catalog_db_path)
    registry = _build_registry(cfg)
    adapter = registry.get(args.game)
    dataset_dir = Path(args.dataset) if args.dataset else (cfg.calibration_dir / args.game)
    thumb_cache = ThumbnailCache(
        cfg.thumbs_dir,
        catalog_db,
        enabled=cfg.matching.lazy_thumb_cache,
        max_candidates=cfg.matching.max_thumb_candidates,
        timeout_s=cfg.matching.thumb_timeout_s,
    )
    matcher = CardMatcher(
        catalog_db,
        thumb_cache,
        name_threshold=cfg.matching.name_threshold,
        margin_threshold=cfg.matching.margin_threshold,
        min_sharpness=cfg.matching.min_sharpness,
    )
    report = run_benchmark(dataset_dir, args.game, adapter, VisionPipeline(), matcher)
    print(f"\nBenchmark ({report.game_id}): {report.name_correct}/{report.total} name accuracy ({report.accuracy * 100:.1f}%), avg {report.avg_latency_ms:.1f} ms")
    for s in report.samples:
        mark = "OK" if s.printing_ok else ("NAME" if s.name_ok else "MISS")
        print(f"  [{mark:4s}] {s.expected_name} ({s.expected_set} #{s.expected_collector}) -> {s.predicted_name} ({s.predicted_set} #{s.predicted_collector}) [{s.decision}:{s.reason}, {s.confidence:.2f}] | OCR: {s.raw_ocr}")
    catalog_db.close()
    return 0


def cmd_serve(args: argparse.Namespace, cfg: AppConfig) -> int:
    if getattr(args, "tailscale_only", False):
        cfg.host = "127.0.0.1"
    elif args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.replay_dir:
        cfg.camera.backend = "replay"
        cfg.camera.replay_dir = Path(args.replay_dir)
    if args.device is not None:
        cfg.camera.device = int(args.device) if str(args.device).isdigit() else args.device

    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    registry = _build_registry(cfg)

    # Auto-seed Cyberpunk catalog on first run if empty
    counts = catalog_db.count_by_game()
    if counts.get("cyberpunk", 0) == 0:
        cpk = registry.get("cyberpunk")
        seed = Path("data/seeds/cyberpunk_wnc_seed.json")
        if seed.exists():
            cpk.import_file(catalog_db, seed)

    camera = create_camera_source(cfg.camera)
    thumb_cache = ThumbnailCache(
        cfg.thumbs_dir,
        catalog_db,
        enabled=cfg.matching.lazy_thumb_cache,
        max_candidates=cfg.matching.max_thumb_candidates,
        timeout_s=cfg.matching.thumb_timeout_s,
        min_request_interval_s=0.075,
    )
    matcher = CardMatcher(
        catalog_db,
        thumb_cache,
        name_threshold=cfg.matching.name_threshold,
        margin_threshold=cfg.matching.margin_threshold,
        min_sharpness=cfg.matching.min_sharpness,
    )
    engine = ScannerEngine(
        config=cfg,
        camera=camera,
        catalog_db=catalog_db,
        collection_db=collection_db,
        registry=registry,
        vision=VisionPipeline(),
        matcher=matcher,
    )

    from card_scanner.web.app import create_app

    ts = get_tailscale_status(use_cache=False)
    if ts.connected and ts.https_url:
        print(f"Tailscale HTTPS portal ready: {ts.https_url} (proxy -> http://127.0.0.1:{cfg.port})")

    app = create_app(engine, cfg)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        proxy_headers=cfg.proxy_headers,
        forwarded_allow_ips=cfg.forwarded_allow_ips,
    )
    return 0


def cmd_list_cameras(_args: argparse.Namespace, _cfg: AppConfig) -> int:
    import cv2

    found = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append((idx, w, h))
            cap.release()
    if not found:
        print("No OpenCV cameras detected.")
    for idx, w, h in found:
        print(f"Camera {idx}: {w}x{h}")
    return 0


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="card-scanner", description="Arduino Ventuno Q Multi-TCG Card Scanner")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the scanner engine and local web portal")
    p_serve.add_argument("--host", type=str, default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument(
        "--tailscale-only",
        action="store_true",
        help="Bind only to 127.0.0.1 so the portal is served privately over Tailscale HTTPS",
    )
    p_serve.add_argument("--device", type=str, default=None, help="Camera index or /dev/videoX")
    p_serve.add_argument("--replay-dir", type=str, default=None, help="Replay images from directory instead of webcam")

    p_sync = sub.add_parser("sync", help="Sync local card catalog database")
    p_sync.add_argument("--game", choices=["mtg", "cyberpunk", "sorcery", "all"], default="all")

    p_imp = sub.add_parser("import-catalog", help="Import local JSON or CSV card catalog")
    p_imp.add_argument("--game", choices=["mtg", "cyberpunk", "sorcery"], required=True)
    p_imp.add_argument("--file", type=str, required=True)

    p_bench = sub.add_parser("benchmark", help="Run calibration accuracy benchmark")
    p_bench.add_argument("--game", choices=["mtg", "cyberpunk", "sorcery"], default="mtg")
    p_bench.add_argument("--dataset", type=str, default=None)

    sub.add_parser("list-cameras", help="Probe connected OpenCV cameras")

    args = parser.parse_args(argv)
    cfg = AppConfig.load(config_path=args.config)

    if args.command == "serve":
        return cmd_serve(args, cfg)
    if args.command == "sync":
        return cmd_sync(args, cfg)
    if args.command == "import-catalog":
        return cmd_import(args, cfg)
    if args.command == "benchmark":
        return cmd_benchmark(args, cfg)
    if args.command == "list-cameras":
        return cmd_list_cameras(args, cfg)
    return 1


if __name__ == "__main__":
    raise SystemExit(cli())
