from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr


class CameraConfig(BaseModel):
    backend: Literal["auto", "v4l2", "opencv", "replay"] = "auto"
    device: int | str = 0
    width: int = Field(default=1920, ge=320, le=3840)
    height: int = Field(default=1080, ge=240, le=2160)
    fps: int = Field(default=30, ge=1, le=120)
    profile_path: Path = Path("config/camera_profile.json")
    replay_dir: Path | None = None


class TriggerConfig(BaseModel):
    settle_ms: int = Field(default=400, ge=50, le=5000)
    empty_reset_ms: int = Field(default=600, ge=100, le=5000)
    motion_threshold: float = Field(default=8.0, ge=0.1, le=100.0)
    removal_diff_threshold: float = Field(default=18.0, ge=0.5, le=150.0)
    burst_frames: int = Field(default=3, ge=1, le=10)
    retry_delay_ms: int = Field(default=150, ge=0, le=2000)


class MatchingConfig(BaseModel):
    name_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    margin_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    min_sharpness: float = Field(default=35.0, ge=0.0)
    lazy_thumb_cache: bool = True
    max_thumb_candidates: int = Field(default=15, ge=1, le=50)
    thumb_timeout_s: float = Field(default=3.0, ge=0.2, le=30.0)


class VentunoLedConfig(BaseModel):
    enabled: bool = True
    socket_path: str = "/var/run/arduino-router.sock"
    result_hold_s: float = Field(default=6.0, ge=0.0, le=60.0)


class AppConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    proxy_headers: bool = True
    forwarded_allow_ips: str = "127.0.0.1,::1"
    data_dir: Path = Path("data")
    active_game: str = "mtg"
    auto_scan: bool = False
    save_accepted_scan_images: bool = False
    pokewallet_api_key: SecretStr | None = None
    camera: CameraConfig = Field(default_factory=CameraConfig)
    trigger: TriggerConfig = Field(default_factory=TriggerConfig)
    matching: MatchingConfig = Field(default_factory=MatchingConfig)
    leds: VentunoLedConfig = Field(default_factory=VentunoLedConfig)

    @property
    def catalog_db_path(self) -> Path:
        return self.data_dir / "catalog.db"

    @property
    def collection_db_path(self) -> Path:
        return self.data_dir / "collection.db"

    @property
    def scans_dir(self) -> Path:
        return self.data_dir / "scans"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def calibration_dir(self) -> Path:
        return self.data_dir / "calibration"

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        env_path: Path | None = None,
    ) -> AppConfig:
        raw: dict = {}
        if config_path is not None:
            if not config_path.exists():
                raise FileNotFoundError(f"Configuration file not found: {config_path}")
            cfg_file = config_path
        else:
            cfg_file = Path("config/default_config.yaml")

        if cfg_file.exists():
            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            if loaded is None:
                raw = {}
            elif isinstance(loaded, dict):
                raw = loaded
            else:
                raise ValueError(
                    f"Configuration YAML must be a mapping, got {type(loaded).__name__}"
                )

        env_file = env_path if env_path is not None else Path(".env")
        file_env: dict[str, str | None] = {}
        if env_file.exists():
            file_env = dotenv_values(env_file)

        def _get_env(key: str) -> str | None:
            val = file_env.get(key)
            if val is not None and val != "":
                return val
            env_val = os.environ.get(key)
            return env_val if env_val else None

        api_key = _get_env("POKEWALLET_API_KEY")
        if api_key:
            raw["pokewallet_api_key"] = SecretStr(api_key)

        host = _get_env("SCANNER_HOST")
        if host:
            raw["host"] = host

        port = _get_env("SCANNER_PORT")
        if port is not None:
            raw["port"] = port

        cam_dev = _get_env("SCANNER_CAMERA_DEVICE")
        if cam_dev is not None:
            cam_dict = dict(raw.get("camera") or {})
            cam_dict["device"] = int(cam_dev) if cam_dev.isdigit() else cam_dev
            raw["camera"] = cam_dict

        return cls.model_validate(raw)
