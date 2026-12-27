from __future__ import annotations

from pathlib import Path

from card_scanner.catalogs.base import CatalogAdapter
from card_scanner.catalogs.cyberpunk import CyberpunkAdapter
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.sorcery import SorceryAdapter


class CatalogRegistry:
    def __init__(self, adapters: list[CatalogAdapter]) -> None:
        self._adapters: dict[str, CatalogAdapter] = {a.game_id: a for a in adapters}

    @classmethod
    def default(
        cls,
        pokewallet_api_key: str | None = None,
        seed_path: Path | None = None,
    ) -> CatalogRegistry:
        return cls(
            [
                MagicAdapter(),
                CyberpunkAdapter(api_key=pokewallet_api_key, seed_path=seed_path),
                SorceryAdapter(),
            ]
        )

    def get(self, game_id: str) -> CatalogAdapter:
        if game_id not in self._adapters:
            raise KeyError(f"Unknown game catalog adapter: {game_id}")
        return self._adapters[game_id]

    def list_adapters(self) -> list[CatalogAdapter]:
        return list(self._adapters.values())

    def all_ids(self) -> list[str]:
        return list(self._adapters.keys())
