from card_scanner.catalogs.base import CatalogAdapter, RoiBox
from card_scanner.catalogs.cyberpunk import CyberpunkAdapter
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.catalogs.sorcery import SorceryAdapter

__all__ = [
    "CatalogAdapter",
    "CatalogRegistry",
    "CyberpunkAdapter",
    "MagicAdapter",
    "RoiBox",
    "SorceryAdapter",
]
