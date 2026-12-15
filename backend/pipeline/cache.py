"""Cache en disco para artefactos y respuestas externas."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from core.utils import atomic_write_json, read_json, safe_slug, stable_hash


class CacheStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(cls, settings: Any) -> "CacheStore":
        return cls(settings.cache_dir)

    def key(self, *parts: Any) -> str:
        return stable_hash({"parts": [str(part) for part in parts]})[:32]

    def path(self, key: str, suffix: str = ".json") -> Path:
        safe_key = safe_slug(key, max_length=80)
        return self.root / f"{safe_key}{suffix}"

    def artifact_dir(self, sha256: str) -> Path:
        directory = self.root / "artifacts" / sha256[:2] / sha256
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def read_json(self, key: str, ttl_hours: float | None = None) -> Any:
        path = self.path(key)
        if not path.exists():
            return None
        if ttl_hours is not None:
            age_hours = (time.time() - path.stat().st_mtime) / 3600.0
            if age_hours > ttl_hours:
                return None
        return read_json(path)

    def write_json(self, key: str, payload: Any) -> Path:
        return atomic_write_json(self.path(key), payload)

    def delete(self, key: str) -> None:
        self.path(key).unlink(missing_ok=True)
