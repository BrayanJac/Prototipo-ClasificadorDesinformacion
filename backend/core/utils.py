"""Utilidades compartidas sin dependencias pesadas."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> datetime:
    """Fecha/hora UTC con zona horaria (serializable como ISO-8601)."""

    return datetime.now(timezone.utc)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 de un archivo, leido por bloques."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_hash(value: Any) -> str:
    """Hash estable de estructuras JSON-serializables."""

    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return sha256_text(payload)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def safe_slug(value: str, max_length: int = 80) -> str:
    """Convierte texto en un nombre de archivo seguro (sin acentos)."""

    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", ascii_text).strip("-._")
    return (slug[:max_length] or "item").lower()


def find_project_root(start: str | Path | None = None) -> Path:
    """Busca la raiz del proyecto hacia arriba (requirements.txt / .git)."""

    env_root = os.getenv("DISINFO_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    current = Path(start or Path.cwd()).expanduser().resolve()
    candidates = [current, *current.parents]
    # El modulo vive en backend/core; sirve como ultimo recurso.
    module_root = Path(__file__).resolve().parents[2]
    candidates.append(module_root)
    for candidate in candidates:
        if (candidate / "requirements.txt").exists() or (candidate / ".git").exists():
            return candidate
    return module_root


def resolve_path(value: str | Path, root: str | Path | None = None) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (Path(root or find_project_root()) / path).resolve()


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> Path:
    """Escritura atomica para no dejar archivos truncados."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding=encoding,
        newline="\n",
        delete=False,
        dir=str(destination.parent),
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(destination)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return destination


def atomic_write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    content = json.dumps(payload, ensure_ascii=False, indent=indent, default=str) + "\n"
    return atomic_write_text(path, content)


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def human_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/d"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rest:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m"


class Stopwatch:
    """Cronometro simple en milisegundos."""

    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000.0, 2)

    def reset(self) -> None:
        self.started = time.perf_counter()


@contextmanager
def timed() -> Iterator[Stopwatch]:
    watch = Stopwatch()
    yield watch
