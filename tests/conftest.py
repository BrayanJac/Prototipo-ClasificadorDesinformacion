"""Fixtures compartidas de la suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Settings


@pytest.fixture()
def mock_settings(tmp_path: Path) -> Settings:
    """Settings aislados: modo mock, CPU, rutas temporales y sin red."""

    data = tmp_path / "data"
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        data_dir=data,
        cache_dir=data / "cache",
        output_dir=data / "outputs",
        uploads_dir=data / "uploads",
        thresholds_file=tmp_path / "config" / "thresholds.yaml",
        use_mock_models=True,
        device="cpu",
        enable_external_factcheck=False,
        ffmpeg_binary="__ffmpeg_missing__",
        ffprobe_binary="__ffprobe_missing__",
        agent_timeout_seconds=30,
    )


@pytest.fixture()
def video_factory(tmp_path: Path):
    """Crea archivos de video ficticios con contenido y nombre controlables."""

    def factory(name: str = "synthetic_demo.mp4", content: bytes | None = None) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content or f"dummy-bytes::{name}".encode("utf-8"))
        return path

    return factory
