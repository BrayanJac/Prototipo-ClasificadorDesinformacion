"""Fixtures compartidas de la suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.base import AgentContext, BaseAgent
from agents.orchestrator import Orchestrator
from config.settings import Settings
from core.schemas import (
    AgentStatus,
    AudioEvidence,
    TextEvidence,
    VisionEvidence,
)


@pytest.fixture()
def isolated_settings(tmp_path: Path) -> Settings:
    """Settings aislados: CPU, rutas temporales y sin red."""

    data = tmp_path / "data"
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        data_dir=data,
        cache_dir=data / "cache",
        output_dir=data / "outputs",
        uploads_dir=data / "uploads",
        models_dir=data / "models",
        thresholds_file=tmp_path / "config" / "thresholds.yaml",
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


class StaticAgent(BaseAgent):
    """Agente determinista para aislar fusion/taxonomia de los modelos reales."""

    def __init__(
        self,
        name: str,
        evidence: Any,
        status: AgentStatus = AgentStatus.OK,
        warnings: list[str] | None = None,
    ) -> None:
        self.name = name
        self.evidence = evidence
        self.status = status
        self.warnings = list(warnings or [])

    def _run(
        self, context: AgentContext
    ) -> tuple[Any, AgentStatus, list[str], str | None]:
        return self.evidence, self.status, list(self.warnings), None

    def fallback(self) -> Any:
        return self.evidence


def synthetic_visual_evidence() -> VisionEvidence:
    """Evidencia visual de generacion global (R2)."""

    return VisionEvidence(
        s_gen=0.92,
        s_man=0.30,
        face_coverage=0.85,
        real_scene=False,
        frames_analyzed=8,
    )


def combined_visual_evidence() -> VisionEvidence:
    """Generacion global y manipulacion facial localizada (R3)."""

    return VisionEvidence(
        s_gen=0.92,
        s_man=0.90,
        face_coverage=0.85,
        real_scene=False,
        frames_analyzed=8,
    )


def plausible_audio_evidence() -> AudioEvidence:
    """Audio con cobertura suficiente y senales bajas."""

    return AudioEvidence(
        s_aud=0.20,
        lip_sync_score=0.75,
        audio_quality=0.80,
        speech_detected=True,
    )


def simple_text_evidence() -> TextEvidence:
    return TextEvidence(
        language="es",
        transcript="Este es un video de prueba para la suite.",
        claims=[],
        framing="heurístico",
    )


@pytest.fixture()
def static_orchestrator(isolated_settings: Settings):
    """Fabrica orquestadores con agentes estaticos y evidencia controlada."""

    def factory(
        *,
        vision: VisionEvidence | None = None,
        audio: AudioEvidence | None = None,
        text: TextEvidence | None = None,
    ) -> Orchestrator:
        return Orchestrator(
            isolated_settings,
            vision=StaticAgent("vision", vision or synthetic_visual_evidence()),
            audio=StaticAgent("audio_av", audio or plausible_audio_evidence()),
            text=StaticAgent("text_pln", text or simple_text_evidence()),
        )

    return factory
