"""Pruebas de ingesta, preproceso, agentes mock y orquestacion."""

from __future__ import annotations

import hashlib

from agents.audio_av_agent import AudioAVAgent
from agents.base import AgentContext, BaseAgent
from agents.orchestrator import Orchestrator
from agents.text_pln_agent import TextPLNAgent
from agents.vision_agent import VisionAgent
from core.schemas import (
    AgentStatus,
    AudioArtifact,
    ExternalFactStatus,
    FirstDraftCategory,
    Hybridization,
    MediaMetadata,
    Mode,
    ModelBackend,
    PreprocessResult,
    RuleId,
    VisionEvidence,
)
from pipeline.ingest import ingest_video
from pipeline.preprocess import preprocess_video


def test_ingest_computes_sha_and_warns_about_extension(mock_settings, video_factory):
    path = video_factory("nota.txt", b"texto plano")
    result = ingest_video(path, mock_settings)
    expected = hashlib.sha256(b"texto plano").hexdigest()
    assert result.media.sha256 == expected
    assert result.media.size_bytes == 11
    assert any("no esta en la lista" in warning for warning in result.warnings)


def test_preprocess_uses_cache_for_same_parameters(mock_settings, video_factory):
    path = video_factory("cache_demo.mp4", b"cache-bytes")
    ingest = ingest_video(path, mock_settings)
    first = preprocess_video(ingest, mock_settings)
    second = preprocess_video(ingest, mock_settings)
    assert first.from_cache is False
    assert second.from_cache is True
    assert first.backends == second.backends
    assert first.frames == second.frames


def test_mock_agents_are_deterministic(mock_settings):
    media = MediaMetadata(
        filename="voice_clone_demo.mp4",
        sha256=hashlib.sha256(b"agent-demo").hexdigest(),
        size_bytes=16,
    )
    context = AgentContext(
        media=media,
        preprocess=PreprocessResult(),
        settings=mock_settings,
    )

    first = VisionAgent().execute(context)
    second = VisionAgent().execute(context)
    assert first.evidence.model_dump() == second.evidence.model_dump()
    assert first.report.status == AgentStatus.OK
    assert first.evidence.backend == ModelBackend.MOCK

    audio = AudioAVAgent().execute(context)
    assert audio.evidence.s_aud is not None
    assert audio.evidence.s_aud >= 0.75

    text = TextPLNAgent().execute(context)
    assert text.evidence.mock is True
    assert 1 <= len(text.evidence.claims) <= mock_settings.max_claims


def test_audio_agent_degrades_without_crashing_on_empty_audio(mock_settings, tmp_path):
    audio_path = tmp_path / "vacio.wav"
    audio_path.write_bytes(b"")
    media = MediaMetadata(
        filename="audio_vacio.mp4",
        sha256=hashlib.sha256(b"empty-audio").hexdigest(),
        size_bytes=16,
    )
    context = AgentContext(
        media=media,
        preprocess=PreprocessResult(
            audio=AudioArtifact(path=str(audio_path), sample_rate=16000)
        ),
        settings=mock_settings.with_overrides(use_mock_models=False),
    )

    run = AudioAVAgent().execute(context)
    assert run.report.status == AgentStatus.DEGRADED
    assert run.report.error is None
    assert run.evidence.s_aud is None


def test_orchestrator_compare_exposes_thesis_divergence(mock_settings, video_factory):
    path = video_factory("synthetic_deepfake.mp4", b"r3-combined")
    results = Orchestrator(mock_settings).compare(str(path))

    as_is = results[Mode.AS_IS]
    to_be = results[Mode.TO_BE]

    assert as_is.rule is None
    assert to_be.rule is not None
    assert to_be.rule.rule_id == RuleId.R3
    assert to_be.rule.hybridization == Hybridization.SYNTHETIC

    # As-Is aplica la lectura clasica de manipulacion facial; To-Be la restringe.
    assert as_is.classification.category == FirstDraftCategory.MANIPULATED
    assert to_be.classification.category == FirstDraftCategory.FABRICATED
    assert to_be.classification.compatibility_adjustment == FirstDraftCategory.MANIPULATED

    assert as_is.mock is True
    assert to_be.mock is True
    assert as_is.requires_human_review is True
    assert to_be.evidence.external.status == ExternalFactStatus.DISABLED
    assert to_be.evidence.external.disabled is True


def test_orchestrator_r0_for_missing_face_and_audio(mock_settings, video_factory):
    path = video_factory("noface_noaudio.mp4", b"empty-evidence")
    results = Orchestrator(mock_settings).analyze(
        str(path), [Mode.AS_IS, Mode.TO_BE]
    )
    to_be = results[Mode.TO_BE]
    assert to_be.rule is not None
    assert to_be.rule.rule_id == RuleId.R0
    assert to_be.hybridization == Hybridization.INCONCLUSIVE
    assert to_be.requires_human_review is True
    assert to_be.confidence <= 0.50


def test_agent_failure_is_isolated(mock_settings, video_factory):
    class BrokenVision(BaseAgent):
        name = "vision"

        def _run(self, context):  # noqa: ANN001
            raise RuntimeError("fallo simulado")

        def fallback(self):
            return VisionEvidence(
                backend=ModelBackend.NONE,
                notes=["sin evidencia por fallo"],
            )

    path = video_factory("organic_demo.mp4", b"failure-isolation")
    orchestrator = Orchestrator(mock_settings, vision=BrokenVision())
    result = orchestrator.analyze_one(str(path), Mode.TO_BE)
    assert result.agent_status["vision"] == AgentStatus.FAILED
    assert any("fallo simulado" in warning for warning in result.warnings)
    assert result.requires_human_review is True
