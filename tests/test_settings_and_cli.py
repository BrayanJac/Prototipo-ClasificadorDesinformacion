"""Pruebas de configuracion tipada y de la CLI."""

from __future__ import annotations

import json

import pytest

from app.cli import main
from config.settings import Settings


def _settings(tmp_path, **overrides):
    data = tmp_path / "data"
    values = {
        "_env_file": None,
        "project_root": tmp_path,
        "data_dir": data,
        "cache_dir": data / "cache",
        "output_dir": data / "outputs",
        "uploads_dir": data / "uploads",
        "thresholds_file": tmp_path / "config" / "thresholds.yaml",
        "use_mock_models": True,
        "device": "cpu",
        "enable_external_factcheck": False,
        "ffmpeg_binary": "__ffmpeg_missing__",
        "ffprobe_binary": "__ffprobe_missing__",
    }
    values.update(overrides)
    return Settings(**values)


def test_thresholds_yaml_is_used_when_env_is_absent(tmp_path, monkeypatch):
    for name in (
        "TAU_MEDIO",
        "TAU_ALTO",
        "MIN_FACE_COVERAGE",
        "MIN_AUDIO_QUALITY",
        "LIP_SYNC_THRESHOLD",
        "CONFIDENCE_LOW_THRESHOLD",
        "CONFIDENCE_HIGH_THRESHOLD",
    ):
        monkeypatch.delenv(name, raising=False)

    config = tmp_path / "config" / "thresholds.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "\n".join(
            [
                "fusion:",
                "  tau_medio: 0.40",
                "  tau_alto: 0.85",
                "coverage:",
                "  min_face_coverage: 0.30",
                "  min_audio_quality: 0.35",
                "  lip_sync_threshold: 0.60",
                "confidence:",
                "  low_threshold: 0.50",
                "  high_threshold: 0.80",
            ]
        ),
        encoding="utf-8",
    )
    settings = _settings(tmp_path, thresholds_file=config)
    assert settings.tau_medio == 0.40
    assert settings.tau_alto == 0.85
    assert settings.min_face_coverage == 0.30
    assert settings.min_audio_quality == 0.35
    assert settings.lip_sync_threshold == 0.60
    assert settings.confidence_low_threshold == 0.50
    assert settings.confidence_high_threshold == 0.80


def test_environment_overrides_thresholds_yaml(tmp_path, monkeypatch):
    config = tmp_path / "config" / "thresholds.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "fusion:\n  tau_medio: 0.40\n  tau_alto: 0.85\n", encoding="utf-8"
    )
    monkeypatch.setenv("TAU_MEDIO", "0.55")
    monkeypatch.setenv("TAU_ALTO", "0.90")
    settings = _settings(tmp_path, thresholds_file=config)
    assert settings.tau_medio == 0.55
    assert settings.tau_alto == 0.90


def test_invalid_threshold_order_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        _settings(tmp_path, tau_medio=0.80, tau_alto=0.70)


def test_with_overrides_preserves_root_and_paths(mock_settings):
    updated = mock_settings.with_overrides(tau_medio=0.50, max_frames=32)
    assert updated.project_root == mock_settings.project_root
    assert updated.data_dir == mock_settings.data_dir
    assert updated.cache_dir == mock_settings.cache_dir
    assert updated.tau_medio == 0.50
    assert updated.max_frames == 32
    assert updated.use_mock_models is True


def _prepare_cli_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DISINFO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "data" / "outputs"))
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "data" / "uploads"))
    monkeypatch.setenv("USE_MOCK_MODELS", "true")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("ENABLE_EXTERNAL_FACTCHECK", "false")


def test_cli_doctor_json(monkeypatch, tmp_path, capsys):
    _prepare_cli_env(monkeypatch, tmp_path)
    code = main(["doctor", "--json", "--mock", "--device", "cpu"])
    assert code in {0, 1}
    payload = json.loads(capsys.readouterr().out)
    assert "checks" in payload
    names = {check["name"] for check in payload["checks"]}
    assert {"python", "ffmpeg", "gpu", "cache_dir"} <= names
    assert payload["settings"]["resolved_device"] == "cpu"


def test_cli_analyze_both_modes(monkeypatch, tmp_path, video_factory, capsys):
    _prepare_cli_env(monkeypatch, tmp_path)
    video = video_factory("synthetic_deepfake.mp4", b"cli-demo")
    code = main(
        [
            "analyze",
            str(video),
            "--mode",
            "both",
            "--mock",
            "--device",
            "cpu",
            "--no-export",
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "Modo: As-Is" in output
    assert "Modo: To-Be" in output
    assert "Contenido fabricado" in output
    assert "ADVERTENCIA : expediente mock" in output


def test_cli_fail_on_review(monkeypatch, tmp_path, video_factory):
    _prepare_cli_env(monkeypatch, tmp_path)
    video = video_factory("organic_demo.mp4", b"cli-review")
    code = main(
        [
            "analyze",
            str(video),
            "--mode",
            "to-be",
            "--mock",
            "--device",
            "cpu",
            "--no-export",
            "--fail-on-review",
        ]
    )
    assert code == 3
