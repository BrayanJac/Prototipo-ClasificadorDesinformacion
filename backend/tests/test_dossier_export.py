"""Pruebas de expedientes, exportadores y metricas por lote."""

from __future__ import annotations

import json

import pytest

from core.schemas import FirstDraftCategory, Hybridization, Mode
from dossier.batch import discover_videos, run_batch
from dossier.builder import build_dossier
from dossier.exporters import (
    dossier_to_html,
    dossier_to_json,
    dossier_to_markdown,
    write_dossier,
)


def _dossier(static_orchestrator, settings, path):
    results = static_orchestrator().compare(str(path))
    return build_dossier(results[Mode.TO_BE], settings)


def test_build_and_export_dossier(
    isolated_settings, static_orchestrator, video_factory, tmp_path
):
    path = video_factory("synthetic_demo.mp4", b"dossier-demo")
    results = static_orchestrator().compare(str(path))
    dossier = build_dossier(results[Mode.TO_BE], isolated_settings)

    assert dossier.sha256 == dossier.video.sha256
    assert dossier.mode == Mode.TO_BE
    assert dossier.rule_id.value == "R2"
    assert dossier.hybridization == Hybridization.SYNTHETIC
    assert dossier.category == FirstDraftCategory.FABRICATED

    outputs = write_dossier(dossier, tmp_path / "exports")
    assert set(outputs) == {"json", "md", "html"}
    for output in outputs.values():
        assert output.exists() and output.stat().st_size > 0

    payload = json.loads(outputs["json"].read_text(encoding="utf-8"))
    for key in (
        "id",
        "sha256",
        "mode",
        "hybridization",
        "rule_id",
        "category",
        "confidence",
        "requires_human_review",
        "evidence",
        "config",
        "limitations",
    ):
        assert key in payload
    assert payload["sha256"] == dossier.video.sha256
    assert "mock" not in payload
    assert "mock_models" not in payload["config"]

    markdown = outputs["md"].read_text(encoding="utf-8")
    assert "# Expediente de Verificación" in markdown
    assert "## 2. Evidencia de agentes" in markdown
    assert "S_gen" in markdown
    assert "Compatibilidad taxonómica" in markdown

    html = outputs["html"].read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>")
    assert "Expediente de Verificación" in html


def test_html_escapes_untrusted_transcript(
    isolated_settings, static_orchestrator, video_factory
):
    path = video_factory("organic_demo.mp4", b"escape-demo")
    dossier = _dossier(static_orchestrator, isolated_settings, path)
    payload = '<script>alert("xss")</script>'
    dossier.evidence.text.transcript = payload

    html = dossier_to_html(dossier)
    assert payload not in html
    assert "&lt;script&gt;" in html


def test_json_and_markdown_are_self_contained(
    isolated_settings, static_orchestrator, video_factory
):
    path = video_factory("deepfake_face.mp4", b"json-md-demo")
    dossier = _dossier(static_orchestrator, isolated_settings, path)
    payload = json.loads(dossier_to_json(dossier))
    assert payload["video"]["filename"] == "deepfake_face.mp4"
    markdown = dossier_to_markdown(dossier)
    assert "As-Is" not in markdown  # este expediente es To-Be
    assert "To-Be" in markdown


def test_batch_metrics_compare_modes(
    isolated_settings, static_orchestrator, video_factory, tmp_path
):
    batch_input = tmp_path / "lote"
    batch_input.mkdir()
    video_factory("lote/synthetic_deepfake.mp4", b"a")
    video_factory("lote/deepfake_voice.mp4", b"b")
    video_factory("lote/organic_demo.mp4", b"c")

    videos = discover_videos(batch_input)
    assert len(videos) == 3

    batch = run_batch(
        batch_input,
        isolated_settings,
        output_dir=tmp_path / "salida_lote",
        orchestrator=static_orchestrator(),
    )
    metrics = batch.metrics
    assert metrics.total_videos == 3
    assert metrics.completed == 3
    assert metrics.failed == 0
    assert metrics.as_is.completed == 3
    assert metrics.to_be.completed == 3
    assert metrics.category_changes == 0
    assert metrics.agreement_rate == pytest.approx(1.0, abs=1e-4)
    assert metrics.review_increase == 0
    assert metrics.errors == []

    assert batch.metrics_json is not None and batch.metrics_json.exists()
    assert batch.comparison_csv is not None and batch.comparison_csv.exists()
    assert batch.summary_md is not None and batch.summary_md.exists()

    payload = json.loads(batch.metrics_json.read_text(encoding="utf-8"))
    assert payload["total_videos"] == 3
    assert len(payload["comparisons"]) == 3

    csv_lines = batch.comparison_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) == 4
    assert "categories_agree" in csv_lines[0]

    summary = batch.summary_md.read_text(encoding="utf-8")
    assert "Metricas comparativas As-Is vs To-Be" in summary
    assert "Comparacion por video" in summary

    dossiers = list((batch.directory / "dossiers").glob("*"))
    assert len(dossiers) == 18  # 3 videos x 2 modos x 3 formatos


def test_batch_rejects_empty_directory(isolated_settings, tmp_path):
    with pytest.raises(ValueError):
        run_batch(tmp_path, isolated_settings, output_dir=tmp_path / "out")
