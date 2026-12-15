"""Pruebas de la API REST (FastAPI) y persistencia JSON."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api import create_app


def _client(isolated_settings, static_orchestrator) -> TestClient:
    app = create_app(
        settings=isolated_settings,
        orchestrator_factory=lambda current: static_orchestrator(),
    )
    return TestClient(app)


def test_health_reports_configuration(isolated_settings, static_orchestrator):
    client = _client(isolated_settings, static_orchestrator)
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["device"] == "cpu"
    assert payload["dossier_count"] == 0
    assert "tau_medio" in payload["thresholds"]


def test_upload_analyze_list_get_and_download(
    isolated_settings, static_orchestrator
):
    client = _client(isolated_settings, static_orchestrator)
    response = client.post(
        "/api/analyze",
        files={"file": ("synthetic_demo.mp4", b"api-demo", "video/mp4")},
        data={"mode": "both"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["dossiers"]) == 2
    assert len(payload["saved"]) == 2

    modes = {item["mode"] for item in payload["dossiers"]}
    assert modes == {"As-Is", "To-Be"}
    for item in payload["dossiers"]:
        assert item["sha256"]
        assert item["category"] == "fabricated_content"
        assert item["config"]["resolved_device"] == "cpu"

    to_be = next(item for item in payload["dossiers"] if item["mode"] == "To-Be")
    assert to_be["rule_id"] == "R2"
    assert to_be["hybridization"] == "synthetic"
    assert "mock" not in to_be
    assert "mock_models" not in to_be["config"]

    listing = client.get("/api/dossiers")
    assert listing.status_code == 200
    summaries = listing.json()
    assert len(summaries) == 2
    assert all(item["sha256"] for item in summaries)

    dossier_id = to_be["id"]
    detail = client.get(f"/api/dossiers/{dossier_id}")
    assert detail.status_code == 200
    assert detail.json()["id"] == dossier_id

    download = client.get(f"/api/dossiers/{dossier_id}/download")
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("application/json")
    assert json.loads(download.content)["id"] == dossier_id

    health = client.get("/api/health").json()
    assert health["dossier_count"] == 2


def test_analyze_existing_path(
    isolated_settings, static_orchestrator, video_factory
):
    video_factory("data/samples/nota.mp4", b"path-demo")
    client = _client(isolated_settings, static_orchestrator)

    videos = client.get("/api/videos")
    assert videos.status_code == 200
    assert [item["path"] for item in videos.json()] == ["samples/nota.mp4"]

    response = client.post(
        "/api/analyze/path",
        json={"path": "samples/nota.mp4", "mode": "to-be"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert len(payload["dossiers"]) == 1
    assert payload["dossiers"][0]["mode"] == "To-Be"


def test_rejects_path_outside_data_dir(isolated_settings, static_orchestrator):
    client = _client(isolated_settings, static_orchestrator)
    response = client.post(
        "/api/analyze/path",
        json={"path": "../fuera.mp4", "mode": "both"},
    )
    assert response.status_code == 400


def test_rejects_invalid_mode(isolated_settings, static_orchestrator):
    client = _client(isolated_settings, static_orchestrator)
    response = client.post(
        "/api/analyze",
        files={"file": ("demo.mp4", b"x", "video/mp4")},
        data={"mode": "otro"},
    )
    assert response.status_code == 422


def test_rejects_non_video_extension(isolated_settings, static_orchestrator):
    client = _client(isolated_settings, static_orchestrator)
    response = client.post(
        "/api/analyze",
        files={"file": ("demo.txt", b"x", "text/plain")},
        data={"mode": "both"},
    )
    assert response.status_code == 400


def test_missing_dossier_returns_404(isolated_settings, static_orchestrator):
    client = _client(isolated_settings, static_orchestrator)
    response = client.get("/api/dossiers/FD-inexistente")
    assert response.status_code == 404
