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

    first_page = client.get("/api/dossiers?limit=1&offset=0").json()
    second_page = client.get("/api/dossiers?limit=1&offset=1").json()
    assert len(first_page) == len(second_page) == 1
    assert first_page[0]["id"] != second_page[0]["id"]
    assert client.get("/api/dossiers?limit=1&offset=2").json() == []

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

    filtered = client.get(f"/api/dossiers?sha256={to_be['sha256']}")
    assert filtered.status_code == 200
    assert {item["id"] for item in filtered.json()} == {
        item["id"] for item in payload["dossiers"]
    }
    assert client.get("/api/dossiers?sha256=otro").json() == []

    video = client.get(f"/api/dossiers/{dossier_id}/video")
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")
    assert video.content == b"api-demo"


def test_reuploading_same_video_creates_a_separate_history_entry(
    isolated_settings, static_orchestrator
):
    client = _client(isolated_settings, static_orchestrator)
    upload = {
        "files": {"file": ("repeat.mp4", b"same-video", "video/mp4")},
        "data": {"mode": "both"},
    }

    first = client.post("/api/analyze", **upload)
    second = client.post("/api/analyze", **upload)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    first_dossiers = first.json()["dossiers"]
    second_dossiers = second.json()["dossiers"]
    assert {item["id"] for item in first_dossiers}.isdisjoint(
        item["id"] for item in second_dossiers
    )
    assert {item["video"]["filename"] for item in first_dossiers} == {"repeat.mp4"}
    assert {item["video"]["filename"] for item in second_dossiers} == {
        "repeat_01.mp4"
    }

    history = client.get("/api/dossiers").json()
    assert len(history) == 4
    assert {item["filename"] for item in history} == {"repeat.mp4", "repeat_01.mp4"}
    assert len({item["id"] for item in history}) == 4
    assert all(item["sha256"] == first_dossiers[0]["sha256"] for item in history)

    for item in history:
        video = client.get(f"/api/dossiers/{item['id']}/video")
        assert video.status_code == 200
        assert video.content == b"same-video"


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


def test_delete_dossier_removes_persisted_file_and_updates_history(
    isolated_settings, static_orchestrator
):
    client = _client(isolated_settings, static_orchestrator)
    analysis = client.post(
        "/api/analyze",
        files={"file": ("delete-me.mp4", b"delete-demo", "video/mp4")},
        data={"mode": "both"},
    )
    assert analysis.status_code == 200, analysis.text
    dossier_id = analysis.json()["dossiers"][0]["id"]

    deleted = client.delete(f"/api/dossiers/{dossier_id}")

    assert deleted.status_code == 200
    assert client.get(f"/api/dossiers/{dossier_id}").status_code == 404
    assert all(
        item["id"] != dossier_id for item in client.get("/api/dossiers").json()
    )
    assert client.get("/api/health").json()["dossier_count"] == 1


def test_delete_missing_dossier_returns_404(isolated_settings, static_orchestrator):
    client = _client(isolated_settings, static_orchestrator)
    response = client.delete("/api/dossiers/FD-inexistente")
    assert response.status_code == 404
