"""Prueba de humo opcional de la interfaz Streamlit."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402


def test_streamlit_app_renders_without_exceptions():
    script = Path(__file__).resolve().parents[1] / "src" / "app" / "ui_streamlit.py"
    app = AppTest.from_file(str(script), default_timeout=30)
    app.run()

    assert not app.exception
    assert app.title
    assert "desinformación audiovisual" in app.title[0].value.lower()
    assert any("TAU_MEDIO" in slider.label for slider in app.sidebar.slider)
