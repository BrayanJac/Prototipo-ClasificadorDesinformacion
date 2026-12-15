"""Pruebas de los detectores forenses conectados (AASIST y VideoMAE).

Estos tests no cargan los pesos reales: cubren la configuracion que debe
coincidir con el checkpoint, el preprocesamiento y el mapeo de etiquetas, que
son los puntos que pueden degradar silenciosamente las puntuaciones.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agents.audio.aasist_net import DEFAULT_D_ARGS, NUM_SAMPLES
from agents.audio.audio_av_agent import _is_aasist_checkpoint, _prepare_aasist_input
from agents.vision.vision_agent import _is_videomae_model


def test_default_audio_calibration_excludes_saturated_rawnet2():
    # RawNet2 da spoof≈1 tanto en videos sintéticos como orgánicos de la tesis;
    # por defecto se reporta como evidencia pero no decide S_aud.
    from config.settings import Settings

    excluded = {
        name.strip().lower()
        for name in Settings().unreliable_audio_models.split(",")
        if name.strip()
    }
    assert "rawnet2" in excluded


def test_aasist_default_config_matches_published_checkpoint():
    # Estos parametros no forman parte del state_dict: si no coinciden con el
    # checkpoint, load_state_dict(strict=True) sigue pasando pero el modelo
    # produce puntuaciones degeneradas.
    # Valores del wrapper AASIST.py del proyecto de referencia, que es el que
    # corresponde al checkpoint AASIST.pth incluido (mismo hash de archivo).
    assert DEFAULT_D_ARGS["first_conv"] == 1024
    assert DEFAULT_D_ARGS["filts"] == [
        70, [1, 32], [32, 32], [32, 64], [64, 64], [64, 64], [64, 64]
    ]
    assert DEFAULT_D_ARGS["pool_ratios"] == [0.5, 0.5, 0.5]
    assert DEFAULT_D_ARGS["temperatures"] == [2.0, 5.0, 10.0]
    assert DEFAULT_D_ARGS["nb_samp"] == NUM_SAMPLES == 64_600


def test_aasist_input_pads_short_audio_by_repetition():
    audio = (np.arange(16_000, dtype=np.float32) / 16_000.0) + 0.1
    tensor = _prepare_aasist_input(audio, 16_000)

    assert tuple(tensor.shape) == (1, NUM_SAMPLES)
    assert tensor[0, 0].item() == pytest.approx(audio[0])
    assert tensor[0, 16_000].item() == pytest.approx(audio[0])


def test_aasist_input_truncates_long_audio():
    audio = np.linspace(-1.0, 1.0, NUM_SAMPLES * 2, dtype=np.float32)
    tensor = _prepare_aasist_input(audio, 16_000)

    assert tuple(tensor.shape) == (1, NUM_SAMPLES)
    assert tensor[0, -1].item() == pytest.approx(audio[NUM_SAMPLES - 1])


def test_aasist_input_resamples_other_sample_rates():
    tensor = _prepare_aasist_input(np.zeros(8_000, dtype=np.float32), 8_000)

    assert tuple(tensor.shape) == (1, NUM_SAMPLES)


def test_aasist_input_rejects_empty_audio():
    with pytest.raises(ValueError):
        _prepare_aasist_input(np.array([], dtype=np.float32), 16_000)


def test_aasist_maps_index_zero_to_spoof(monkeypatch):
    import agents.audio.aasist_net as aasist_net

    class _FakeModel:
        def __call__(self, inputs):  # noqa: ANN001, ANN204
            # Indice 0 domina: debe interpretarse como spoof/sintetico.
            return None, torch.tensor([[4.0, -4.0]])

    monkeypatch.setattr(aasist_net, "load_aasist", lambda *a, **k: _FakeModel())

    from agents.audio.audio_av_agent import _classify_aasist

    score = _classify_aasist(
        np.zeros(16_000, dtype=np.float32), 16_000, Path("AASIST.pth")
    )
    assert score > 0.9


def test_checkpoint_detection_uses_suffix_and_file(tmp_path):
    checkpoint = tmp_path / "AASIST.pth"
    checkpoint.write_bytes(b"placeholder")
    settings = SimpleNamespace(project_root=tmp_path)

    assert _is_aasist_checkpoint(str(checkpoint), settings) is True
    assert _is_aasist_checkpoint("some/huggingface-model", settings) is False


def test_videomae_detection_reads_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "videomae"}), encoding="utf-8"
    )

    assert _is_videomae_model(tmp_path, "local-directory") is True


def test_videomae_detection_rejects_image_classifier(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "vit"}), encoding="utf-8"
    )

    assert _is_videomae_model(tmp_path, "google/vit-base-patch16-224") is False


def test_videomae_detection_accepts_name_without_config(tmp_path):
    assert (
        _is_videomae_model(
            tmp_path, "Vansh180/VideoMae-ffc23-deepfake-detector"
        )
        is True
    )
