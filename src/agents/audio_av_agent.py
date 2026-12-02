"""Agente de audio y sincronia audiovisual.

Evalua:
- S_aud: probabilidad de voz sintetica/clonada (Wav2Vec2/WavLM o heuristica).
- lip_sync_score: coherencia entre movimiento labial y envolvente de audio.
- audio_quality, habla detectada y tramos anomalos.

La linea base heuristica usa rasgos espectrales, MFCC y correlacion
movimiento-audio. Se marca ``degraded`` porque no sustituye al modelo entrenado.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

from agents.base import AgentContext, BaseAgent
from agents.mock_utils import filename_profile, rng_for, uniform
from core.schemas import (
    AgentStatus,
    AnomalousSegment,
    AudioEvidence,
    ModelBackend,
)
from core.utils import clamp

_POSITIVE_AUDIO_TOKENS = (
    "fake",
    "spoof",
    "synthetic",
    "generated",
    "deepfake",
    "clon",
    "tts",
    "artificial",
    "ai",
)
_REAL_AUDIO_TOKENS = ("real", "genuine", "human", "natural", "authentic", "bonafide")


class AudioAVAgent(BaseAgent):
    name = "audio_av"

    def fallback(self) -> AudioEvidence:
        return AudioEvidence(
            backend=ModelBackend.NONE,
            notes=["Agente de audio sin evidencia."],
            lip_sync_backend=None,
        )

    def _run(
        self, context: AgentContext
    ) -> tuple[AudioEvidence, AgentStatus, list[str], str | None]:
        if context.settings.use_mock_models:
            return self._mock(context), AgentStatus.OK, [], None
        audio = context.preprocess.audio
        if audio is None or not Path(audio.path).exists():
            return (
                AudioEvidence(
                    backend=ModelBackend.NONE,
                    speech_detected=False,
                    notes=["No hay pista de audio extraida."],
                ),
                AgentStatus.DEGRADED,
                ["Sin audio para el agente de audio/AV."],
                None,
            )

        samples, sample_rate = _read_audio(audio.path)
        if samples.size == 0:
            return (
                AudioEvidence(
                    backend=ModelBackend.NONE,
                    speech_detected=False,
                    notes=["Audio vacio o ilegible."],
                ),
                AgentStatus.DEGRADED,
                ["El audio extraido esta vacio o no pudo leerse."],
                None,
            )

        warnings: list[str] = []
        quality, speech, rms, threshold = _audio_quality(samples, sample_rate)
        anomalies = _detect_anomalies(samples, sample_rate, rms, threshold)

        s_aud: float | None
        backend = ModelBackend.HEURISTIC
        notes: list[str] = []
        model_id = (context.settings.audio_synth_model or "").strip()
        if not speech:
            s_aud = None
            notes.append("No se detecto habla util; S_aud no se estima.")
            warnings.append("Audio sin habla detectada.")
        elif model_id:
            try:
                s_aud = _classify_audio(samples, sample_rate, model_id, context)
                backend = ModelBackend.TRANSFORMERS
                notes.append(f"Modelo de audio: {model_id}.")
            except Exception as exc:  # noqa: BLE001
                message = (
                    f"Fallo del modelo de audio ({type(exc).__name__}: {exc})."
                )
                if not context.settings.allow_heuristic_fallback:
                    raise RuntimeError(message) from exc
                warnings.append(message + " Se usa la linea base heuristica.")
                s_aud = _heuristic_synthetic_voice(samples, sample_rate)
                notes.append("S_aud heurístico (MFCC/flatness/prosodia).")
        else:
            s_aud = _heuristic_synthetic_voice(samples, sample_rate)
            notes.append("S_aud heurístico (MFCC/flatness/prosodia).")
            warnings.append(
                "AUDIO_SYNTH_MODEL no configurado; S_aud es una aproximacion "
                "heuristica no validada."
            )

        lip_sync, lip_backend, lip_note = _lip_sync(
            samples, sample_rate, context
        )
        if lip_note:
            notes.append(lip_note)
        if lip_sync is not None and lip_sync < context.settings.lip_sync_threshold:
            anomalies.append(
                AnomalousSegment(
                    start=0.0,
                    end=float(len(samples) / sample_rate),
                    reason="desincronizacion_labial",
                    severity=round(1.0 - lip_sync, 3),
                )
            )

        status = AgentStatus.OK if backend == ModelBackend.TRANSFORMERS else AgentStatus.DEGRADED
        if backend == ModelBackend.HEURISTIC:
            warnings.append(
                "Resultado de audio degradado: la heuristica no sustituye a un "
                "detector de voz sintetica entrenado."
            )

        return (
            AudioEvidence(
                s_aud=round(float(s_aud), 4) if s_aud is not None else None,
                lip_sync_score=round(float(lip_sync), 4) if lip_sync is not None else None,
                audio_quality=round(float(quality), 4),
                speech_detected=bool(speech),
                anomalies=anomalies[:8],
                backend=backend,
                model_synth=model_id or None,
                lip_sync_backend=lip_backend,
                mock=False,
                notes=notes,
            ),
            status,
            warnings,
            None,
        )

    # ------------------------------------------------------------------ mock
    def _mock(self, context: AgentContext) -> AudioEvidence:
        profile = filename_profile(context.media.filename)
        rng = rng_for(context.sha256, self.name, context.settings.mock_random_seed)
        if profile["no_audio"]:
            return AudioEvidence(
                s_aud=None,
                lip_sync_score=None,
                audio_quality=0.0,
                speech_detected=False,
                backend=ModelBackend.MOCK,
                model_synth=context.settings.audio_synth_model or None,
                mock=True,
                notes=["MODO MOCK: video marcado como sin audio."],
            )

        voice_synthetic = profile["voice"]
        if voice_synthetic:
            s_aud = uniform(rng, 0.78, 0.96)
        elif profile["organic"]:
            s_aud = uniform(rng, 0.04, 0.20)
        else:
            s_aud = uniform(rng, 0.05, 0.30)

        if profile["manipulation"] and profile["voice"]:
            lip_sync = uniform(rng, 0.10, 0.34)
            s_aud = max(s_aud, uniform(rng, 0.80, 0.94))
        elif voice_synthetic:
            lip_sync = uniform(rng, 0.72, 0.94)
        else:
            lip_sync = uniform(rng, 0.66, 0.93)

        anomalies: list[AnomalousSegment] = []
        if lip_sync < context.settings.lip_sync_threshold:
            anomalies.append(
                AnomalousSegment(
                    start=0.0,
                    end=8.0,
                    reason="desincronizacion_labial",
                    severity=round(1.0 - lip_sync, 3),
                )
            )
        if voice_synthetic and rng.random() < 0.4:
            anomalies.append(
                AnomalousSegment(
                    start=round(rng.uniform(1.0, 4.0), 2),
                    end=round(rng.uniform(5.0, 9.0), 2),
                    reason="prosodia_plana",
                    severity=round(rng.uniform(0.45, 0.8), 3),
                )
            )

        return AudioEvidence(
            s_aud=s_aud,
            lip_sync_score=lip_sync,
            audio_quality=uniform(rng, 0.70, 0.95),
            speech_detected=True,
            anomalies=anomalies,
            backend=ModelBackend.MOCK,
            model_synth=context.settings.audio_synth_model or None,
            lip_sync_backend="mock",
            mock=True,
            notes=[
                "MODO MOCK: S_aud, lip_sync y calidad son simulados; "
                "no constituyen evidencia forense."
            ],
        )


def _read_audio(path: str) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
        if width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            return np.array([], dtype=np.float32), rate
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return data.astype(np.float32), rate
    except (wave.Error, EOFError, OSError, ValueError):
        pass

    try:  # alternativa si soundfile esta instalado
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1).astype(np.float32), int(rate)
    except Exception:  # noqa: BLE001
        return np.array([], dtype=np.float32), 16000


def _audio_quality(
    samples: np.ndarray, sample_rate: int
) -> tuple[float, bool, np.ndarray, float]:
    frame_length = max(1, int(0.02 * sample_rate))
    usable = (samples.size // frame_length) * frame_length
    if usable < frame_length:
        return 0.0, False, np.array([], dtype=np.float32), 0.0
    frames = samples[:usable].reshape(-1, frame_length)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    p10 = float(np.percentile(rms, 10))
    p90 = float(np.percentile(rms, 90))
    threshold = max(p10 * 1.6, p90 * 0.04, 0.0025)
    active_ratio = float(np.mean(rms > threshold))
    active = rms[rms > threshold]
    noise_floor = max(p10, 1e-5)
    snr = 20.0 * math.log10((float(np.median(active)) if active.size else 0.0) / noise_floor + 1e-6)
    snr_score = clamp(snr / 30.0)
    clipping = float(np.mean(np.abs(samples) > 0.99))
    active_score = clamp(active_ratio / 0.60)
    quality = clamp(0.55 * active_score + 0.45 * snr_score - 0.35 * clipping)
    speech = active_ratio > 0.08 and quality > 0.12
    return quality, speech, rms, threshold


def _detect_anomalies(
    samples: np.ndarray,
    sample_rate: int,
    rms: np.ndarray,
    threshold: float,
) -> list[AnomalousSegment]:
    anomalies: list[AnomalousSegment] = []
    if rms.size == 0:
        return anomalies
    hop = 0.02
    is_low = rms < threshold
    start_index: int | None = None
    for index, low in enumerate(is_low):
        if low and start_index is None:
            start_index = index
        elif not low and start_index is not None:
            duration = (index - start_index) * hop
            if duration >= 0.9:
                anomalies.append(
                    AnomalousSegment(
                        start=round(start_index * hop, 3),
                        end=round(index * hop, 3),
                        reason="silencio",
                        severity=round(clamp(duration / 5.0, 0.1, 0.8), 3),
                    )
                )
            start_index = None
    if start_index is not None and (len(is_low) - start_index) * hop >= 0.9:
        anomalies.append(
            AnomalousSegment(
                start=round(start_index * hop, 3),
                end=round(len(is_low) * hop, 3),
                reason="silencio",
                severity=0.4,
            )
        )

    clipping = np.abs(samples) > 0.99
    if float(np.mean(clipping)) > 0.005:
        anomalies.append(
            AnomalousSegment(
                start=0.0,
                end=round(samples.size / sample_rate, 3),
                reason="clipping_audio",
                severity=round(clamp(float(np.mean(clipping)) * 8.0, 0.2, 0.9), 3),
            )
        )
    return anomalies[:6]


def _spectral_features(samples: np.ndarray, sample_rate: int) -> dict[str, float]:
    frame_length = max(64, int(0.025 * sample_rate))
    hop = max(32, int(0.010 * sample_rate))
    if samples.size < frame_length:
        return {"flatness": 0.5, "pitch_cv": 0.0, "mfcc_variation": 0.0}
    usable = 1 + (samples.size - frame_length) // hop
    indices = np.arange(frame_length)[None, :] + hop * np.arange(usable)[:, None]
    frames = samples[indices] * np.hanning(frame_length)[None, :]
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    energy = spectrum.sum(axis=1)
    active = frames[energy > np.percentile(energy, 35)]
    if active.shape[0] < 3:
        active = frames

    power = np.abs(np.fft.rfft(active, axis=1)) ** 2 + 1e-12
    flatness = float(
        np.mean(np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1))
    )

    freqs = np.fft.rfftfreq(active.shape[1], d=1.0 / sample_rate)
    valid = (freqs >= 70) & (freqs <= 400)
    peak_indices = np.argmax(power[:, valid], axis=1)
    f0 = freqs[valid][peak_indices]
    f0 = f0[f0 > 60]
    pitch_cv = float(np.std(f0) / (np.mean(f0) + 1e-6)) if f0.size else 0.0

    mfcc = _mfcc(active, sample_rate)
    mfcc_variation = float(np.abs(np.diff(mfcc, axis=0)).mean()) if mfcc.shape[0] > 1 else 0.0
    return {
        "flatness": clamp(flatness),
        "pitch_cv": pitch_cv,
        "mfcc_variation": mfcc_variation,
    }


def _mfcc(frames: np.ndarray, sample_rate: int, n_mfcc: int = 13, n_mels: int = 26) -> np.ndarray:
    n_fft = frames.shape[1]
    spectrum = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2 + 1e-10
    fb = _mel_filterbank(sample_rate, n_fft, n_mels)
    mel = spectrum @ fb.T
    log_mel = np.log(mel + 1e-10)
    n = np.arange(n_mels)
    k = np.arange(n_mfcc)[:, None]
    dct = np.cos(np.pi / n_mels * (n[None, :] + 0.5) * k)
    return log_mel @ dct.T


def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    bins = n_fft // 2 + 1
    freqs = np.linspace(0, sample_rate / 2, bins)

    def to_mel(value: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(value) / 700.0)

    def from_mel(value: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (value / 2595.0) - 1.0)

    mel_points = np.linspace(float(to_mel(50.0)), float(to_mel(sample_rate / 2)), n_mels + 2)
    hz_points = from_mel(mel_points)
    bank = np.zeros((n_mels, bins), dtype=np.float32)
    for index in range(n_mels):
        left, center, right = hz_points[index : index + 3]
        for bin_index, freq in enumerate(freqs):
            if left <= freq <= center and center > left:
                bank[index, bin_index] = (freq - left) / (center - left)
            elif center <= freq <= right and right > center:
                bank[index, bin_index] = (right - freq) / (right - center)
    return bank


def _heuristic_synthetic_voice(samples: np.ndarray, sample_rate: int) -> float:
    features = _spectral_features(samples, sample_rate)
    flatness = clamp(features["flatness"] / 0.55)
    monotone = clamp((0.22 - features["pitch_cv"]) / 0.22)
    low_variation = 1.0 - clamp(features["mfcc_variation"] / 3.0)
    raw = 0.40 * flatness + 0.30 * monotone + 0.30 * low_variation
    return round(clamp(0.12 + 0.70 * raw), 4)


def _lip_sync(
    samples: np.ndarray, sample_rate: int, context: AgentContext
) -> tuple[float | None, str | None, str | None]:
    frames = context.preprocess.frames
    if len(frames) < 4:
        return None, None, "Sin fotogramas suficientes para estimar sincronia labial."
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001 - ABI rota de OpenCV/NumPy
        return None, None, f"OpenCV no disponible para sincronia labial ({type(exc).__name__})."

    timestamps: list[float] = []
    motions: list[float] = []
    previous = None
    for artifact in frames:
        if not Path(artifact.path).exists():
            continue
        image = cv2.imread(artifact.path)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        height, width = gray.shape
        region = gray[int(height * 0.55) : int(height * 0.95), int(width * 0.25) : int(width * 0.75)]
        if previous is not None and previous.shape == region.shape:
            motions.append(float(np.mean(np.abs(region - previous))))
        else:
            motions.append(0.0)
        previous = region
        timestamps.append(artifact.timestamp)

    if len(timestamps) < 4:
        return None, None, "Fotogramas insuficientes para correlacionar audio y labios."

    envelope: list[float] = []
    window = int(0.30 * sample_rate)
    for timestamp in timestamps:
        center = int(timestamp * sample_rate)
        start = max(0, center - window)
        end = min(samples.size, center + window)
        if end <= start:
            envelope.append(0.0)
        else:
            chunk = samples[start:end]
            envelope.append(float(np.sqrt(np.mean(chunk**2) + 1e-12)))
    motion_array = np.asarray(motions, dtype=np.float32)
    envelope_array = np.asarray(envelope, dtype=np.float32)
    if float(np.std(motion_array)) < 1e-6 or float(np.std(envelope_array)) < 1e-6:
        return None, None, "Movimiento o energia casi constante; lip_sync no estimable."

    best = -1.0
    for lag in range(-2, 3):
        if lag < 0:
            left_motion, right_audio = motion_array[-lag:], envelope_array[:lag]
        elif lag > 0:
            left_motion, right_audio = motion_array[:-lag], envelope_array[lag:]
        else:
            left_motion, right_audio = motion_array, envelope_array
        if left_motion.size < 3 or float(np.std(left_motion)) < 1e-6 or float(np.std(right_audio)) < 1e-6:
            continue
        correlation = float(np.corrcoef(left_motion, right_audio)[0, 1])
        if math.isnan(correlation):
            continue
        best = max(best, correlation)
    if best < -0.5:
        return 0.0, "heuristic_face_motion_audio_correlation", (
            "Correlacion movimiento-audio negativa; sincronia baja."
        )
    score = clamp(max(0.0, best))
    return (
        score,
        "heuristic_face_motion_audio_correlation",
        "lip_sync por correlacion entre movimiento facial inferior y envolvente de audio.",
    )


def _positive_probability(predictions: Any) -> float:
    if not isinstance(predictions, list):
        return 0.5
    normalized = [
        (str(item.get("label", "")).lower(), float(item.get("score", 0.0)))
        for item in predictions
        if isinstance(item, dict)
    ]
    for label, score in normalized:
        if any(token in label for token in _POSITIVE_AUDIO_TOKENS):
            return clamp(score)
    for label, score in normalized:
        if any(token in label for token in _REAL_AUDIO_TOKENS):
            return clamp(1.0 - score)
    return 0.5


def _classify_audio(
    samples: np.ndarray, sample_rate: int, model_id: str, context: AgentContext
) -> float:
    from transformers import pipeline

    device = 0 if context.settings.resolved_device == "cuda" else -1
    classifier = pipeline("audio-classification", model=model_id, device=device)
    try:
        predictions = classifier({"array": samples, "sampling_rate": sample_rate})
    except TypeError:
        predictions = classifier(samples)
    return round(float(_positive_probability(predictions)), 4)
