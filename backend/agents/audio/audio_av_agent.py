"""Agente de audio y sincronia audiovisual.

Evalua:
- S_aud: probabilidad de voz sintetica/clonada. Soporta AASIST (checkpoint
  ``.pth``/``.pt``), modelos de Hugging Face ``audio-classification`` o heuristica.
- lip_sync_score: coherencia entre movimiento labial y envolvente de audio.
- audio_quality, habla detectada y tramos anomalos.

La linea base heuristica usa rasgos espectrales, MFCC y correlacion
movimiento-audio. Se marca ``degraded`` porque no sustituye al modelo entrenado.
AASIST se ejecuta en CPU (es pequeno) para no competir por la GPU con VideoMAE
y Whisper en equipos de 4 GB.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

from agents.base import AgentContext, BaseAgent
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

_AASIST_SAMPLE_RATE = 16_000
_AASIST_SAMPLES = 64_600  # ~4.04 s, longitud de entrada de ASVspoof 2019
_CHECKPOINT_SUFFIXES = {".pth", ".pt", ".ckpt"}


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
        discovered = _discover_audio_checkpoints(context.settings)
        # Si el usuario configuro un checkpoint explicito, priorizarlo pero
        # mantener RawNet2 como segundo detector si esta disponible.
        model_scores: list[tuple[str, float, str]] = []  # (name, score, path)
        excluded_scores: list[tuple[str, float, str]] = []
        model_errors: list[str] = []
        # Calibración: un detector saturado (spoof≈1 para todas las clases)
        # no aporta discriminación y no debe dominar la fusión por máximo.
        excluded_audio = {
            name.strip().lower()
            for name in str(
                getattr(context.settings, "unreliable_audio_models", "") or ""
            ).split(",")
            if name.strip()
        }
        if not speech:
            s_aud = None
            notes.append("No se detecto habla util; S_aud no se estima.")
            warnings.append("Audio sin habla detectada.")
        else:
            targets: list[tuple[str, str]] = []
            if model_id:
                targets.append(("configured", model_id))
            else:
                if "aasist" in discovered:
                    targets.append(("aasist", str(discovered["aasist"])))
            # Conectar RawNet2 siempre que exista (fusion por maximo, como el vecino).
            if "rawnet2" in discovered:
                rawnet_path = str(discovered["rawnet2"])
                if not any(str(t[1]) == rawnet_path for t in targets):
                    targets.append(("rawnet2", rawnet_path))

            for name, target in targets:
                try:
                    checkpoint = _resolve_model_reference(target, context.settings)
                    if checkpoint.suffix.lower() in _CHECKPOINT_SUFFIXES:
                        if not checkpoint.is_file():
                            raise FileNotFoundError(f"No existe el checkpoint de audio: {checkpoint}")
                        is_rawnet = "rawnet" in checkpoint.name.lower() or checkpoint.name.lower() == "best.pt"
                        score = (
                            _classify_rawnet2(samples, sample_rate, checkpoint)
                            if is_rawnet
                            else _classify_aasist(samples, sample_rate, checkpoint)
                        )
                        label = "RawNet2" if is_rawnet else "AASIST"
                        note = f"Modelo de audio ({label}): {checkpoint}. score={score:.4f}"
                        if label.lower() in excluded_audio:
                            note += (
                                " | Excluido de S_aud por calibración: detector "
                                "saturado/fuera de dominio en las muestras de tesis "
                                "(spoof≈1 también en videos orgánicos). Se conserva "
                                "como evidencia, no como señal decisoria."
                            )
                            notes.append(note)
                            excluded_scores.append((label, float(score), str(checkpoint)))
                            continue
                        notes.append(note)
                        model_scores.append((label, float(score), str(checkpoint)))
                    else:
                        from transformers import pipeline

                        device = 0 if context.settings.resolved_device == "cuda" else -1
                        classifier = pipeline("audio-classification", model=target, device=device)
                        try:
                            predictions = classifier({"array": samples, "sampling_rate": sample_rate})
                        except TypeError:
                            predictions = classifier(samples)
                        score = round(float(_positive_probability(predictions)), 4)
                        model_scores.append(("HF", float(score), target))
                        notes.append(f"Modelo de audio (Hugging Face): {target}. score={score:.4f}")
                except Exception as exc:  # noqa: BLE001
                    model_errors.append(f"{name} ({type(exc).__name__}: {exc})")

            if model_scores:
                # Fusion por maximo: el detector mas alto manda, como en el
                # proyecto de referencia. El promedio aqui dejaba todas las
                # muestras en zona gris (~0.5) y no producia reglas concluyentes.
                s_aud = max(score for _, score, _ in model_scores)
                backend = ModelBackend.PYTORCH
                if len(model_scores) > 1:
                    notes.append(
                        "S_aud fusionado por maximo entre detectores: "
                        + ", ".join(f"{n}={s:.4f}" for n, s, _ in model_scores)
                        + f" -> {s_aud:.4f}."
                    )
            elif excluded_scores:
                # Todos los detectores disponibles quedaron fuera por calibración.
                # No inventar una señal heurística: S_aud queda como no disponible.
                s_aud = None
                notes.append(
                    "S_aud no estimado: los detectores disponibles fueron excluidos "
                    "por calibración; se conservan sus puntuaciones como evidencia."
                )
                warnings.append("Detectores de audio excluidos por calibración.")
            elif model_errors:
                message = "Fallo de modelos de audio: " + "; ".join(model_errors)
                if not context.settings.allow_heuristic_fallback:
                    raise RuntimeError(message)
                warnings.append(message + ". Se usa la linea base heuristica.")
                s_aud = _heuristic_synthetic_voice(samples, sample_rate)
                notes.append("S_aud heuristico (MFCC/flatness/prosodia).")
            else:
                s_aud = _heuristic_synthetic_voice(samples, sample_rate)
                notes.append("S_aud heuristico (MFCC/flatness/prosodia).")
                warnings.append(
                    "No se encontro checkpoint de audio (AASIST/RawNet2) ni AUDIO_SYNTH_MODEL; "
                    "S_aud es una aproximacion heuristica no validada."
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

        real_backends = {ModelBackend.TRANSFORMERS, ModelBackend.PYTORCH}
        status = AgentStatus.OK if backend in real_backends else AgentStatus.DEGRADED
        if backend in {ModelBackend.HEURISTIC, ModelBackend.HEURISTIC_GPU}:
            warnings.append(
                "Resultado de audio degradado: la heuristica no sustituye a un "
                "detector de voz sintetica entrenado."
            )

        model_synth = model_id or None
        evaluated = [(label, path) for label, _, path in model_scores] + [
            (f"{label} (excluido por calibración)", path)
            for label, _, path in excluded_scores
        ]
        if evaluated:
            model_synth = ", ".join(f"{label}: {path}" for label, path in evaluated)

        return (
            AudioEvidence(
                s_aud=round(float(s_aud), 4) if s_aud is not None else None,
                lip_sync_score=round(float(lip_sync), 4) if lip_sync is not None else None,
                audio_quality=round(float(quality), 4),
                speech_detected=bool(speech),
                anomalies=anomalies[:8],
                backend=backend,
                model_synth=model_synth,
                lip_sync_backend=lip_backend,
                notes=notes,
            ),
            status,
            warnings,
            None,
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


def _resolve_model_reference(model_id: str, settings: Any) -> Path:
    """Resuelve rutas relativas al proyecto sin romper ids de Hugging Face."""

    path = Path(model_id).expanduser()
    if not path.is_absolute():
        candidate = Path(settings.project_root) / path
        if candidate.exists() or path.suffix.lower() in _CHECKPOINT_SUFFIXES:
            path = candidate
    return path


def _is_aasist_checkpoint(model_id: str, settings: Any) -> bool:
    if not model_id:
        return False
    path = _resolve_model_reference(model_id, settings)
    return path.suffix.lower() in _CHECKPOINT_SUFFIXES and path.is_file()


def _prepare_aasist_input(samples: np.ndarray, sample_rate: int) -> "Any":
    """Ajusta el audio a 16 kHz y 64600 muestras (pad por repeticion)."""

    import torch

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Audio vacio para AASIST.")
    if sample_rate != _AASIST_SAMPLE_RATE:
        target = max(1, int(round(audio.size * _AASIST_SAMPLE_RATE / sample_rate)))
        source_axis = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        target_axis = np.linspace(0.0, 1.0, target, endpoint=False)
        audio = np.interp(target_axis, source_axis, audio).astype(np.float32)
    if audio.size < _AASIST_SAMPLES:
        repeats = int(np.ceil(_AASIST_SAMPLES / audio.size))
        audio = np.tile(audio, repeats)
    audio = audio[:_AASIST_SAMPLES]
    return torch.from_numpy(audio).unsqueeze(0)


def _classify_aasist(
    samples: np.ndarray, sample_rate: int, checkpoint: Path
) -> float:
    import torch

    from agents.audio.aasist_net import load_aasist

    model = load_aasist(str(checkpoint), device="cpu")
    inputs = _prepare_aasist_input(samples, sample_rate)
    with torch.no_grad():
        _, logits = model(inputs)
    # Indice 0 = spoof/sintetico; indice 1 = bona fide (wrapper oficial).
    probability = torch.softmax(logits, dim=-1)[0, 0].item()
    return round(float(clamp(probability)), 4)


def _prepare_rawnet2_input(samples: np.ndarray, sample_rate: int) -> "Any":
    """Ajusta el audio a 16 kHz y 64000 muestras (pad por ceros, como el vecino)."""

    import torch

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Audio vacio para RawNet2.")
    if sample_rate != _AASIST_SAMPLE_RATE:
        target = max(1, int(round(audio.size * _AASIST_SAMPLE_RATE / sample_rate)))
        source_axis = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        target_axis = np.linspace(0.0, 1.0, target, endpoint=False)
        audio = np.interp(target_axis, source_axis, audio).astype(np.float32)
    max_samples = 64_000
    if audio.size > max_samples:
        audio = audio[:max_samples]
    elif audio.size < max_samples:
        audio = np.pad(audio, (0, max_samples - audio.size))
    return torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)


def _classify_rawnet2(samples: np.ndarray, sample_rate: int, checkpoint: Path) -> float:
    import torch

    from agents.audio.rawnet2_net import load_rawnet2

    model = load_rawnet2(str(checkpoint), device="cpu")
    inputs = _prepare_rawnet2_input(samples, sample_rate)
    with torch.no_grad():
        logits = model(inputs)
    # Indice 0 = spoof/sintetico en este checkpoint (igual que el proyecto vecino).
    probability = torch.softmax(logits.float(), dim=-1)[0, 0].item()
    return round(float(clamp(probability)), 4)


def _discover_audio_checkpoints(settings: Any) -> dict[str, Path]:
    """Busca checkpoints conocidos en models/audio/ para conectarlos por defecto."""

    found: dict[str, Path] = {}
    candidates = {
        "aasist": [
            Path(settings.models_dir) / "audio" / "aasist" / "AASIST.pth",
            Path(settings.project_root) / "models" / "audio" / "aasist" / "AASIST.pth",
        ],
        "rawnet2": [
            Path(settings.models_dir) / "audio" / "rawnet2" / "best.pt",
            Path(settings.project_root) / "models" / "audio" / "rawnet2" / "best.pt",
        ],
    }
    for name, paths in candidates.items():
        for path in paths:
            if path.is_file():
                found[name] = path
                break
    return found


def _classify_audio(
    samples: np.ndarray, sample_rate: int, model_id: str, context: AgentContext
) -> float:
    checkpoint = _resolve_model_reference(model_id, context.settings)
    if checkpoint.suffix.lower() in _CHECKPOINT_SUFFIXES:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No existe el checkpoint de audio: {checkpoint}")
        name = checkpoint.name.lower()
        if "rawnet" in name or "best.pt" in name:
            return _classify_rawnet2(samples, sample_rate, checkpoint)
        return _classify_aasist(samples, sample_rate, checkpoint)

    from transformers import pipeline

    device = 0 if context.settings.resolved_device == "cuda" else -1
    classifier = pipeline("audio-classification", model=model_id, device=device)
    try:
        predictions = classifier({"array": samples, "sampling_rate": sample_rate})
    except TypeError:
        predictions = classifier(samples)
    return round(float(_positive_probability(predictions)), 4)
