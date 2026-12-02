"""Preprocesamiento con cache: muestreo de fotogramas y extraccion de audio."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from core.schemas import (
    AudioArtifact,
    FrameArtifact,
    IngestResult,
    PreprocessResult,
)
from core.utils import atomic_write_json, read_json
from pipeline.cache import CacheStore


def _resolve_binary(name: str) -> str | None:
    path = Path(name)
    if path.is_absolute() or path.parent != Path("."):
        return str(path) if path.exists() else None
    return shutil.which(name)


def _manifest_path(directory: Path) -> Path:
    return directory / "preprocess.json"


def _load_cached(directory: Path, parameters: dict[str, Any]) -> PreprocessResult | None:
    payload = read_json(_manifest_path(directory))
    if not isinstance(payload, dict):
        return None
    if payload.get("parameters") != parameters:
        return None
    result_payload = payload.get("result")
    if not isinstance(result_payload, dict):
        return None
    try:
        result = PreprocessResult.model_validate(result_payload)
    except ValueError:
        return None
    for frame in result.frames:
        if not Path(frame.path).exists():
            return None
    if result.audio is not None and not Path(result.audio.path).exists():
        return None
    result.from_cache = True
    return result


def _save_manifest(directory: Path, parameters: dict[str, Any], result: PreprocessResult) -> None:
    atomic_write_json(
        _manifest_path(directory),
        {
            "parameters": parameters,
            "result": result.model_dump(mode="json"),
        },
    )


def _extract_frames(
    video_path: Path,
    directory: Path,
    ingest: IngestResult,
    settings: Any,
    warnings: list[str],
) -> tuple[list[FrameArtifact], str | None]:
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001 - ABI rota de OpenCV/NumPy
        warnings.append(
            f"OpenCV no esta disponible ({type(exc).__name__}: {exc}): "
            "no se pudieron muestrear fotogramas."
        )
        return [], None

    frames_dir = directory / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        warnings.append("OpenCV no pudo abrir el video para muestrear fotogramas.")
        return [], None

    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration = ingest.media.duration_seconds
        if not duration and native_fps > 0 and frame_count > 0:
            duration = frame_count / native_fps

        max_frames = int(settings.max_frames)
        sample_fps = float(settings.sample_fps)
        if duration and duration > 0:
            target_count = min(max_frames, max(1, math.ceil(duration * sample_fps)))
            timestamps = [duration * (index + 0.5) / target_count for index in range(target_count)]
        else:
            target_count = min(max_frames, 180)
            step = 1.0 / sample_fps
            timestamps = [index * step for index in range(target_count)]

        artifacts: list[FrameArtifact] = []
        for index, timestamp in enumerate(timestamps):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            if width > 1280:
                scale = 1280.0 / width
                frame = cv2.resize(
                    frame,
                    (int(width * scale), int(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )
                height, width = frame.shape[:2]
            actual_ts = max(
                0.0,
                float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if capture.get(cv2.CAP_PROP_POS_MSEC)
                else timestamp,
            )
            output = frames_dir / f"frame_{index:05d}.jpg"
            if not cv2.imwrite(str(output), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
                continue
            artifacts.append(
                FrameArtifact(
                    index=index,
                    timestamp=actual_ts,
                    path=str(output),
                    width=width,
                    height=height,
                )
            )
        if not artifacts:
            warnings.append("No se pudo guardar ningun fotograma del video.")
        return artifacts, "opencv"
    finally:
        capture.release()


def _extract_audio(
    video_path: Path,
    directory: Path,
    settings: Any,
    warnings: list[str],
) -> tuple[AudioArtifact | None, str | None]:
    ffmpeg = _resolve_binary(settings.ffmpeg_binary)
    if not ffmpeg:
        warnings.append(
            "ffmpeg no esta disponible: no se pudo extraer audio. "
            "Instalalo en el host o usa la imagen Docker."
        )
        return None, None

    output = directory / "audio.wav"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(settings.audio_sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.append(f"ffmpeg fallo al extraer audio: {exc}")
        return None, None

    if completed.returncode != 0 or not output.exists() or output.stat().st_size <= 44:
        detail = (completed.stderr or "").strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        warnings.append(
            "No se pudo extraer audio (el video podria no tener pista de audio)"
            + suffix
        )
        output.unlink(missing_ok=True)
        return None, None

    duration = None
    try:
        with wave.open(str(output), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate() or settings.audio_sample_rate
            duration = frames / float(rate) if rate else None
    except (wave.Error, OSError):
        warnings.append("El WAV extraido no pudo leerse con el modulo wave.")

    return (
        AudioArtifact(
            path=str(output),
            sample_rate=settings.audio_sample_rate,
            channels=1,
            duration_seconds=duration,
        ),
        "ffmpeg",
    )


def preprocess_video(
    ingest: IngestResult,
    settings: Any,
    *,
    force: bool = False,
) -> PreprocessResult:
    """Extrae fotogramas y audio; reutiliza cache si los parametros coinciden."""

    cache = CacheStore.from_settings(settings)
    directory = cache.artifact_dir(ingest.media.sha256)
    parameters = {
        "sha256": ingest.media.sha256,
        "sample_fps": settings.sample_fps,
        "max_frames": settings.max_frames,
        "audio_sample_rate": settings.audio_sample_rate,
        "engine": "opencv+ffmpeg",
    }
    if not force:
        cached = _load_cached(directory, parameters)
        if cached is not None:
            return cached

    video_path = Path(ingest.media.path or "")
    if not video_path.exists():
        raise FileNotFoundError(f"No existe el video para preprocesar: {video_path}")

    warnings: list[str] = []
    frames, frames_backend = _extract_frames(
        video_path, directory, ingest, settings, warnings
    )
    audio, audio_backend = _extract_audio(video_path, directory, settings, warnings)

    result = PreprocessResult(
        frames=frames,
        audio=audio,
        warnings=warnings,
        backends={
            "frames": frames_backend or "unavailable",
            "audio": audio_backend or "unavailable",
        },
        from_cache=False,
    )
    _save_manifest(directory, parameters, result)
    return result
