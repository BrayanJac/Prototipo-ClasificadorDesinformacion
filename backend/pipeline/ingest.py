"""Ingesta de video: validacion, SHA-256 y metadatos.

Prioriza ffprobe; si no esta instalado cae a OpenCV; si tampoco esta disponible,
devuelve metadatos basicos sin impedir el flujo (los agentes degradaran).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from core.schemas import IngestResult, MediaMetadata
from core.utils import sha256_file

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".flv",
    ".ts",
}


def _parse_fraction(value: str | None) -> float | None:
    if not value:
        return None
    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            den = float(denominator)
            return float(numerator) / den if den else None
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _find_binary(name: str) -> str | None:
    path = Path(name)
    if path.is_absolute() or path.parent != Path("."):
        return str(path) if path.exists() else None
    return shutil.which(name)


def _probe_ffprobe(path: Path, settings: Any) -> tuple[dict[str, Any] | None, str | None]:
    binary = _find_binary(settings.ffprobe_binary)
    if not binary:
        candidate = Path(settings.ffmpeg_binary).with_name("ffprobe" + (".exe" if Path(settings.ffmpeg_binary).suffix.lower() == ".exe" else ""))
        if candidate.exists():
            binary = str(candidate)
    if not binary:
        return None, "ffprobe no disponible"

    command = [
        binary,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"ffprobe fallo: {exc}"
    if completed.returncode != 0:
        message = (completed.stderr or "").strip().splitlines()
        detail = message[-1] if message else "error desconocido"
        return None, f"ffprobe no pudo leer el archivo: {detail}"
    try:
        payload = json.loads(completed.stdout or "{}")
    except ValueError as exc:
        return None, f"ffprobe devolvio JSON invalido: {exc}"
    return payload, None


def _probe_opencv(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001 - ABI rota de OpenCV/NumPy
        return None, f"OpenCV no disponible ({type(exc).__name__}: {exc})"

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None, "OpenCV no pudo abrir el video"
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = (frames / fps) if fps > 0 and frames > 0 else None
        return {
            "width": width or None,
            "height": height or None,
            "fps": fps or None,
            "duration": duration,
        }, None
    finally:
        capture.release()


def _metadata_from_ffprobe(payload: dict[str, Any], media: MediaMetadata) -> None:
    streams = payload.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    container = payload.get("format") or {}

    if video_stream:
        media.width = int(video_stream.get("width") or 0) or None
        media.height = int(video_stream.get("height") or 0) or None
        media.fps = _parse_fraction(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
        media.video_codec = video_stream.get("codec_name")
    if audio_stream:
        media.audio_codec = audio_stream.get("codec_name")
    media.has_audio = audio_stream is not None
    if container.get("duration"):
        try:
            media.duration_seconds = float(container["duration"])
        except (TypeError, ValueError):
            pass
    media.container = container.get("format_name")
    if media.duration_seconds is None:
        for stream in (video_stream, audio_stream):
            if stream and stream.get("duration"):
                try:
                    media.duration_seconds = float(stream["duration"])
                    break
                except (TypeError, ValueError):
                    continue


def ingest_video(path: str | Path, settings: Any) -> IngestResult:
    """Valida el archivo, calcula hash y extrae metadatos con degradacion limpia."""

    video_path = Path(path).expanduser()
    if not video_path.exists():
        raise FileNotFoundError(f"No existe el video: {video_path}")
    if not video_path.is_file():
        raise ValueError(f"La ruta no es un archivo: {video_path}")

    warnings: list[str] = []
    suffix = video_path.suffix.lower()
    if suffix and suffix not in VIDEO_EXTENSIONS:
        warnings.append(
            f"Extension '{suffix}' no esta en la lista de videos conocidos; "
            "se intentara procesar igualmente."
        )

    media = MediaMetadata(
        filename=video_path.name,
        path=str(video_path.resolve()),
        sha256=sha256_file(video_path),
        size_bytes=video_path.stat().st_size,
    )
    if media.size_bytes == 0:
        warnings.append("El archivo esta vacio.")

    ffprobe_payload, ffprobe_error = _probe_ffprobe(video_path, settings)
    if ffprobe_payload is not None:
        _metadata_from_ffprobe(ffprobe_payload, media)
        media.probe_backend = "ffprobe"
    else:
        if ffprobe_error:
            warnings.append(ffprobe_error)
        opencv_payload, opencv_error = _probe_opencv(video_path)
        if opencv_payload is not None:
            media.width = opencv_payload.get("width")
            media.height = opencv_payload.get("height")
            media.fps = opencv_payload.get("fps")
            media.duration_seconds = opencv_payload.get("duration")
            media.probe_backend = "opencv"
        else:
            if opencv_error:
                warnings.append(opencv_error)
            warnings.append(
                "Sin ffprobe/OpenCV: no se pudieron leer resolucion, duracion ni audio."
            )
            media.probe_backend = "filesystem"

    if media.has_audio is None:
        warnings.append("No se pudo determinar si el video contiene pista de audio.")
    return IngestResult(media=media, warnings=warnings)
