"""API REST del prototipo (FastAPI).

Expone el pipeline multimodal a un frontend React:

- ``GET  /api/health``                 estado del servicio y configuracion.
- ``GET  /api/videos``                 videos disponibles en ``DATA_DIR``.
- ``POST /api/analyze``                sube un video y lo analiza.
- ``POST /api/analyze/path``           analiza un video existente en ``DATA_DIR``.
- ``GET  /api/dossiers``               lista expedientes JSON persistidos.
- ``GET  /api/dossiers/{id}``          devuelve un expediente JSON.
- ``DELETE /api/dossiers/{id}``        elimina un expediente JSON persistido.
- ``GET  /api/dossiers/{id}/download`` descarga el expediente JSON.
- ``GET  /api/dossiers/{id}/video``    reproduce el video analizado.

Toda la persistencia es JSON: no se guardan bases de datos ni estado en memoria.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from agents.orchestrator import Orchestrator
from config.settings import Settings, get_settings
from core.schemas import Dossier, Mode
from core.utils import atomic_write_text, safe_slug
from core.version import __version__
from dossier.builder import build_dossier
from dossier.exporters import dossier_to_json
from pipeline.ingest import VIDEO_EXTENSIONS

ModeValue = Literal["as-is", "to-be", "both"]
_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ORIGINS_ENV = "FRONTEND_ORIGINS"
_DEFAULT_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)

OrchestratorFactory = Callable[[Settings], Orchestrator]

TAGS = [
    {
        "name": "Sistema",
        "description": "Estado del servicio y configuración efectiva.",
    },
    {
        "name": "Videos",
        "description": "Listado de videos disponibles en el directorio de datos.",
    },
    {
        "name": "Análisis",
        "description": "Ejecución del pipeline multimodal (visual, audio/AV y texto).",
    },
    {
        "name": "Expedientes",
        "description": "Consulta y descarga de expedientes JSON generados por el análisis.",
    },
]


# ---------------------------------------------------------------------------
# Modelos de la API
# ---------------------------------------------------------------------------
class AnalyzePathRequest(BaseModel):
    path: str = Field(
        min_length=1,
        description="Ruta relativa a DATA_DIR del video a analizar.",
        examples=["samples/video1.mp4"],
    )
    mode: ModeValue = Field(
        default="both",
        description="Modo de evaluación: 'as-is' (manipulación), 'to-be' (generación sintética) o 'both' (ambos).",
        examples=["both"],
    )


class VideoListItem(BaseModel):
    name: str = Field(description="Nombre del archivo de video.")
    path: str = Field(description="Ruta relativa dentro de DATA_DIR.")
    size_bytes: int = Field(description="Tamaño del archivo en bytes.")
    modified_at: str | None = Field(
        default=None, description="Fecha de última modificación (ISO 8601, UTC)."
    )


class DossierSummary(BaseModel):
    id: str = Field(description="Identificador del expediente.")
    filename: str = Field(description="Nombre del video analizado.")
    sha256: str = Field(description="Hash SHA-256 del video.")
    mode: str = Field(description="Modo de evaluación (as-is / to-be).")
    category: str = Field(description="Categoría To-Be (p. ej. synthetic/fabricated_content).")
    category_label: str = Field(description="Etiqueta legible de la categoría.")
    hybridization: str | None = Field(default=None, description="Regla de hibridación activada (R1a–R6).")
    rule_id: str = Field(description="Identificador de la regla aplicada.")
    confidence: float = Field(description="Confianza del resultado (0 a 1).")
    confidence_level: str = Field(description="Nivel de confianza (low/medium/high).")
    requires_human_review: bool = Field(description="Indica si se recomienda revisión humana.")
    generated_at: str = Field(description="Fecha de generación del expediente (ISO 8601).")


class AnalyzeResponse(BaseModel):
    dossiers: list[dict[str, Any]] = Field(
        description="Expedientes generados (uno por modo solicitado)."
    )
    saved: list[str] = Field(
        description="Rutas de los archivos JSON guardados en disco."
    )


class HealthResponse(BaseModel):
    status: str = Field(description="Estado del servicio.", examples=["ok"])
    version: str = Field(description="Versión del prototipo.")
    device: str = Field(description="Dispositivo configurado (auto/cpu/cuda).")
    resolved_device: str = Field(description="Dispositivo resuelto efectivamente.")
    models_dir: str = Field(description="Directorio de modelos.")
    save_dir: str = Field(description="Directorio donde se guardan los expedientes.")
    thresholds: dict[str, float] = Field(description="Umbrales activos del pipeline.")
    dossier_count: int = Field(description="Cantidad de expedientes JSON almacenados.")
    models_configured: bool = Field(description="Indica si hay modelos forenses configurados.")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _parse_modes(value: str) -> list[Mode]:
    normalized = (value or "both").strip().lower().replace("_", "-")
    if normalized in {"as-is", "asis", "as is"}:
        return [Mode.AS_IS]
    if normalized in {"to-be", "tobe", "to be"}:
        return [Mode.TO_BE]
    if normalized == "both":
        return [Mode.AS_IS, Mode.TO_BE]
    raise HTTPException(
        status_code=422,
        detail="mode debe ser 'as-is', 'to-be' o 'both'.",
    )


def _dossiers_dir(settings: Settings) -> Path:
    return Path(settings.output_dir) / "dossiers"


def _dossier_path(settings: Settings, dossier_id: str) -> Path:
    if not _ID_RE.match(dossier_id):
        raise HTTPException(status_code=400, detail="Identificador de expediente invalido.")
    return _dossiers_dir(settings) / f"{dossier_id}.json"


def _persist(dossier: Dossier, settings: Settings) -> Path:
    directory = _dossiers_dir(settings)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{dossier.id}.json"
    atomic_write_text(path, dossier_to_json(dossier))
    return path


def _run_analysis(
    path: Path,
    mode_value: str,
    settings: Settings,
    factory: OrchestratorFactory,
    run_id: str | None = None,
) -> AnalyzeResponse:
    modes = _parse_modes(mode_value)
    orchestrator = factory(settings)
    results = orchestrator.analyze(str(path), modes)
    dossiers = [build_dossier(results[mode], settings) for mode in modes]
    saved: list[str] = []
    payloads: list[dict[str, Any]] = []
    for dossier in dossiers:
        if run_id:
            dossier.id = f"{dossier.id}-{run_id}"
        _persist(dossier, settings)
        saved.append(str(_dossiers_dir(settings) / f"{dossier.id}.json"))
        payloads.append(json.loads(dossier_to_json(dossier)))
    return AnalyzeResponse(dossiers=payloads, saved=saved)


def _summary(payload: dict[str, Any]) -> DossierSummary:
    return DossierSummary(
        id=str(payload.get("id", "")),
        filename=str(payload.get("video", {}).get("filename", "")),
        sha256=str(payload.get("sha256", "")),
        mode=str(payload.get("mode", "")),
        category=str(payload.get("category", "")),
        category_label=str(payload.get("category_label", "")),
        hybridization=payload.get("hybridization"),
        rule_id=str(payload.get("rule_id", "")),
        confidence=float(payload.get("confidence", 0.0)),
        confidence_level=str(payload.get("confidence_level", "")),
        requires_human_review=bool(payload.get("requires_human_review", False)),
        generated_at=str(payload.get("generated_at", "")),
    )


def _list_videos(settings: Settings) -> list[VideoListItem]:
    root = Path(settings.data_dir)
    if not root.exists():
        return []
    items: list[VideoListItem] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        stat = path.stat()
        items.append(
            VideoListItem(
                name=path.name,
                path=relative,
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
            )
        )
    return items


def _resolve_video(settings: Settings, requested: str) -> Path:
    root = Path(settings.data_dir).resolve()
    candidate = Path(requested)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(
            status_code=400,
            detail="La ruta debe estar dentro de DATA_DIR.",
        )
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="No existe el video indicado.")
    if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Extension de video no soportada.")
    return candidate


def _dossier_video_path(settings: Settings, payload: dict[str, Any]) -> Path | None:
    """Resuelve el video de un expediente sin confiar en una ruta arbitraria."""

    media = payload.get("video", {})
    filename = str(media.get("filename", ""))
    if not filename or Path(filename).name != filename:
        return None
    roots = (Path(settings.data_dir).resolve(), Path(settings.uploads_dir).resolve())
    candidates = [root / filename for root in roots]
    stored_path = media.get("path")
    if isinstance(stored_path, str) and stored_path:
        candidate = Path(stored_path).expanduser().resolve()
        if any(candidate.is_relative_to(root) for root in roots):
            candidates.insert(0, candidate)
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.lower() in VIDEO_EXTENSIONS:
            return candidate
    return None


def _count_dossiers(settings: Settings) -> int:
    directory = _dossiers_dir(settings)
    if not directory.exists():
        return 0
    return sum(1 for path in directory.glob("*.json") if path.is_file())


# ---------------------------------------------------------------------------
# Aplicacion
# ---------------------------------------------------------------------------
def create_app(
    settings: Settings | None = None,
    orchestrator_factory: OrchestratorFactory | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_settings.ensure_directories()
    factory = orchestrator_factory or (lambda current: Orchestrator(current))

    origins = [
        origin.strip()
        for origin in os.getenv(_ORIGINS_ENV, ",".join(_DEFAULT_ORIGINS)).split(",")
        if origin.strip()
    ]

    app = FastAPI(
        title="Prototipo de clasificación de desinformación audiovisual",
        version=__version__,
        summary="API para analizar videos y generar expedientes de evidencia.",
        description=(
            "API REST del prototipo de tesis para detectar manipulación/generación "
            "sintética y verificar afirmaciones del audio.\n\n"
            "**Flujo típico:**\n"
            "1. Consultar `GET /api/health` para verificar el servicio.\n"
            "2. Listar videos con `GET /api/videos` o subir uno nuevo.\n"
            "3. Ejecutar análisis con `POST /api/analyze` (archivo) o `POST /api/analyze/path` (ruta existente).\n"
            "4. Revisar el expediente en `GET /api/dossiers/{id}` o descargarlo.\n\n"
            "Los resultados se guardan como expedientes JSON en disco (sin base de datos)."
        ),
        openapi_tags=TAGS,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or list(_DEFAULT_ORIGINS),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = app_settings
    app.state.orchestrator_factory = factory

    @app.get(
        "/api/health",
        response_model=HealthResponse,
        tags=["Sistema"],
        summary="Estado del servicio",
        description="Devuelve la configuración efectiva, el dispositivo resuelto y la cantidad de expedientes guardados.",
    )
    def health(request: Request) -> HealthResponse:
        current: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            version=__version__,
            device=current.device,
            resolved_device=current.resolved_device,
            models_dir=str(current.models_dir),
            save_dir=str(_dossiers_dir(current)),
            thresholds=current.thresholds(),
            dossier_count=_count_dossiers(current),
            models_configured=bool(
                (current.vision_manip_model or "").strip()
                or (current.vision_gen_model or "").strip()
                or (current.audio_synth_model or "").strip()
            ),
        )

    @app.get(
        "/api/videos",
        response_model=list[VideoListItem],
        tags=["Videos"],
        summary="Listar videos disponibles",
        description="Lista los archivos de video encontrados dentro de `DATA_DIR` (recursivo).",
    )
    def list_videos(request: Request) -> list[VideoListItem]:
        return _list_videos(request.app.state.settings)

    @app.post(
        "/api/analyze",
        response_model=AnalyzeResponse,
        tags=["Análisis"],
        summary="Analizar un video subido",
        description=(
            "Recibe un archivo de video, lo guarda en `UPLOADS_DIR` y ejecuta el pipeline multimodal. "
            "Devuelve los expedientes generados y las rutas donde se guardaron."
        ),
        responses={
            400: {"description": "Extensión de video no soportada."},
            422: {"description": "Modo inválido."},
        },
    )
    async def analyze_upload(
        request: Request,
        file: UploadFile = File(..., description="Archivo de video a analizar (mp4, mkv, mov, webm, etc.)."),
        mode: str = Form(
            "both",
            description="Modo de evaluación: as-is, to-be o both.",
        ),
    ) -> AnalyzeResponse:
        current: Settings = request.app.state.settings
        _parse_modes(mode)
        original = Path(file.filename or "video.mp4").name
        if Path(original).suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Extension no soportada. Usa un video mp4, mkv, mov, webm, etc.",
            )
        current.uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_name = safe_slug(original, 120)
        stem = Path(safe_name).stem
        suffix = Path(safe_name).suffix
        index = 0
        try:
            while True:
                filename = safe_name if index == 0 else f"{stem}_{index:02d}{suffix}"
                target = current.uploads_dir / filename
                try:
                    handle = target.open("xb")
                except FileExistsError:
                    index += 1
                    continue
                with handle:
                    while chunk := await file.read(1024 * 1024):
                        handle.write(chunk)
                break
        finally:
            await file.close()
        response = await run_in_threadpool(
            _run_analysis,
            target,
            mode,
            current,
            request.app.state.orchestrator_factory,
            uuid4().hex,
        )
        return response

    @app.post(
        "/api/analyze/path",
        response_model=AnalyzeResponse,
        tags=["Análisis"],
        summary="Analizar un video existente en DATA_DIR",
        description=(
            "Ejecuta el pipeline sobre un video que ya existe dentro de `DATA_DIR`. "
            "Útil para reprocesar muestras sin volver a subirlas."
        ),
        responses={
            400: {"description": "Ruta fuera de DATA_DIR o extensión no soportada."},
            404: {"description": "Video no encontrado."},
            422: {"description": "Modo inválido."},
        },
    )
    async def analyze_path(
        request: Request, payload: AnalyzePathRequest
    ) -> AnalyzeResponse:
        current: Settings = request.app.state.settings
        path = _resolve_video(current, payload.path)
        return await run_in_threadpool(
            _run_analysis,
            path,
            payload.mode,
            current,
            request.app.state.orchestrator_factory,
        )

    @app.get(
        "/api/dossiers",
        response_model=list[DossierSummary],
        tags=["Expedientes"],
        summary="Listar expedientes",
        description="Devuelve un resumen de los expedientes JSON guardados, ordenados del más reciente al más antiguo.",
    )
    def list_dossiers(
        request: Request,
        limit: int = Query(50, ge=1, le=500, description="Máximo de expedientes a devolver."),
        offset: int = Query(0, ge=0, description="Cantidad de expedientes que se omiten."),
        sha256: str | None = Query(
            None, description="Filtra los expedientes por hash del video analizado."
        ),
    ) -> list[DossierSummary]:
        current: Settings = request.app.state.settings
        directory = _dossiers_dir(current)
        if not directory.exists():
            return []
        summaries: list[DossierSummary] = []
        for path in directory.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                summary = _summary(payload)
                if sha256 and summary.sha256 != sha256:
                    continue
                summaries.append(summary)
        summaries.sort(key=lambda item: item.generated_at, reverse=True)
        return summaries[offset : offset + limit]

    @app.get(
        "/api/dossiers/{dossier_id}",
        tags=["Expedientes"],
        summary="Obtener un expediente",
        description="Devuelve el expediente JSON completo por su identificador.",
        responses={
            400: {"description": "Identificador inválido."},
            404: {"description": "Expediente no encontrado."},
        },
    )
    def get_dossier(request: Request, dossier_id: str) -> dict[str, Any]:
        current: Settings = request.app.state.settings
        path = _dossier_path(current, dossier_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Expediente no encontrado.")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=500, detail="El expediente almacenado no es JSON valido."
            ) from exc

    @app.delete(
        "/api/dossiers/{dossier_id}",
        tags=["Expedientes"],
        summary="Eliminar un expediente",
        description="Elimina el expediente JSON persistido sin borrar el video analizado.",
        responses={
            400: {"description": "Identificador inválido."},
            404: {"description": "Expediente no encontrado."},
            500: {"description": "No se pudo eliminar el expediente."},
        },
    )
    def delete_dossier(request: Request, dossier_id: str) -> dict[str, str]:
        current: Settings = request.app.state.settings
        path = _dossier_path(current, dossier_id)
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail="Expediente no encontrado."
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail="No se pudo eliminar el expediente."
            ) from exc
        return {"message": "Expediente eliminado."}

    @app.get(
        "/api/dossiers/{dossier_id}/download",
        tags=["Expedientes"],
        summary="Descargar expediente JSON",
        description="Descarga el archivo JSON del expediente.",
        responses={
            400: {"description": "Identificador inválido."},
            404: {"description": "Expediente no encontrado."},
        },
    )
    def download_dossier(request: Request, dossier_id: str) -> FileResponse:
        current: Settings = request.app.state.settings
        path = _dossier_path(current, dossier_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Expediente no encontrado.")
        return FileResponse(
            path,
            media_type="application/json",
            filename=f"{dossier_id}.json",
        )

    @app.get(
        "/api/dossiers/{dossier_id}/video",
        tags=["Expedientes"],
        summary="Reproducir el video analizado",
        description=(
            "Devuelve el archivo de video asociado al expediente. Solo se sirven "
            "archivos dentro de DATA_DIR o UPLOADS_DIR."
        ),
        responses={
            400: {"description": "Identificador inválido."},
            404: {"description": "Expediente o video no encontrado."},
        },
    )
    def dossier_video(request: Request, dossier_id: str) -> FileResponse:
        current: Settings = request.app.state.settings
        dossier_path = _dossier_path(current, dossier_id)
        if not dossier_path.is_file():
            raise HTTPException(status_code=404, detail="Expediente no encontrado.")
        try:
            payload = json.loads(dossier_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=500, detail="El expediente almacenado no es JSON valido."
            ) from exc
        video_path = _dossier_video_path(current, payload)
        if video_path is None:
            raise HTTPException(status_code=404, detail="Video no disponible.")
        return FileResponse(video_path, media_type="video/mp4")

    return app


app = create_app()


__all__ = ["app", "create_app"]
